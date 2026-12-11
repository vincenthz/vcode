//! Downloading models from Hugging Face into its cache, where biv finds them
//! (`biv_cli::hf::resolve`), laid out as `hf download` lays them out:
//!
//! ```text
//! models--<owner>--<repo>/blobs/<sha256>                    the file
//! models--<owner>--<repo>/blobs/<sha256>.incomplete         while downloading
//! models--<owner>--<repo>/snapshots/<commit>/<path>  ->     ../../blobs/<sha256>
//! models--<owner>--<repo>/refs/main                         <commit>
//! ```
//!
//! so either can go on with what the other started. The transfers are
//! curl's (no HTTP or TLS in vcode), read through a pipe: the file is
//! hashed as it comes, and checked against the SHA-256 the hub gives.
//! A download stopped goes on from where it was.

use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use cryptoxide::hashing::sha2::Context256;

use crate::json;

/// A model vcode offers to download
pub struct Choice {
    /// how `-m` names it
    pub spec: &'static str,
    /// its name, to show
    pub name: &'static str,
    /// bytes of its file(s), to show before asking the hub
    pub bytes: u64,
    /// what it is good for
    pub note: &'static str,
}

/// The models vcode is made for, in the order it prefers them: the first
/// downloaded is the one used without `-m`
pub const CHOICES: [Choice; 4] = [
    Choice {
        spec: "hf.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF:Q8_0",
        name: "Qwen3.6 35B-A3B · Q8_0",
        bytes: 37_801_097_504,
        note: "mixture of experts: the fastest, and the best for an agent",
    },
    Choice {
        spec: "hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL",
        name: "Qwen4 35B-A3B · UD-Q4_K_XL",
        bytes: 36_239_364_384,
        note: "newer: reads prompts faster, answers at half the speed (no MTP yet)",
    },
    Choice {
        spec: "hf.co/unsloth/Qwen3.8-27B-GGUF:Q4_1",
        name: "Qwen3.8 27B · Q4_1",
        bytes: 17_540_705_248,
        note: "dense: about 3x slower, but half the memory",
    },
    Choice {
        spec: "hf.co/unsloth/Qwen3.8-27B-GGUF:Q8_0",
        name: "Qwen3.8 27B · Q8_0",
        bytes: 29_047_086_048,
        note: "dense, more precise than Q4_1, and slower still",
    },
];

/// The model used without `-m`: the first of the choices downloaded, else
/// the smallest
pub fn default_model() -> String {
    CHOICES
        .iter()
        .find(|c| here(c.spec))
        .or_else(|| CHOICES.iter().min_by_key(|c| c.bytes))
        .map_or("", |c| c.spec)
        .to_string()
}

/// Whether the model `spec` is in the cache
pub fn here(spec: &str) -> bool {
    biv_cli::hf::resolve(spec).is_ok()
}

/// Whether a model of `bytes` leaves a quarter of this machine's memory free
pub fn fits(bytes: u64) -> bool {
    physical_memory().is_none_or(|mem| bytes.saturating_mul(4) < mem.saturating_mul(3))
}

/// Bytes of memory of this machine
pub fn physical_memory() -> Option<u64> {
    if cfg!(target_os = "macos") {
        let out = Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        return String::from_utf8_lossy(&out.stdout).trim().parse().ok();
    }
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb: u64 = info
        .lines()
        .find_map(|l| l.strip_prefix("MemTotal:"))?
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    Some(kb * 1024)
}

/// The file that says not to offer downloads at startup again
fn declined_path() -> PathBuf {
    crate::sandbox::data_dir().join("no-download-offer")
}

/// Whether the user asked not to be offered downloads at startup again
pub fn declined() -> bool {
    declined_path().exists()
}

/// Don't offer downloads at startup again
pub fn decline() -> Result<(), String> {
    let path = declined_path();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    std::fs::write(&path, "vcode download offers models to download\n")
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// A file of a repository
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct File {
    /// its path in the repository
    pub path: String,
    pub bytes: u64,
    /// its SHA-256, in hex: its blob's name
    pub sha256: String,
}

/// What to download for a model
#[derive(Debug, Clone)]
pub struct Plan {
    /// `owner/repo`
    pub repo: String,
    /// the commit the files are taken from
    pub commit: String,
    /// the model's file, or its shards
    pub files: Vec<File>,
    /// the other files of that commit (to link those already here)
    pub others: Vec<File>,
}

impl Plan {
    /// Bytes of the model
    pub fn bytes(&self) -> u64 {
        self.files.iter().map(|f| f.bytes).sum()
    }

    /// The name of the model's file (the first shard's)
    pub fn file_name(&self) -> &str {
        self.files
            .first()
            .map_or("", |f| f.path.rsplit('/').next().unwrap_or(&f.path))
    }
}

/// `owner/repo` and the quant of a model's name, as biv reads it
pub fn parse_spec(spec: &str) -> Result<(String, Option<String>), String> {
    let name = ["hf.co/", "huggingface.co/", "https://huggingface.co/"]
        .iter()
        .find_map(|p| spec.strip_prefix(p))
        .unwrap_or(spec);
    let (repo, quant) = match name.rsplit_once(':') {
        Some((r, q)) => (r, Some(q.to_string())),
        None => (name, None),
    };
    let parts: Vec<&str> = repo.split('/').collect();
    let ok = |p: &str| {
        !p.is_empty()
            && p != "."
            && p != ".."
            && p.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    };
    if parts.len() != 2 || !parts.iter().all(|p| ok(p)) || quant.as_deref() == Some("") {
        return Err(format!(
            "'{spec}' is not a Hugging Face model: hf.co/<owner>/<repo>[:<quant>]"
        ));
    }
    Ok((repo.to_string(), quant))
}

/// The name of a GGUF file without its extension and shard number:
/// `Qwen3.8-27B-BF16` of `BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf`, and
/// whether it is a shard other than the first
fn stem(path: &str) -> Option<(String, bool)> {
    let name = path.rsplit('/').next()?.to_ascii_lowercase();
    let stem = name.strip_suffix(".gguf")?;
    // -NNNNN-of-NNNNN
    let b = stem.as_bytes();
    if b.len() > 15 && &stem[b.len() - 9..b.len() - 5] == "-of-" && b[b.len() - 15] == b'-' {
        let digits = |r: std::ops::Range<usize>| b[r].iter().all(u8::is_ascii_digit);
        if digits(b.len() - 14..b.len() - 9) && digits(b.len() - 5..b.len()) {
            let first = &stem[b.len() - 14..b.len() - 9] == "00001";
            return Some((stem[..b.len() - 15].to_string(), !first));
        }
    }
    Some((stem.to_string(), false))
}

/// The files of the model `quant` names among `tree`'s: those biv's
/// `resolve` would pick, with all their shards. An error when there is none,
/// or several models and no quant to tell them apart.
pub fn select(tree: &[File], quant: Option<&str>, spec: &str) -> Result<Vec<File>, String> {
    let q = quant.map(str::to_ascii_lowercase);
    // the models, by the stem of their first shard
    let mut models: Vec<(String, Vec<File>)> = Vec::new();
    for f in tree {
        let Some((stem, _)) = stem(&f.path) else {
            continue;
        };
        let name = f.path.rsplit('/').next().unwrap_or(&f.path);
        if name.to_ascii_lowercase().starts_with("mmproj") {
            continue;
        }
        if let Some(q) = &q
            && !(stem.ends_with(&format!("-{q}")) || stem.ends_with(&format!(".{q}")) || stem == *q)
        {
            continue;
        }
        let dir = f.path.rsplit_once('/').map_or("", |(d, _)| d);
        let key = format!("{dir}/{stem}");
        match models.iter_mut().find(|(k, _)| *k == key) {
            Some((_, files)) => files.push(f.clone()),
            None => models.push((key, vec![f.clone()])),
        }
    }
    match models.len() {
        0 => Err(format!("no GGUF in that repository matches '{spec}'")),
        1 => {
            let mut files = models.remove(0).1;
            files.sort_by(|a, b| a.path.cmp(&b.path));
            Ok(files)
        }
        _ => {
            let names: Vec<&str> = models
                .iter()
                .filter_map(|(_, files)| {
                    let f = files.iter().find(|f| stem(&f.path).is_some_and(|s| !s.1))?;
                    Some(f.path.as_str())
                })
                .collect();
            Err(format!(
                "'{spec}' is ambiguous, add a quant (e.g. :Q4_1): {}",
                names.join(", ")
            ))
        }
    }
}

/// The hub, `$HF_ENDPOINT` for a mirror
fn endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|e| !e.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".into())
        .trim_end_matches('/')
        .to_string()
}

/// The user's Hugging Face token, as `hf auth login` keeps it, for gated
/// and private models
fn token() -> Option<String> {
    let var = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
    if let Some(t) = var("HF_TOKEN").or_else(|| var("HUGGING_FACE_HUB_TOKEN")) {
        return Some(t.trim().to_string());
    }
    let path = var("HF_TOKEN_PATH").map(PathBuf::from).unwrap_or_else(|| {
        // HF_HOME, which the cache is in by default
        var("HF_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                var("XDG_CACHE_HOME")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| std::env::home_dir().unwrap_or_default().join(".cache"))
                    .join("huggingface")
            })
            .join("token")
    });
    let t = std::fs::read_to_string(path).ok()?;
    Some(t.trim().to_string()).filter(|t| !t.is_empty())
}

/// `path` for a URL: its bytes outside of the unreserved ones escaped
fn url_path(path: &str) -> String {
    let mut out = String::new();
    for b in path.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~/".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// curl, told the token on its standard input (not on its command line,
/// where `ps` shows it) and to fail on HTTP errors
fn curl(args: &[&str]) -> Command {
    let mut c = Command::new("curl");
    c.args(["-fsSL", "--proto", "=https,http", "-K", "-"])
        .args(args);
    c.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    c
}

/// Start `cmd`, giving it the token's header
fn spawn(mut cmd: Command) -> Result<std::process::Child, String> {
    let mut child = cmd.spawn().map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => "downloading needs curl, which isn't here".to_string(),
        _ => format!("curl: {e}"),
    })?;
    let mut config = String::new();
    if let Some(t) = token() {
        // curl's config syntax: a quoted string with \ and " escaped
        let t = t.replace('\\', "\\\\").replace('"', "\\\"");
        config = format!("header = \"Authorization: Bearer {t}\"\n");
    }
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(config.as_bytes());
    }
    Ok(child)
}

/// What curl said on its standard error, with a hint for what it means
fn curl_error(what: &str, stderr: &[u8]) -> String {
    let e = String::from_utf8_lossy(stderr).trim().to_string();
    let hint = if e.contains("401") || e.contains("403") {
        // the hub says 401 for a repository that doesn't exist, too
        " (no such repository, or a gated or private one: `hf auth login`, or HF_TOKEN)"
    } else if e.contains("404") {
        " (no such repository or file)"
    } else {
        ""
    };
    format!("{what}: {e}{hint}")
}

/// GET an API `url`, as JSON
fn api(url: &str) -> Result<json::Value, String> {
    let child = spawn(curl(&[
        "-g",
        "--connect-timeout",
        "30",
        "--max-time",
        "120",
        url,
    ]))?;
    let out = child.wait_with_output().map_err(|e| format!("curl: {e}"))?;
    if !out.status.success() {
        return Err(curl_error(url, &out.stderr));
    }
    json::parse(&String::from_utf8_lossy(&out.stdout)).map_err(|e| format!("{url}: {e}"))
}

/// The files of a tree listing of the hub (`/api/models/R/tree/C`): those
/// stored in LFS, the only ones with a SHA-256
fn tree_files(v: &json::Value) -> Vec<File> {
    v.as_arr()
        .iter()
        .filter(|e| e.str("type") == Some("file"))
        .filter_map(|e| {
            let lfs = e.get("lfs")?;
            Some(File {
                path: e.str("path")?.to_string(),
                bytes: u64::try_from(lfs.int("size")?).ok()?,
                sha256: lfs.str("oid")?.to_ascii_lowercase(),
            })
        })
        .filter(|f| f.sha256.len() == 64 && f.sha256.bytes().all(|b| b.is_ascii_hexdigit()))
        .filter(|f| safe_path(&f.path))
        .collect()
}

/// Whether a path of the repository stays in the snapshot's directory
fn safe_path(p: &str) -> bool {
    !p.is_empty()
        && !p.starts_with('/')
        && !p.contains('\\')
        && p.split('/').all(|c| !c.is_empty() && c != "." && c != "..")
}

/// The repository's directory in the cache
fn repo_dir(repo: &str) -> PathBuf {
    biv_cli::hf::cache_dir().join(format!("models--{}", repo.replace('/', "--")))
}

/// What to download for the model `spec`: its files at the commit of the
/// cache, if the repository is there and has them (so its other models stay
/// where biv finds them), else at the latest one
pub fn plan(spec: &str) -> Result<Plan, String> {
    let (repo, quant) = parse_spec(spec)?;
    let base = format!("{}/api/models/{}", endpoint(), url_path(&repo));
    let cached = std::fs::read_to_string(repo_dir(&repo).join("refs/main"))
        .ok()
        .map(|c| c.trim().to_string())
        .filter(|c| c.len() == 40 && c.bytes().all(|b| b.is_ascii_hexdigit()));
    let at = |commit: &str| -> Result<(Vec<File>, Vec<File>), String> {
        let tree = tree_files(&api(&format!("{base}/tree/{commit}?recursive=true"))?);
        let files = select(&tree, quant.as_deref(), spec)?;
        Ok((files, tree))
    };
    if let Some(c) = &cached
        && let Ok((files, tree)) = at(c)
    {
        return Ok(Plan {
            repo,
            commit: c.clone(),
            files,
            others: tree,
        });
    }
    let commit = api(&format!("{base}/revision/main?expand[]=sha"))?
        .str("sha")
        .filter(|c| c.len() == 40 && c.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| format!("{repo}: the hub gave no commit"))?
        .to_string();
    let (files, tree) = at(&commit)?;
    Ok(Plan {
        repo,
        commit,
        files,
        others: tree,
    })
}

/// How a download goes
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    /// reading what an earlier download left, to go on with it
    Checking { done: u64 },
    /// bytes of the model here (`done`), of which `fresh` came in this run
    Downloading { done: u64, fresh: u64 },
}

/// Said when stopped
pub const STOPPED: &str = "stopped";

/// Download what `plan` says, telling `progress` how it goes, until done or
/// `stop`; the model's path in the cache. Stopped, the error is `STOPPED`,
/// and what came is kept to go on with.
pub fn fetch(
    plan: &Plan,
    stop: &AtomicBool,
    progress: &mut dyn FnMut(Step),
) -> Result<PathBuf, String> {
    let dir = repo_dir(&plan.repo);
    let blobs = dir.join("blobs");
    std::fs::create_dir_all(&blobs).map_err(|e| format!("{}: {e}", blobs.display()))?;
    let mut done = 0;
    let mut fresh = 0;
    for f in &plan.files {
        fetch_file(plan, f, &blobs, stop, &mut |s| match s {
            Step::Checking { done: d } => progress(Step::Checking { done: done + d }),
            Step::Downloading { done: d, fresh: n } => progress(Step::Downloading {
                done: done + d,
                fresh: fresh + n,
            }),
        })
        .map(|n| fresh += n)?;
        done += f.bytes;
    }
    // the model's files, and those of the commit already here
    let snapshot = dir.join("snapshots").join(&plan.commit);
    for f in plan.files.iter().chain(&plan.others) {
        if blobs.join(&f.sha256).is_file() {
            link(&snapshot, f)?;
        }
    }
    let refs = dir.join("refs");
    std::fs::create_dir_all(&refs).map_err(|e| format!("{}: {e}", refs.display()))?;
    std::fs::write(refs.join("main"), &plan.commit)
        .map_err(|e| format!("{}: {e}", refs.display()))?;
    Ok(snapshot.join(&plan.files[0].path))
}

/// Link `f` of the snapshot to its blob, as `hf download` does
fn link(snapshot: &Path, f: &File) -> Result<(), String> {
    let at = snapshot.join(&f.path);
    let dir = at.parent().unwrap_or(snapshot);
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let up = "../".repeat(f.path.matches('/').count() + 2);
    let target = PathBuf::from(format!("{up}blobs/{}", f.sha256));
    if std::fs::read_link(&at).is_ok_and(|t| t == target) {
        return Ok(());
    }
    let _ = std::fs::remove_file(&at);
    #[cfg(unix)]
    let r = std::os::unix::fs::symlink(&target, &at);
    #[cfg(not(unix))]
    let r = std::fs::hard_link(dir.join(&target), &at);
    r.map_err(|e| format!("{}: {e}", at.display()))
}

/// Download one file into its blob; the bytes that came
fn fetch_file(
    plan: &Plan,
    f: &File,
    blobs: &Path,
    stop: &AtomicBool,
    progress: &mut dyn FnMut(Step),
) -> Result<u64, String> {
    let blob = blobs.join(&f.sha256);
    if std::fs::metadata(&blob).is_ok_and(|m| m.len() == f.bytes) {
        progress(Step::Downloading {
            done: f.bytes,
            fresh: 0,
        });
        return Ok(0);
    }
    let part = blobs.join(format!("{}.incomplete", f.sha256));
    let err = |e: std::io::Error| format!("{}: {e}", part.display());
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .append(true)
        .open(&part)
        .map_err(err)?;
    let mut have = file.metadata().map_err(err)?.len();
    if have > f.bytes {
        file.set_len(0).map_err(err)?;
        have = 0;
    }
    // what an earlier run left, into the hash
    let mut hash = Context256::new();
    let mut buf = vec![0; 1 << 20];
    let mut read = 0;
    while read < have {
        if stop.load(Ordering::Relaxed) {
            return Err(STOPPED.into());
        }
        let n = file.read(&mut buf).map_err(err)?;
        if n == 0 {
            break;
        }
        let n = n.min((have - read) as usize);
        hash.update_mut(&buf[..n]);
        read += n as u64;
        progress(Step::Checking { done: read });
    }
    if read < have {
        // shorter than it said: start over
        file.set_len(0).map_err(err)?;
        hash = Context256::new();
        have = 0;
    }
    let start = have;
    progress(Step::Downloading {
        done: have,
        fresh: 0,
    });
    let url = format!(
        "{}/{}/resolve/{}/{}",
        endpoint(),
        url_path(&plan.repo),
        plan.commit,
        url_path(&f.path)
    );
    let mut out = BufWriter::with_capacity(4 << 20, file);
    // attempts in a row that brought nothing
    let mut failures = 0;
    while have < f.bytes {
        let offset = have.to_string();
        let cmd = curl(&[
            "--connect-timeout",
            "30",
            // a transfer stalled for a minute is given up, and started again
            "--speed-limit",
            "1",
            "--speed-time",
            "60",
            "-C",
            &offset,
            &url,
        ]);
        let mut child = spawn(cmd)?;
        let mut stdout = child.stdout.take().ok_or("curl: no output")?;
        // curl's errors, read aside so that it never blocks on them
        let mut stderr = child.stderr.take().ok_or("curl: no error output")?;
        let errors = std::thread::spawn(move || {
            let mut e = Vec::new();
            let _ = stderr.read_to_end(&mut e);
            e
        });
        let before = have;
        let mut io_error = None;
        loop {
            if stop.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                out.flush().map_err(err)?;
                return Err(STOPPED.into());
            }
            let n = match stdout.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    io_error = Some(format!("curl: {e}"));
                    break;
                }
            };
            if have + n as u64 > f.bytes {
                let _ = child.kill();
                let _ = child.wait();
                drop(out);
                let _ = std::fs::remove_file(&part);
                return Err(format!("{}: larger than the hub says", f.path));
            }
            // a full disk is an error to show, not to try again
            out.write_all(&buf[..n]).map_err(err)?;
            hash.update_mut(&buf[..n]);
            have += n as u64;
            progress(Step::Downloading {
                done: have,
                fresh: have - start,
            });
        }
        out.flush().map_err(err)?;
        let status = child.wait().map_err(|e| format!("curl: {e}"))?;
        let stderr = errors.join().unwrap_or_default();
        if have == f.bytes {
            break;
        }
        failures = if have > before { 1 } else { failures + 1 };
        if failures > 5 {
            return Err(match io_error {
                Some(e) => e,
                None if !status.success() => curl_error(&f.path, &stderr),
                None => format!("{}: the transfer ended early", f.path),
            });
        }
        // a moment before trying again, longer each time
        for _ in 0..failures * 20 {
            if stop.load(Ordering::Relaxed) {
                return Err(STOPPED.into());
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    drop(out);
    let sum: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if sum != f.sha256 {
        let _ = std::fs::remove_file(&part);
        return Err(format!(
            "{}: the file downloaded isn't the one the hub describes (its SHA-256 differs); \
             it was removed, try again",
            f.path
        ));
    }
    std::fs::rename(&part, &blob).map_err(|e| format!("{}: {e}", blob.display()))?;
    Ok(have - start)
}

/// `bytes` for people: 37.8 GB, 512 MB
pub fn human(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1e9 {
        format!("{:.1} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.0} MB", b / 1e6)
    } else if b >= 1e3 {
        format!("{:.0} kB", b / 1e3)
    } else {
        format!("{bytes} B")
    }
}

/// The speed of a download, and the time left once it is known: ` · 85
/// MB/s · 4 min left`, with `fresh` bytes downloaded in `secs`, `done` of
/// `total` here
pub fn speed(done: u64, total: u64, fresh: u64, secs: f64) -> String {
    let rate = fresh as f64 / secs.max(0.1);
    // too soon to tell how long
    if secs < 2.0 || fresh == 0 {
        return format!(" · {}/s", human(rate as u64));
    }
    let left = (total.saturating_sub(done) as f64 / rate) as u64;
    format!(" · {}/s · {} left", human(rate as u64), duration(left))
}

/// Bytes of memory for people, in GiB as memory is sold: 96 GB, not 103.1
pub fn memory(bytes: u64) -> String {
    format!("{} GB", (bytes + (1 << 29)) >> 30)
}

/// `secs` for people: 1 h 05, 12 min, 40 s
pub fn duration(secs: u64) -> String {
    match secs {
        s if s >= 3600 => format!("{} h {:02}", s / 3600, s / 60 % 60),
        s if s >= 60 => format!("{} min", s.div_ceil(60)),
        s => format!("{s} s"),
    }
}

/// The models whose names are `args`, downloaded one after the other, how
/// it goes on standard error: `vcode download SPEC...`
pub fn cli(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args.iter().any(|a| a == "--list" || a == "-l") {
        list();
        return Ok(());
    }
    if let Some(f) = args.iter().find(|a| a.starts_with('-')) {
        return Err(format!("unknown option {f}\n\n{USAGE}"));
    }
    let stop = AtomicBool::new(false);
    for spec in args {
        eprintln!("{spec}: asking the hub");
        let plan = plan(spec)?;
        let total = plan.bytes();
        eprintln!(
            "{spec}: {} ({}), from {}@{}",
            plan.file_name(),
            human(total),
            plan.repo,
            &plan.commit[..8]
        );
        // since the first byte downloaded, not since checking what was here
        let mut t0 = None;
        let mut last = std::time::Instant::now() - Duration::from_secs(1);
        let path = fetch(&plan, &stop, &mut |s| {
            if last.elapsed() < Duration::from_millis(250) {
                return;
            }
            last = std::time::Instant::now();
            let line = match s {
                Step::Checking { done } => {
                    format!("checking what is here: {}", human(done))
                }
                Step::Downloading { done, fresh } => {
                    let t0 = *t0.get_or_insert_with(std::time::Instant::now);
                    format!(
                        "{:>3}% {} of {}{}",
                        done * 100 / total.max(1),
                        human(done),
                        human(total),
                        speed(done, total, fresh, t0.elapsed().as_secs_f64()),
                    )
                }
            };
            eprint!("\r\x1b[2K{line}");
        });
        eprint!("\r\x1b[2K");
        let path = path.map_err(|e| format!("{spec}: {e}"))?;
        eprintln!("{spec}: done, {}", path.display());
    }
    Ok(())
}

pub const USAGE: &str = "\
usage: vcode download                 pick models to download (in a terminal)
       vcode download --list          the models vcode is made for
       vcode download <name>...       download models: hf.co/<owner>/<repo>:<quant>

Models go into the Hugging Face cache ($HF_HUB_CACHE, or ~/.cache/huggingface/hub),
where -m finds them, laid out as `hf download` does. A download stopped goes on
where it was the next time. Gated or private repositories need a token:
`hf auth login`, or $HF_TOKEN.";

/// The choices, and which are here
fn list() {
    let mem = physical_memory();
    for c in &CHOICES {
        let state = if here(c.spec) {
            "downloaded"
        } else if !fits(c.bytes) {
            "too large for this machine"
        } else {
            ""
        };
        println!("{:<46} {:>8}  {state}", c.spec, human(c.bytes));
        println!("    {}", c.note);
    }
    if let Some(m) = mem {
        println!("\nthis machine has {} of memory", memory(m));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(path: &str) -> File {
        File {
            path: path.into(),
            bytes: 1,
            sha256: "0".repeat(64),
        }
    }

    fn paths(files: &[File]) -> Vec<&str> {
        files.iter().map(|f| f.path.as_str()).collect()
    }

    #[test]
    fn specs() {
        assert_eq!(
            parse_spec("hf.co/unsloth/Qwen3.8-27B-GGUF:Q4_1").unwrap(),
            ("unsloth/Qwen3.8-27B-GGUF".into(), Some("Q4_1".into()))
        );
        assert_eq!(
            parse_spec("unsloth/Qwen3.8-27B-GGUF").unwrap(),
            ("unsloth/Qwen3.8-27B-GGUF".into(), None)
        );
        for bad in ["model.gguf", "a/b/c", "a/..:Q4", "a/b:", "/b", "a/b c"] {
            assert!(parse_spec(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn selects_like_resolve() {
        let tree = [
            f("BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf"),
            f("BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf"),
            f("Qwen3.8-27B-Q4_1.gguf"),
            f("Qwen3.8-27B-UD-Q4_K_XL.gguf"),
            f("Qwen3.8-27B-Q8_0.gguf"),
            f("mmproj-F16.gguf"),
            f("imatrix_unsloth.gguf_file"),
        ];
        let q = |q| select(&tree, Some(q), "x").map(|v| paths(&v).join(" "));
        assert_eq!(q("Q4_1").unwrap(), "Qwen3.8-27B-Q4_1.gguf");
        assert_eq!(q("q8_0").unwrap(), "Qwen3.8-27B-Q8_0.gguf");
        // a quant is a whole component: Q4_K must not pick Q4_K_XL
        assert!(q("Q4_K").is_err());
        assert_eq!(
            q("BF16").unwrap(),
            "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf"
        );
        let e = select(&tree, None, "x").unwrap_err();
        assert!(
            e.contains("ambiguous") && e.contains("Qwen3.8-27B-Q4_1.gguf"),
            "{e}"
        );
        assert!(!e.contains("-00002-of-"), "{e}");
        let one = [f("model-Q4_0.gguf"), f("mmproj-model-f16.gguf")];
        assert_eq!(
            paths(&select(&one, None, "x").unwrap()),
            ["model-Q4_0.gguf"]
        );
    }

    #[test]
    fn stems() {
        assert_eq!(
            stem("a/X-BF16-00002-of-00003.gguf"),
            Some(("x-bf16".into(), true))
        );
        assert_eq!(
            stem("X-BF16-00001-of-00003.gguf"),
            Some(("x-bf16".into(), false))
        );
        assert_eq!(stem("X-Q8_0.gguf"), Some(("x-q8_0".into(), false)));
        assert_eq!(stem("README.md"), None);
    }

    #[test]
    fn tree_listing() {
        let v = json::parse(
            r#"[{"type":"directory","oid":"c8","size":0,"path":"BF16"},
            {"type":"file","oid":"c3","size":4238,"path":".gitattributes"},
            {"type":"file","oid":"e8","size":49986159616,"lfs":{"oid":"B9966E82B7A4D87028B5EAE061D578EE826305EBF8BAEA5BFC6E09BAD0BA191F","size":49986159616,"pointerSize":136},"path":"BF16/a-00001-of-00002.gguf"},
            {"type":"file","oid":"e9","size":1,"lfs":{"oid":"bad","size":1},"path":"b.gguf"},
            {"type":"file","oid":"ea","size":1,"lfs":{"oid":"b9966e82b7a4d87028b5eae061d578ee826305ebf8baea5bfc6e09bad0ba191f","size":1},"path":"../escape.gguf"}]"#,
        )
        .unwrap();
        let files = tree_files(&v);
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].bytes, 49986159616);
        assert_eq!(
            files[0].sha256,
            "b9966e82b7a4d87028b5eae061d578ee826305ebf8baea5bfc6e09bad0ba191f"
        );
    }

    #[test]
    fn urls() {
        assert_eq!(url_path("BF16/a b+c.gguf"), "BF16/a%20b%2Bc.gguf");
    }

    #[test]
    fn links_as_hf_does() {
        let dir = std::env::temp_dir().join(format!("vcode-link-{}", std::process::id()));
        let snapshot = dir.join("snapshots/abc");
        let mut file = f("BF16/x.gguf");
        file.sha256 = "ab".repeat(32);
        link(&snapshot, &file).unwrap();
        link(&snapshot, &file).unwrap();
        assert_eq!(
            std::fs::read_link(snapshot.join("BF16/x.gguf")).unwrap(),
            PathBuf::from(format!("../../../blobs/{}", "ab".repeat(32)))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
