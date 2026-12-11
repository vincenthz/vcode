//! Snapshots of the working directory's files, for rewinds (see
//! docs/sessions.md): a git repository of vcode's own, bare, whose work
//! tree is the working directory, never the project's repository. Before
//! each message of the user, its files are added to the shadow's index and
//! written as a tree, recorded in the session; a rewind puts a tree back.
//!
//! Each session's snapshots are commits on `refs/vcode/<session id>`, one
//! after the other, so that git keeps them until the session is deleted.
//! What the `.gitignore` files ignore isn't snapshotted, nor files new
//! since the last snapshot past [`MAX_FILE`] bytes (left out from then on).
//!
//! With `--sandbox`, the files are there: the shadow too, in the work
//! directory's parent, the same scripts run through ssh.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

use crate::sandbox::{Out, Sandbox};

/// Bytes of a file new since the last snapshot past which it isn't
/// snapshotted: a model, a dataset, a build output not ignored
pub const MAX_FILE: u64 = 16_000_000;

/// New files past which the directory isn't snapshotted: a home directory
/// rather than a project
pub const MAX_NEW: usize = 100_000;

/// What every script starts with: `$1` the shadow repository, `$2` the
/// work tree, made if it isn't there; the rest of the arguments the
/// script's
const COMMON: &str = r#"
G=$1; W=$2; shift 2
command -v git >/dev/null 2>&1 || { echo "git isn't installed" >&2; exit 4; }
cd "$W" || exit 3
if [ ! -d "$G" ]; then
  mkdir -p "$G" && git init -q --bare "$G" >/dev/null || exit 5
fi
export GIT_DIR="$G" GIT_WORK_TREE="$W"
export GIT_AUTHOR_NAME=vcode GIT_AUTHOR_EMAIL=vcode@localhost
export GIT_COMMITTER_NAME=vcode GIT_COMMITTER_EMAIL=vcode@localhost
"#;

/// The files not in the snapshots yet, as `git ls-files -z`: the
/// project's own exclusions (`.git/info/exclude`) and the files left out
/// (`vcode-big`) are the shadow's
const UNTRACKED: &str = r#"
pe=$(unset GIT_DIR GIT_WORK_TREE; git rev-parse --git-path info/exclude 2>/dev/null)
mkdir -p "$G/info"
{
  if [ -n "$pe" ] && [ -f "$pe" ]; then cat "$pe"; fi
  if [ -f "$G/vcode-big" ]; then cat "$G/vcode-big"; fi
} > "$G/info/exclude"
exec git ls-files -o --exclude-standard -z
"#;

/// Of the files `$@` (`./path`), those past `$SIZE` bytes
const BIG: &str = r#"
exec find "$@" -prune -type f -size +"${SIZE}"c -print
"#;

/// A snapshot: the files on standard input left out from now on, the rest
/// added; the tree's id, and a commit of it on `$1` (a ref) if it changed
const SNAPSHOT: &str = r#"
REF=$1
if [ "$2" = big ]; then tee -a "$G/vcode-big" >> "$G/info/exclude"; fi
err=$(git -c advice.addEmbeddedRepo=false -c core.safecrlf=false add -A --ignore-errors . 2>&1 >/dev/null)
case $err in *index.lock*) echo "$err" >&2; exit 9;; esac
tree=$(git write-tree) || exit 6
prev=$(git rev-parse -q --verify "$REF^{commit}" 2>/dev/null)
if [ -z "$prev" ] || [ "$(git rev-parse "$prev^{tree}")" != "$tree" ]; then
  c=$(git commit-tree --no-gpg-sign "$tree" ${prev:+-p "$prev"} -m snapshot) || exit 7
  git update-ref "$REF" "$c" || exit 8
fi
echo "$tree"
"#;

/// The files put back as they are in the tree `$2`, from `$1`'s (the
/// index's): those that differ written, those `$2` hasn't removed; how
/// many
const RESTORE: &str = r#"
git cat-file -e "$2^{tree}" 2>/dev/null || { echo "the snapshot isn't there anymore" >&2; exit 10; }
n=$(git diff-tree -r --name-only "$1" "$2" | wc -l)
git read-tree --reset -u "$2" || exit 11
echo $n
"#;

/// The working directory's shadow repository
pub struct Shadow {
    /// the bare repository
    git: PathBuf,
    /// the files
    work: PathBuf,
    /// where they are, when not here
    sandbox: Option<Arc<Sandbox>>,
}

/// The `info/exclude` line of `path`, relative to the work tree: that file
/// only
fn exclude_line(path: &str) -> String {
    let mut s = String::from("/");
    for c in path.chars() {
        if matches!(c, '\\' | '*' | '?' | '[') {
            s.push('\\');
        }
        s.push(c);
    }
    // trailing spaces are kept only escaped
    let trimmed = s.trim_end_matches(' ').len();
    let spaces = s.len() - trimmed;
    s.truncate(trimmed);
    s.push_str(&"\\ ".repeat(spaces));
    s
}

impl Shadow {
    /// The files of `work`, here, snapshotted in `git`
    pub fn here(git: PathBuf, work: PathBuf) -> Shadow {
        Shadow {
            git,
            work,
            sandbox: None,
        }
    }

    /// The files of the sandbox's work directory, snapshotted there
    pub fn there(sandbox: Arc<Sandbox>) -> Shadow {
        let work = sandbox.root.clone();
        let name = work
            .file_name()
            .map_or_else(|| "root".into(), |n| n.to_string_lossy().into_owned());
        let git = work
            .parent()
            .unwrap_or(Path::new("/"))
            .join(".vcode-shadow")
            .join(format!("{name}.git"));
        Shadow {
            git,
            work,
            sandbox: Some(sandbox),
        }
    }

    /// Where the files are: `here`, or the sandbox
    pub fn place(&self) -> String {
        self.sandbox
            .as_ref()
            .map_or_else(|| "here".into(), |s| s.label.clone())
    }

    /// `script` (after [`COMMON`]) run where the files are, `args` after
    /// the repository and the work tree
    fn sh(
        &self,
        script: &str,
        args: &[&str],
        env: &[(&str, &str)],
        input: Option<&[u8]>,
    ) -> Result<Out, String> {
        let mut full = String::new();
        for (k, v) in env {
            full.push_str(&format!("{k}={}\n", crate::sandbox::sq(v)));
        }
        full.push_str(COMMON);
        full.push_str(script);
        let git = self.git.to_string_lossy();
        let work = self.work.to_string_lossy();
        let mut all = vec![git.as_ref(), work.as_ref()];
        all.extend_from_slice(args);
        if let Some(s) = &self.sandbox {
            return s.run(&full, &all, input);
        }
        let mut c = Command::new("sh");
        c.arg("-c")
            .arg(&full)
            .arg("sh")
            .args(&all)
            .stdin(if input.is_some() {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = c.spawn().map_err(|e| format!("sh: {e}"))?;
        let writer = input.map(|data| {
            let data = data.to_vec();
            let mut stdin = child.stdin.take().expect("piped");
            std::thread::spawn(move || {
                let _ = stdin.write_all(&data);
            })
        });
        let out = child.wait_with_output().map_err(|e| format!("sh: {e}"))?;
        if let Some(w) = writer {
            let _ = w.join();
        }
        Ok(Out {
            code: out.status.code(),
            stdout: out.stdout,
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        })
    }

    /// `out`'s standard output, if it succeeded
    fn ok(out: Out, what: &str) -> Result<String, String> {
        if out.code == Some(0) {
            return Ok(String::from_utf8_lossy(&out.stdout).trim().to_string());
        }
        let e = out.stderr.trim();
        Err(match out.code {
            Some(4) => "git isn't installed".into(),
            _ if e.is_empty() => format!("{what} failed ({:?})", out.code),
            _ => format!("{what}: {}", e.lines().last().unwrap_or(e)),
        })
    }

    /// The files as they are now, snapshotted for the session `session`:
    /// the tree's id
    pub fn snapshot(&self, session: &str) -> Result<String, String> {
        let out = self.sh(UNTRACKED, &[], &[], None)?;
        if out.code != Some(0) {
            return Self::ok(out, "listing the files");
        }
        let new: Vec<String> = out
            .stdout
            .split(|&b| b == 0)
            .filter(|p| !p.is_empty())
            .map(|p| String::from_utf8_lossy(p).into_owned())
            .collect();
        if new.len() > MAX_NEW {
            return Err(format!(
                "{} files not ignored, too many to snapshot (a project's directory has fewer)",
                new.len()
            ));
        }
        // those too big, left out from now on
        let mut big = Vec::new();
        let size = MAX_FILE.to_string();
        for chunk in new.chunks(500) {
            let args: Vec<String> = chunk
                .iter()
                .filter(|p| !p.contains('\n'))
                .map(|p| format!("./{p}"))
                .collect();
            let args: Vec<&str> = args.iter().map(String::as_str).collect();
            let out = self.sh(BIG, &args, &[("SIZE", &size)], None)?;
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                if let Some(p) = line.strip_prefix("./") {
                    big.push(exclude_line(p));
                }
            }
        }
        let mut input = big.join("\n");
        input.push('\n');
        let reference = format!("refs/vcode/{session}");
        let flag = if big.is_empty() { "" } else { "big" };
        for _ in 0..20 {
            let out = self.sh(
                SNAPSHOT,
                &[&reference, flag],
                &[],
                (!big.is_empty()).then_some(input.as_bytes()),
            )?;
            if out.code == Some(9) {
                // another vcode snapshots the same directory
                std::thread::sleep(std::time::Duration::from_millis(100));
                continue;
            }
            return Self::ok(out, "snapshotting the files");
        }
        Err("snapshotting the files: the shadow repository stays locked".into())
    }

    /// The files put back as they are in the snapshot `to`, from `from`
    /// (the snapshot just taken): how many changed
    pub fn restore(&self, from: &str, to: &str) -> Result<usize, String> {
        let out = self.sh(RESTORE, &[from, to], &[], None)?;
        let n = Self::ok(out, "putting the files back")?;
        Ok(n.trim().parse().unwrap_or(0))
    }
}

/// The snapshots of the session `session` let go: git deletes them once
/// nothing else has them (here only)
pub fn forget(git: &Path, session: &str) {
    if git.is_dir() {
        let _ = Command::new("git")
            .arg("--git-dir")
            .arg(git)
            .args(["update-ref", "-d", &format!("refs/vcode/{session}")])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

/// The shadow repository tidied up, when git thinks it is time: the
/// snapshots no session has anymore deleted
pub fn tidy(git: &Path) {
    if git.is_dir() {
        let _ = Command::new("git")
            .arg("--git-dir")
            .arg(git)
            .args(["gc", "--auto", "--quiet"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("vcode-shadow-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn excluded() {
        assert_eq!(exclude_line("data/model.gguf"), "/data/model.gguf");
        assert_eq!(exclude_line("a[1]*?.bin"), "/a\\[1]\\*\\?.bin");
        assert_eq!(exclude_line("odd "), "/odd\\ ");
    }

    #[test]
    fn snapshots_and_put_back() {
        let root = scratch("files");
        let work = root.join("work");
        fs::create_dir_all(work.join("src")).unwrap();
        fs::write(work.join(".gitignore"), "target/\n").unwrap();
        fs::write(work.join("src/main.rs"), "fn main() {}\n").unwrap();
        fs::write(work.join("notes.txt"), "one\n").unwrap();
        fs::create_dir_all(work.join("target")).unwrap();
        fs::write(work.join("target/out"), "built\n").unwrap();
        let s = Shadow::here(root.join("shadow/work.git"), work.clone());
        let first = s.snapshot("s1").unwrap();
        assert_eq!(first.len(), 40, "{first}");
        // the same files: the same tree
        assert_eq!(s.snapshot("s1").unwrap(), first);

        // changed, added, removed, a big file
        fs::write(work.join("src/main.rs"), "fn main() { todo!() }\n").unwrap();
        fs::write(work.join("src/lib.rs"), "// new\n").unwrap();
        fs::create_dir_all(work.join("docs")).unwrap();
        fs::write(work.join("docs/a.md"), "# a\n").unwrap();
        fs::remove_file(work.join("notes.txt")).unwrap();
        let big = vec![7u8; MAX_FILE as usize + 1];
        fs::write(work.join("model.bin"), &big).unwrap();
        fs::write(work.join("target/out"), "built again\n").unwrap();
        let second = s.snapshot("s1").unwrap();
        assert_ne!(second, first);

        // back to the first
        let third = s.snapshot("s1").unwrap();
        assert_eq!(third, second);
        let n = s.restore(&third, &first).unwrap();
        assert_eq!(n, 4);
        assert_eq!(
            fs::read_to_string(work.join("src/main.rs")).unwrap(),
            "fn main() {}\n"
        );
        assert_eq!(fs::read_to_string(work.join("notes.txt")).unwrap(), "one\n");
        assert!(!work.join("src/lib.rs").exists());
        assert!(!work.join("docs").exists(), "an emptied directory goes");
        // what isn't snapshotted stays as it is
        assert_eq!(fs::read(work.join("model.bin")).unwrap().len(), big.len());
        assert_eq!(
            fs::read_to_string(work.join("target/out")).unwrap(),
            "built again\n"
        );
        // and forward again
        let back = s.snapshot("s1").unwrap();
        assert_eq!(back, first);
        s.restore(&back, &second).unwrap();
        assert!(work.join("src/lib.rs").exists() && !work.join("notes.txt").exists());

        // a snapshot that isn't there
        let e = s.restore(&second, &"0".repeat(40)).unwrap_err();
        assert!(e.contains("isn't there"), "{e}");
        // the session's snapshots let go
        forget(&root.join("shadow/work.git"), "s1");
        tidy(&root.join("shadow/work.git"));
        let _ = fs::remove_dir_all(&root);
    }
}
