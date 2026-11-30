//! The models a vcode server has: the GGUFs of its Hugging Face cache that
//! biv can run (and those named with `-m`), loaded or not, which it tells
//! its clients.

use std::path::{Path, PathBuf};

use biv::model::Config;
use biv::sampler::SamplerConfig;

/// A model a server has, loaded or not
#[derive(Debug, Clone, Default)]
pub struct Available {
    /// how `-m` names it: `hf.co/owner/repo:QUANT`
    pub spec: String,
    /// the model's name, as its GGUF gives it: what clients match
    pub name: String,
    /// the GGUF file's name (the first shard's)
    pub file: String,
    /// bytes of the file, of all its shards
    pub bytes: u64,
    /// tokens of context of a conversation, at most
    pub max_context: usize,
    /// its sampling settings, for clients without it
    pub sampling: SamplerConfig,
    /// in memory now
    pub loaded: bool,
    /// its conversations open
    pub busy: usize,
}

/// `spec` without what `resolve` ignores, to compare
fn plain(spec: &str) -> String {
    let s = ["hf.co/", "huggingface.co/"]
        .iter()
        .find_map(|p| spec.strip_prefix(p))
        .unwrap_or(spec);
    s.to_ascii_lowercase()
}

/// Which of `models` a client asking for `key` gets: the one `-m` names so,
/// else the one of that file, else one of that model's name; of those, a
/// loaded one first
pub fn pick<'a>(models: &'a [Available], key: &str) -> Option<&'a Available> {
    let tiers: [&dyn Fn(&Available) -> bool; 3] = [
        &|a| plain(&a.spec) == plain(key),
        &|a| a.file.eq_ignore_ascii_case(key),
        &|a| a.name.eq_ignore_ascii_case(key),
    ];
    tiers.iter().find_map(|t| {
        let mut all: Vec<&Available> = models.iter().filter(|a| t(a)).collect();
        // loaded first, then the smallest: the cheapest to load
        all.sort_by_key(|a| (!a.loaded, a.bytes));
        all.first().copied()
    })
}

/// The model `-m spec` names on this machine, if biv runs it: from the
/// cache, or a file
pub fn named(spec: &str) -> Result<Available, String> {
    let path = biv_cli::hf::resolve(spec)?;
    describe(spec.to_string(), &path).ok_or_else(|| format!("{spec}: not a model biv runs"))
}

/// The models of this machine's Hugging Face cache biv can run, by spec
pub fn available() -> Vec<Available> {
    let Ok(repos) = std::fs::read_dir(biv_cli::hf::cache_dir()) else {
        return Vec::new();
    };
    let mut all = Vec::new();
    for repo in repos.flatten() {
        let dir = repo.file_name().to_string_lossy().into_owned();
        let Some(repo_name) = dir
            .strip_prefix("models--")
            .and_then(|r| r.split_once("--"))
            .map(|(owner, name)| format!("{owner}/{name}"))
        else {
            continue;
        };
        let mut files = Vec::new();
        gguf_files(&repo.path().join("snapshots"), &mut files);
        for path in files {
            if let Some(a) = model(&repo_name, &path) {
                all.push(a);
            }
        }
    }
    all.sort_by(|a, b| a.spec.cmp(&b.spec));
    all.dedup_by(|a, b| a.spec == b.spec);
    all
}

/// The model of `path`, a GGUF of `repo`, if it is a model biv runs and
/// `-m` can name it
fn model(repo: &str, path: &Path) -> Option<Available> {
    let file = path.file_name()?.to_string_lossy().into_owned();
    let lower = file.to_ascii_lowercase();
    if lower.starts_with("mmproj") || (lower.contains("-of-") && !lower.contains("-00001-of-")) {
        return None;
    }
    // the name `resolve` finds it by: with its quant, or the repo alone
    let stem = file.strip_suffix(".gguf").unwrap_or(&file);
    let stem = stem.split("-00001-of-").next().unwrap_or(stem);
    let quant = stem.rsplit(['-', '.']).next().unwrap_or(stem);
    let same = |spec: &str| {
        biv_cli::hf::resolve(spec)
            .ok()
            .and_then(|p| std::fs::canonicalize(p).ok())
            == std::fs::canonicalize(path).ok()
    };
    let spec = [format!("hf.co/{repo}:{quant}"), format!("hf.co/{repo}")]
        .into_iter()
        .find(|s| same(s))?;
    describe(spec, path)
}

/// The model of the GGUF at `path`, named `spec`, if biv runs it
fn describe(spec: String, path: &Path) -> Option<Available> {
    let file = path.file_name()?.to_string_lossy().into_owned();
    let stem = file.strip_suffix(".gguf").unwrap_or(&file);
    let stem = stem.split("-00001-of-").next().unwrap_or(stem);
    // only the metadata is read: the tensors are mapped, not loaded
    let gguf = biv_cli::open_gguf(path).ok()?;
    let config = Config::from_gguf(&gguf).ok()?;
    Some(Available {
        spec,
        name: gguf.metadata.general.name.clone()?,
        bytes: bytes(path, stem),
        max_context: config.context_length,
        sampling: crate::agent::sampling_of(&gguf, None),
        file,
        loaded: false,
        busy: 0,
    })
}

fn gguf_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            gguf_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "gguf") {
            out.push(p);
        }
    }
}

/// Bytes of the model of `path`, all its shards: the files beside it named
/// `stem-0000N-of-…`
fn bytes(path: &Path, stem: &str) -> u64 {
    let size = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
    let file = path.file_name().unwrap_or_default().to_string_lossy();
    if !file.contains("-00001-of-") {
        return size(path);
    }
    let Some(Ok(dir)) = path.parent().map(std::fs::read_dir) else {
        return size(path);
    };
    let shard = format!("{stem}-");
    dir.flatten()
        .filter(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            n.starts_with(&shard) && n.contains("-of-") && n.ends_with(".gguf")
        })
        .map(|e| size(&e.path()))
        .sum()
}

/// `bytes` for people: `16.2 GB`
pub fn size(bytes: u64) -> String {
    let gb = bytes as f64 / 1e9;
    if gb >= 1.0 {
        format!("{gb:.1} GB")
    } else {
        format!("{} MB", bytes / 1_000_000)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(spec: &str, name: &str, bytes: u64, loaded: bool) -> Available {
        Available {
            spec: spec.into(),
            name: name.into(),
            file: format!("{}.gguf", spec.rsplit(':').next().unwrap()),
            bytes,
            loaded,
            ..Default::default()
        }
    }

    #[test]
    fn picked() {
        let all = [
            model("hf.co/u/Big-GGUF:BF16", "Big", 50, false),
            model("hf.co/u/Big-GGUF:Q4_1", "Big", 17, false),
            model("hf.co/u/Small-GGUF:Q8_0", "Small", 4, true),
        ];
        let spec = |k: &str| pick(&all, k).map(|a| a.spec.as_str());
        assert_eq!(spec("u/big-gguf:bf16"), Some("hf.co/u/Big-GGUF:BF16"));
        assert_eq!(spec("BF16.gguf"), Some("hf.co/u/Big-GGUF:BF16"));
        // by name: the smallest, unless one is loaded
        assert_eq!(spec("big"), Some("hf.co/u/Big-GGUF:Q4_1"));
        assert_eq!(spec("Small"), Some("hf.co/u/Small-GGUF:Q8_0"));
        assert_eq!(spec("Other"), None);
        let mut all = all.to_vec();
        all[0].loaded = true;
        assert_eq!(pick(&all, "Big").unwrap().spec, "hf.co/u/Big-GGUF:BF16");
    }

    #[test]
    fn sizes() {
        assert_eq!(size(16_200_000_000), "16.2 GB");
        assert_eq!(size(800_000_000), "800 MB");
    }
}
