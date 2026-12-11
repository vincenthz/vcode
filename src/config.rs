//! The configuration file, `$XDG_CONFIG_HOME/vcode/config` (or
//! `~/.config/vcode/config`), in the INI style:
//!
//! ```ini
//! # the sessions kept: full, tokens or none
//! [sessions]
//! record = full
//! # the model's state of all sessions, at most
//! state-budget = 32g
//! ```
//!
//! Sections in brackets, `key = value` lines (the value up to the end of the
//! line, the spaces around it removed), and comments on lines of their own,
//! from `#` or `;`. A section or key vcode doesn't know is a warning; a value
//! it can't read is an error, naming the file and the line. Flags override
//! what the file says.

use std::path::{Path, PathBuf};

use crate::session::Level;

/// What the configuration says, None for what it doesn't
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Settings {
    /// how much of the sessions is kept
    pub record: Option<Level>,
    /// bytes of the model's state of all sessions, at most
    pub state_budget: Option<u64>,
}

/// The file, where the user's configuration directory is
pub fn path() -> Option<PathBuf> {
    std::env::var_os("XDG_CONFIG_HOME")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
        .map(|d| d.join("vcode").join("config"))
}

/// The settings of the configuration file, the defaults without one, and
/// the warnings to show
pub fn load() -> Result<(Settings, Vec<String>), String> {
    let Some(path) = path() else {
        return Ok(Default::default());
    };
    match std::fs::read_to_string(&path) {
        Ok(text) => parse(&text, &path),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Default::default()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// The settings of a configuration file's `text`
fn parse(text: &str, path: &Path) -> Result<(Settings, Vec<String>), String> {
    let mut settings = Settings::default();
    let mut warnings = Vec::new();
    let mut section = String::new();
    for (n, line) in text.lines().enumerate() {
        let at = || format!("{}:{}", path.display(), n + 1);
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if let Some(name) = line.strip_prefix('[') {
            let name = name
                .strip_suffix(']')
                .ok_or_else(|| format!("{}: a section is [NAME]", at()))?;
            section = name.trim().to_string();
            if section != "sessions" {
                warnings.push(format!("{}: unknown section [{section}], left out", at()));
            }
            continue;
        }
        let (key, value) = line
            .split_once('=')
            .ok_or_else(|| format!("{}: expected key = value", at()))?;
        let (key, value) = (key.trim(), value.trim());
        match (section.as_str(), key) {
            ("sessions", "record") => {
                settings.record = Some(Level::parse(value).ok_or_else(|| {
                    format!("{}: record is full, tokens or none, not '{value}'", at())
                })?)
            }
            ("sessions", "state-budget") => {
                settings.state_budget = Some(crate::state::parse_size(value).ok_or_else(|| {
                    format!("{}: state-budget is a size, e.g. 32g, not '{value}'", at())
                })?)
            }
            // said once, for the section
            (s, _) if s != "sessions" => {}
            (_, key) => warnings.push(format!("{}: unknown key {key}, left out", at())),
        }
    }
    Ok((settings, warnings))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Result<(Settings, Vec<String>), String> {
        parse(text, Path::new("config"))
    }

    #[test]
    fn a_file() {
        let (s, w) = read(
            "# sessions\n\n[sessions]\n  record =  tokens  \n; a comment\n[colors]\ntheme = nord\n",
        )
        .unwrap();
        assert_eq!(s.record, Some(Level::Tokens));
        // the unknown section said once, its keys not
        assert_eq!(w.len(), 1, "{w:?}");
        assert!(
            w[0].contains("config:6") && w[0].contains("[colors]"),
            "{w:?}"
        );
    }

    #[test]
    fn empty() {
        assert_eq!(read("").unwrap(), (Settings::default(), vec![]));
    }

    #[test]
    fn budget() {
        let (s, w) = read("[sessions]\nstate-budget = 8g\n").unwrap();
        assert_eq!((s.state_budget, w.len()), (Some(8_000_000_000), 0));
        assert!(
            read("[sessions]\nstate-budget = lots\n")
                .unwrap_err()
                .contains("config:2")
        );
    }

    #[test]
    fn unknown_key() {
        let (s, w) = read("[sessions]\nrecord = none\nbudget = 3\n").unwrap();
        assert_eq!(s.record, Some(Level::None));
        assert!(w.len() == 1 && w[0].contains("budget"), "{w:?}");
    }

    #[test]
    fn errors() {
        let e = read("[sessions]\nrecord = most\n").unwrap_err();
        assert!(e.contains("config:2") && e.contains("most"), "{e}");
        assert!(read("[sessions\n").unwrap_err().contains("config:1"));
        assert!(
            read("[sessions]\nrecord\n")
                .unwrap_err()
                .contains("key = value")
        );
    }
}
