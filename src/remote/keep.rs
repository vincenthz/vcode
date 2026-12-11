//! The sessions a vcode server keeps for its clients: their conversations'
//! tokens and the model's state after them, so that a session resumed on
//! the server goes on at once, as it would where vcode runs.
//!
//! They are kept as vcode keeps its own (see `docs/sessions.md`), in
//! `sessions/<client>/<id>/` of the server's directory: `meta.json` (the
//! model, its vocabulary, the level, the tokens), `tokens.bivt`, and at the
//! level `full` the state in `state/`, which `prefixes/` completes. The
//! state of all the clients' sessions is kept under the server's budget,
//! the least recently used going first; a session without it resumes from
//! its tokens. A client only reaches its own: the directory is its key's.

use std::fs;
use std::path::PathBuf;

use biv::transcript::{TokenEncoding, Transcript};

use crate::conv::{Conversation, LocalChat};
use crate::json::{self, obj};
use crate::session::{Level, now_ms, write_atomic};
use crate::state::{self, Written};

/// Where a server keeps its clients' sessions, and the state's budget
#[derive(Debug, Clone)]
pub struct Store {
    pub root: PathBuf,
    pub budget: u64,
}

/// The session a conversation is kept as
#[derive(Debug)]
pub struct Kept {
    id: String,
    level: Level,
    dir: PathBuf,
    /// its state as written, at the level full
    written: Option<Written>,
}

/// Whether `s` may name a directory: a session id (`20261210-143012-k3f9`)
/// or a key's text, nothing that leaves the directory
fn plain(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

impl Store {
    fn sessions(&self) -> PathBuf {
        self.root.join("sessions")
    }

    fn prefixes(&self) -> PathBuf {
        self.root.join("prefixes")
    }

    /// The directory of `client`'s session `id`
    fn dir(&self, client: &str, id: &str) -> Result<PathBuf, String> {
        if !plain(id) {
            return Err(format!("not a session id: {id:?}"));
        }
        let client: String = client
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        Ok(self.sessions().join(client).join(id))
    }

    /// The conversation kept as `client`'s session `id` at `level` from now
    /// on (`kept` the one it was), or not kept: at the level none, what was
    /// kept of the session goes
    pub fn keep(
        &self,
        client: &str,
        id: Option<&str>,
        level: Level,
        kept: Option<Kept>,
    ) -> Result<Option<Kept>, String> {
        let Some(id) = id else {
            return Ok(None);
        };
        let dir = self.dir(client, id)?;
        if level == Level::None {
            let _ = fs::remove_dir_all(&dir);
            return Ok(None);
        }
        Ok(Some(match kept {
            Some(mut k) if k.id == id => {
                if level != Level::Full {
                    state::drop_state(&k.dir);
                    k.written = None;
                }
                k.level = level;
                k
            }
            _ => Kept {
                id: id.to_string(),
                level,
                dir,
                written: None,
            },
        }))
    }

    /// The conversation `chat` of the model `model` (its vocabulary
    /// `vocab`) saved as `k`: its tokens, and at the level full what its
    /// state gained; the state of all sessions then trimmed to the budget.
    /// No state while it is its system prompt alone (cleared).
    pub fn save(
        &self,
        chat: &LocalChat<'_>,
        k: &mut Kept,
        model: &str,
        vocab: &str,
    ) -> Result<(), String> {
        let Some(t) = chat.transcript() else {
            return Ok(());
        };
        fs::create_dir_all(&k.dir).map_err(|e| format!("{}: {e}", k.dir.display()))?;
        let io = |e: std::io::Error| format!("{}: {e}", k.dir.display());
        write_atomic(
            &k.dir.join("tokens.bivt"),
            &t.to_bytes(TokenEncoding::Compact),
        )
        .map_err(io)?;
        let meta = obj([
            ("model", model.into()),
            ("vocab", vocab.into()),
            ("level", k.level.name().into()),
            ("tokens", t.tokens.len().into()),
            ("updated", now_ms().into()),
        ]);
        write_atomic(&k.dir.join("meta.json"), meta.line().as_bytes()).map_err(io)?;
        if t.tokens.len() <= chat.n_system() {
            state::drop_state(&k.dir);
            k.written = None;
        } else if k.level == Level::Full {
            state::save(chat, &mut k.written, &k.dir, &self.prefixes())?;
            state::trim(
                &self.sessions(),
                &self.prefixes(),
                self.budget,
                k.written.as_ref(),
            );
        }
        Ok(())
    }

    /// `client`'s session `id` put back in `chat`, if it is kept here with
    /// `tokens` tokens of the vocabulary `vocab`: from its state if it has
    /// it (true), else from its tokens; then kept at `level`. Why not,
    /// otherwise: the conversation is then empty or as it was.
    pub fn resume(
        &self,
        chat: &mut LocalChat<'_>,
        client: &str,
        (id, level, tokens): (&str, Level, usize),
        vocab: &str,
    ) -> Result<(Kept, bool), String> {
        let dir = self.dir(client, id)?;
        let meta = fs::read_to_string(dir.join("meta.json"))
            .ok()
            .and_then(|m| json::parse(&m).ok())
            .ok_or("not kept there")?;
        if meta.str("vocab") != Some(vocab) {
            return Err(format!(
                "kept there for {}, whose tokens this model doesn't read",
                meta.str("model").unwrap_or("another model")
            ));
        }
        let t = fs::read(dir.join("tokens.bivt"))
            .ok()
            .and_then(|b| Transcript::from_bytes(&b).ok())
            .ok_or("its tokens there can't be read")?;
        if t.tokens.len() != tokens {
            return Err(format!(
                "kept there with {} tokens, not {tokens}",
                t.tokens.len()
            ));
        }
        let mut k = Kept {
            id: id.to_string(),
            level,
            dir,
            written: None,
        };
        let full = level == Level::Full && meta.str("level") == Some("full");
        if full && state::has_state(&k.dir) {
            match state::restore(chat, &k.dir, &self.prefixes(), &t) {
                Ok(w) => {
                    k.written = Some(w);
                    return Ok((k, true));
                }
                // processed again below, its state written again
                Err(_) => state::drop_state(&k.dir),
            }
        }
        if !state::restore_from_prefix(chat, &self.prefixes(), &t) {
            chat.restore(&t).map_err(|e| e.to_string())?;
        }
        if level != Level::Full {
            state::drop_state(&k.dir);
        }
        Ok((k, false))
    }
}

/// How long a session no client went on with is kept
pub const KEPT_DAYS: u64 = 30;

impl Store {
    /// The sessions no client went on with for `days` deleted: the number
    pub fn prune(&self, days: u64) -> usize {
        let old = now_ms().saturating_sub(days * 86_400_000);
        let mut n = 0;
        let clients = fs::read_dir(self.sessions())
            .into_iter()
            .flatten()
            .flatten();
        for client in clients {
            for s in fs::read_dir(client.path()).into_iter().flatten().flatten() {
                let updated = fs::read_to_string(s.path().join("meta.json"))
                    .ok()
                    .and_then(|m| json::parse(&m).ok())
                    .and_then(|m| m.int("updated"))
                    .map_or(0, |t| t.max(0) as u64);
                if updated < old && fs::remove_dir_all(s.path()).is_ok() {
                    n += 1;
                }
            }
            // gone if empty
            let _ = fs::remove_dir(client.path());
        }
        n
    }
}

impl Kept {
    pub fn id(&self) -> &str {
        &self.id
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[test]
    fn names() {
        let s = Store {
            root: PathBuf::from("/srv"),
            budget: 0,
        };
        assert_eq!(
            s.dir("ab+/c=", "20261210-143012-k3f9").unwrap(),
            Path::new("/srv/sessions/ab__c_/20261210-143012-k3f9")
        );
        assert!(s.dir("a", "../b").is_err());
        assert!(s.dir("a", "").is_err());
        assert!(s.dir("a", "a/b").is_err());
        assert!(s.keep("a", Some(".."), Level::Full, None).is_err());
    }

    #[test]
    fn pruned() {
        let root = std::env::temp_dir().join(format!("vcode-keep-prune-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let s = Store {
            root: root.clone(),
            budget: 0,
        };
        let made = |client: &str, id: &str, updated: u64| {
            let d = s.dir(client, id).unwrap();
            fs::create_dir_all(&d).unwrap();
            let m = obj([("updated", updated.into())]);
            fs::write(d.join("meta.json"), m.line()).unwrap();
            d
        };
        let day = 86_400_000;
        let old = made("a", "1", now_ms() - 40 * day);
        let new = made("a", "2", now_ms() - day);
        let alone = made("b", "3", now_ms() - 31 * day);
        assert_eq!(s.prune(30), 2);
        assert!(!old.exists() && new.exists() && !alone.exists());
        assert!(
            !alone.parent().unwrap().exists(),
            "its client's directory too"
        );
        let _ = fs::remove_dir_all(&root);
    }
}
