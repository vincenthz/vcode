//! Sessions: the conversations kept on disk, to go on with them later (see
//! docs/sessions.md).
//!
//! A session is a directory of `sessions/<project>/` in vcode's data
//! directory, `<project>` the working directory's name and a hash of its
//! path:
//!
//! - `events.jsonl`: what happened, one JSON object a line, appended as it
//!   happens: the record of the session, which the transcript is shown from
//!   when it is resumed;
//! - `tokens.bivt`: the conversation as the model's tokens (biv's
//!   [`Transcript`]), written at the end of each turn, which a resume
//!   processes again;
//! - `meta.json`: what the list of sessions shows, rewritten whole;
//! - `lock`: locked by the vcode that has the session open;
//! - `tokens.<n>.bivt`: the conversation of its segment `n` (before the
//!   `n+1`th compaction), for rewinds there.
//!
//! A fork (a rewind, `/fork`) starts as a prefix of another session, its
//! parent: its events are its parent's before a point, then its own, and
//! its parent is kept, hidden once deleted, as long as a fork needs it.
//!
//! [`Recorder`] keeps the session going on, [`Store`] the sessions of a
//! directory, and [`replay`] turns the events back into the messages the
//! interface showed.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use biv::chat::{Answer, Message, ToolCall};
use biv::transcript::{TokenEncoding, Transcript};

use crate::agent::Msg;
use crate::json::{self, Value, obj};
use crate::tools::{DiffLine, Tool};

/// Of the events' format
pub const VERSION: i64 = 1;

/// How much of a session is kept
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    /// the events, the tokens, and (from stage 2) the model's state
    Full,
    /// the events and the tokens
    Tokens,
    /// nothing
    None,
}

impl Level {
    pub fn parse(s: &str) -> Option<Level> {
        match s {
            "full" => Some(Level::Full),
            "tokens" => Some(Level::Tokens),
            "none" => Some(Level::None),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Level::Full => "full",
            Level::Tokens => "tokens",
            Level::None => "none",
        }
    }
}

/// Where a session was made
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Interactive,
    /// `-p`
    Headless,
}

impl Source {
    fn name(self) -> &'static str {
        match self {
            Source::Interactive => "interactive",
            Source::Headless => "headless",
        }
    }
}

/// Where a session's title comes from
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Titled {
    /// its first message
    First,
    /// the model's
    Model,
    /// the user's: nothing else names it then
    User,
}

impl Titled {
    fn name(self) -> &'static str {
        match self {
            Titled::First => "first",
            Titled::Model => "model",
            Titled::User => "user",
        }
    }

    fn parse(s: &str) -> Titled {
        match s {
            "model" => Titled::Model,
            "user" => Titled::User,
            _ => Titled::First,
        }
    }
}

/// Milliseconds since the epoch
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// Year, month, day, hours, minutes, seconds of `ms`, in UTC
fn civil(ms: u64) -> (i64, i64, i64, u64, u64, u64) {
    let secs = ms / 1000;
    // Howard Hinnant's algorithm, as in prompt.rs
    let z = (secs / 86400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    let s = secs % 86400;
    (y, m, d, s / 3600, s % 3600 / 60, s % 60)
}

/// `ms` as a date, YYYY-MM-DD HH:MM in UTC
pub fn date(ms: u64) -> String {
    let (y, m, d, h, mi, _) = civil(ms);
    format!("{y:04}-{m:02}-{d:02} {h:02}:{mi:02}")
}

/// How long ago `ms` was, as shown
pub fn ago(ms: u64, now: u64) -> String {
    let s = now.saturating_sub(ms) / 1000;
    match s {
        0..60 => "just now".into(),
        60..3600 => format!("{}m ago", s / 60),
        3600..86400 => format!("{}h ago", s / 3600),
        86400..2_592_000 => format!("{}d ago", s / 86400),
        _ => date(ms)[..10].to_string(),
    }
}

/// A new session's id: when it starts, in UTC, then random, so that ids
/// sort by time
fn new_id(ms: u64) -> String {
    let (y, m, d, h, mi, s) = civil(ms);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    let mut r = crate::sandbox::fnv(&format!("{ms} {nanos} {}", std::process::id()));
    let digits = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let rand: String = (0..4)
        .map(|_| {
            let c = digits[(r % 36) as usize] as char;
            r /= 36;
            c
        })
        .collect();
    format!("{y:04}{m:02}{d:02}-{h:02}{mi:02}{s:02}-{rand}")
}

/// `s` on one line, cut to `n` characters at most
pub fn one_line(s: &str, n: usize) -> String {
    let line = s
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    match line.char_indices().nth(n) {
        Some((i, _)) => format!("{}…", &line[..i]),
        None => line.to_string(),
    }
}

/// A session, as listed: its `meta.json`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Meta {
    pub id: String,
    pub title: String,
    pub titled: Titled,
    /// its first message, on a line
    pub first: String,
    pub created: u64,
    pub updated: u64,
    /// the model, as `-m` names it
    pub model: String,
    pub level: Level,
    /// the user's messages
    pub turns: usize,
    /// of the conversation, at its last turn
    pub tokens: usize,
    pub source: Source,
    /// the working directory
    pub cwd: String,
    /// of a fork
    pub parent: Option<Parent>,
    /// deleted by the user, kept for its forks
    pub deleted: bool,
    /// the vcode server its model ran on last, which keeps it too
    pub server: Option<String>,
    /// where it is: not saved
    pub dir: PathBuf,
}

/// Where a fork starts in its parent
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parent {
    pub id: String,
    /// the first of the parent's events the fork doesn't have
    pub seq: i64,
    /// tokens of the conversation then
    pub pos: usize,
}

impl Parent {
    pub fn to_json(&self) -> Value {
        obj([
            ("id", self.id.as_str().into()),
            ("seq", self.seq.into()),
            ("pos", self.pos.into()),
        ])
    }

    pub fn from_json(v: &Value) -> Option<Parent> {
        Some(Parent {
            id: v.str("id")?.to_string(),
            seq: v.int("seq")?,
            pos: v.usize("pos").unwrap_or(0),
        })
    }
}

impl Meta {
    fn to_json(&self) -> Value {
        obj([
            ("v", VERSION.into()),
            ("id", self.id.as_str().into()),
            ("title", self.title.as_str().into()),
            ("titled", self.titled.name().into()),
            ("first", self.first.as_str().into()),
            ("created", self.created.into()),
            ("updated", self.updated.into()),
            ("model", self.model.as_str().into()),
            ("level", self.level.name().into()),
            ("turns", self.turns.into()),
            ("tokens", self.tokens.into()),
            ("source", self.source.name().into()),
            ("cwd", self.cwd.as_str().into()),
        ])
        .with("parent", self.parent.as_ref().map(Parent::to_json))
        .with("deleted", self.deleted.then_some(true))
        .with("server", self.server.as_deref())
    }

    fn from_json(v: &Value, dir: PathBuf) -> Option<Meta> {
        let s = |k: &str| v.str(k).unwrap_or("").to_string();
        let n = |k: &str| v.int(k).unwrap_or(0).max(0) as u64;
        Some(Meta {
            id: v.str("id")?.to_string(),
            title: s("title"),
            titled: Titled::parse(v.str("titled").unwrap_or("")),
            first: s("first"),
            created: n("created"),
            updated: n("updated"),
            model: s("model"),
            level: Level::parse(v.str("level").unwrap_or("")).unwrap_or(Level::Tokens),
            turns: n("turns") as usize,
            tokens: n("tokens") as usize,
            source: if v.str("source") == Some("headless") {
                Source::Headless
            } else {
                Source::Interactive
            },
            cwd: s("cwd"),
            parent: v.get("parent").and_then(Parent::from_json),
            deleted: v.bool("deleted").unwrap_or(false),
            server: v.str("server").map(str::to_string),
            dir,
        })
    }

    fn read(dir: &Path) -> Option<Meta> {
        let text = fs::read_to_string(dir.join("meta.json")).ok()?;
        Meta::from_json(&json::parse(&text).ok()?, dir.to_path_buf())
    }

    fn write(&self) -> std::io::Result<()> {
        write_atomic(
            &self.dir.join("meta.json"),
            self.to_json().line().as_bytes(),
        )
    }
}

/// `bytes` in `path`, through a temporary file renamed over it: never half
/// written
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path)
}

/// The bytes of the files of `dir`, and of its directories'
fn dir_bytes(dir: &Path) -> u64 {
    fs::read_dir(dir).map_or(0, |entries| {
        entries
            .flatten()
            .filter_map(|e| Some((e.path(), e.metadata().ok()?)))
            .map(|(p, m)| if m.is_dir() { dir_bytes(&p) } else { m.len() })
            .sum()
    })
}

/// `n` bytes, as shown
pub fn bytes(n: u64) -> String {
    match n {
        0..1000 => format!("{n} B"),
        1000..1_000_000 => format!("{:.1} KB", n as f64 / 1e3),
        1_000_000..1_000_000_000 => format!("{:.1} MB", n as f64 / 1e6),
        _ => format!("{:.1} GB", n as f64 / 1e9),
    }
}

/// The lock of the session in `dir`, taken: held as long as the file is
fn lock(dir: &Path) -> Result<File, String> {
    let f = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join("lock"))
        .map_err(|e| format!("{}: {e}", dir.display()))?;
    // a process being started (forked, not yet run) holds a copy of the
    // lock of a session just closed, for a moment: tried again until then
    for _ in 0..LOCK_TRIES {
        match f.try_lock() {
            Ok(()) => return Ok(f),
            Err(std::fs::TryLockError::WouldBlock) => {
                std::thread::sleep(std::time::Duration::from_millis(10))
            }
            Err(std::fs::TryLockError::Error(e)) => return Err(format!("{}: {e}", dir.display())),
        }
    }
    Err("the session is open in another vcode".into())
}

/// Times a session's lock is tried, 10 ms apart
const LOCK_TRIES: usize = 30;

/// Whether another vcode has the session in `dir` open
fn locked(dir: &Path) -> bool {
    matches!(lock(dir), Err(e) if e.contains("another vcode"))
}

/// A session read back
pub struct Saved {
    pub meta: Meta,
    /// its header, then a fork's parent's events, then its own
    pub events: Vec<Value>,
    /// of `events`, after the header, those of the parent
    pub inherited: usize,
    /// None when it has none, or they can't be read
    pub tokens: Option<Transcript>,
}

impl Saved {
    /// The session's first event, its settings
    pub fn header(&self) -> Option<&Value> {
        self.events
            .first()
            .filter(|e| e.str("type") == Some("session"))
    }
}

/// The events of the session in `dir`, a fork's parent's first (after its
/// header): and how many are its parent's
pub fn events_of(dir: &Path) -> Result<(Vec<Value>, usize), String> {
    events_in(dir, 0)
}

fn events_in(dir: &Path, depth: usize) -> Result<(Vec<Value>, usize), String> {
    let text = fs::read_to_string(dir.join("events.jsonl")).map_err(|e| e.to_string())?;
    let mut own = read_events(&text)?;
    let parent = own
        .first()
        .filter(|h| h.str("type") == Some("session"))
        .and_then(|h| h.get("parent"))
        .and_then(Parent::from_json);
    let (Some(p), Some(project)) = (parent, dir.parent()) else {
        return Ok((own, 0));
    };
    if depth > 100 {
        return Err("forks of forks, too deep".into());
    }
    let (theirs, _) = events_in(&project.join(&p.id), depth + 1)
        .map_err(|e| format!("its parent session {}: {e}", p.id))?;
    let theirs: Vec<Value> = theirs
        .into_iter()
        .skip(1)
        .filter(|e| e.int("seq").is_some_and(|s| s < p.seq))
        .collect();
    let n = theirs.len();
    let rest = own.split_off(1.min(own.len()));
    own.extend(theirs);
    own.extend(rest);
    Ok((own, n))
}

/// The tokens of the conversation of segment `n` of the session in `dir`
pub fn segment_tokens(dir: &Path, n: usize) -> Option<Transcript> {
    let b = fs::read(dir.join(format!("tokens.{n}.bivt"))).ok()?;
    Transcript::from_bytes(&b).ok()
}

/// Whether events, as lines, have a message of the user
fn has_user<'a>(mut lines: impl Iterator<Item = &'a str>) -> bool {
    lines.any(|l| json::parse(l).is_ok_and(|e| e.str("type") == Some("user")))
}

/// The events of an `events.jsonl`: a last line cut short (a crash while it
/// was written) is left out
fn read_events(text: &str) -> Result<Vec<Value>, String> {
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let mut events = Vec::with_capacity(lines.len());
    for (i, line) in lines.iter().enumerate() {
        match json::parse(line) {
            Ok(v) => events.push(v),
            Err(_) if i + 1 == lines.len() => break,
            Err(e) => return Err(format!("line {}: {e}", i + 1)),
        }
    }
    Ok(events)
}

/// Where the sessions are: `sessions/` in vcode's data directory
#[derive(Debug, Clone)]
pub struct Store {
    /// where the projects' directories are
    pub root: PathBuf,
}

impl Default for Store {
    fn default() -> Store {
        Store {
            root: crate::sandbox::data_dir().join("sessions"),
        }
    }
}

impl Store {
    #[cfg(test)]
    pub fn at(root: PathBuf) -> Store {
        Store { root }
    }

    /// The directory of the sessions of the working directory `cwd`
    fn project(&self, cwd: &Path) -> PathBuf {
        self.root.join(crate::sandbox::project_id(cwd))
    }

    /// The shadow repository of the files of the working directory whose
    /// sessions are in `project`
    pub fn shadow_of(&self, project: &Path) -> PathBuf {
        let name = project.file_name().unwrap_or_default().to_string_lossy();
        self.root
            .parent()
            .unwrap_or(&self.root)
            .join("shadow")
            .join(format!("{name}.git"))
    }

    /// The shadow repository of `cwd`'s files
    pub fn shadow(&self, cwd: &Path) -> PathBuf {
        self.shadow_of(&self.project(cwd))
    }

    /// The sessions of the directory `dir`, those deleted but kept for
    /// their forks included
    fn metas(dir: &Path) -> Vec<Meta> {
        let Ok(entries) = fs::read_dir(dir) else {
            return Vec::new();
        };
        let mut metas: Vec<Meta> = entries
            .flatten()
            .filter_map(|e| Meta::read(&e.path()))
            .collect();
        metas.sort_by(|a, b| b.updated.cmp(&a.updated).then(b.id.cmp(&a.id)));
        metas
    }

    /// The sessions of `cwd`, the last updated first; the headless ones
    /// only if `all`
    pub fn list(&self, cwd: &Path, all: bool) -> Vec<Meta> {
        let mut metas = Store::metas(&self.project(cwd));
        metas.retain(|m| !m.deleted && (all || m.source == Source::Interactive));
        metas
    }

    /// The last session of `cwd`
    pub fn last(&self, cwd: &Path, all: bool) -> Option<Meta> {
        self.list(cwd, all).into_iter().next()
    }

    /// The session of `cwd` that `query` names: its id, the start of its id,
    /// or its title
    pub fn find(&self, cwd: &Path, query: &str) -> Result<Meta, String> {
        let metas = self.list(cwd, true);
        let none = || {
            format!(
                "no session '{query}' in {} (vcode sessions list)",
                cwd.display()
            )
        };
        if let Some(m) = metas.iter().find(|m| m.id == query) {
            return Ok(m.clone());
        }
        let by_id: Vec<&Meta> = metas.iter().filter(|m| m.id.starts_with(query)).collect();
        let by_title: Vec<&Meta> = metas
            .iter()
            .filter(|m| m.title.eq_ignore_ascii_case(query.trim()))
            .collect();
        let found = if by_id.is_empty() { by_title } else { by_id };
        match found[..] {
            [] => Err(none()),
            [m] => Ok(m.clone()),
            _ => Err(format!(
                "'{query}' could be {}: say which",
                found
                    .iter()
                    .map(|m| m.id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        }
    }

    /// The session `id` of `cwd`, read back
    pub fn load(&self, cwd: &Path, id: &str) -> Result<Saved, String> {
        let meta = self.find(cwd, id)?;
        let (events, inherited) =
            events_of(&meta.dir).map_err(|e| format!("session {}: {e}", meta.id))?;
        let tokens = fs::read(meta.dir.join("tokens.bivt"))
            .ok()
            .and_then(|b| Transcript::from_bytes(&b).ok());
        Ok(Saved {
            meta,
            events,
            inherited,
            tokens,
        })
    }

    /// A fork of the session `parent`, made on disk (its header, its meta,
    /// its tokens `transcript`, in its segment `segment`), not opened: its
    /// events `parent`'s before `at.seq`, then those recorded once it is;
    /// `header` the first, its settings
    #[allow(clippy::too_many_arguments)]
    pub fn fork(
        &self,
        parent: &Meta,
        mut header: Value,
        at: Parent,
        title: &str,
        titled: Titled,
        turns: usize,
        source: Source,
        transcript: Option<&Transcript>,
        segment: usize,
    ) -> Result<Meta, String> {
        let t = now_ms();
        let id = new_id(t);
        let project = parent.dir.parent().ok_or("a session without a directory")?;
        let dir = project.join(&id);
        header.set("id", id.as_str());
        header.set("source", source.name());
        header.set("parent", at.to_json());
        let meta = Meta {
            id,
            title: one_line(title, 200),
            titled,
            first: parent.first.clone(),
            created: t,
            updated: t,
            model: parent.model.clone(),
            level: parent.level,
            turns,
            tokens: transcript.map_or(at.pos, Transcript::len),
            source,
            cwd: parent.cwd.clone(),
            parent: Some(at),
            deleted: false,
            server: None,
            dir: dir.clone(),
        };
        let made = (|| -> std::io::Result<()> {
            fs::create_dir_all(&dir)?;
            let header = prepend(header, [("seq", 0i64.into()), ("t", t.into())]);
            fs::write(dir.join("events.jsonl"), format!("{}\n", header.line()))?;
            if let Some(t) = transcript {
                write_atomic(
                    &dir.join("tokens.bivt"),
                    &t.to_bytes(TokenEncoding::Compact),
                )?;
            }
            // the conversations of the segments before, for rewinds there
            for n in 0..segment {
                let name = format!("tokens.{n}.bivt");
                let from = parent.dir.join(&name);
                if from.exists() {
                    fs::copy(from, dir.join(&name))?;
                }
            }
            meta.write()
        })();
        if let Err(e) = made {
            let _ = fs::remove_dir_all(&dir);
            return Err(format!("forking session {}: {e}", parent.id));
        }
        Ok(meta)
    }

    /// The forks of `cwd` that have nothing of their own (made by a rewind,
    /// then left) deleted, unless open: a session is never kept before its
    /// first message
    pub fn sweep(&self, cwd: &Path) {
        for m in Store::metas(&self.project(cwd)) {
            if m.parent.is_some()
                && !m.deleted
                && !locked(&m.dir)
                && fs::read_to_string(m.dir.join("events.jsonl"))
                    .is_ok_and(|t| !has_user(t.lines().skip(1)))
            {
                let _ = self.remove(&m);
            }
        }
    }

    /// The sessions of the directory `project` forked from `id`
    fn forks_of(project: &Path, id: &str) -> Vec<Meta> {
        Store::metas(project)
            .into_iter()
            .filter(|m| m.parent.as_ref().is_some_and(|p| p.id == id))
            .collect()
    }

    /// Delete the session of `meta`: hidden, its model's state but what
    /// its forks use deleted, while it has forks; its files otherwise, and
    /// its parent's if it was kept for it only
    fn remove(&self, meta: &Meta) -> Result<(), String> {
        let project = meta.dir.parent().ok_or("a session without a directory")?;
        let fail = |e: std::io::Error| format!("session {}: {e}", meta.id);
        if !Store::forks_of(project, &meta.id).is_empty() {
            let mut m = meta.clone();
            m.deleted = true;
            m.write().map_err(fail)?;
            crate::state::drop_state(&meta.dir);
            return Ok(());
        }
        fs::remove_dir_all(&meta.dir).map_err(fail)?;
        crate::shadow::forget(&self.shadow_of(project), &meta.id);
        if let Some(p) = &meta.parent
            && let Some(pm) = Meta::read(&project.join(&p.id))
            && pm.deleted
            && !locked(&pm.dir)
        {
            let _ = self.remove(&pm);
        }
        Ok(())
    }

    /// Name the session `query` of `cwd`
    pub fn rename(&self, cwd: &Path, query: &str, title: &str) -> Result<Meta, String> {
        let mut meta = self.find(cwd, query)?;
        if locked(&meta.dir) {
            return Err(format!(
                "session {} is open in another vcode: /rename it there",
                meta.id
            ));
        }
        meta.title = one_line(title, 200);
        meta.titled = Titled::User;
        let ev = obj([
            ("seq", Value::Null),
            ("t", now_ms().into()),
            ("type", "title".into()),
            ("text", meta.title.as_str().into()),
            ("titled", "user".into()),
        ]);
        append_event(&meta.dir, ev).map_err(|e| format!("session {}: {e}", meta.id))?;
        meta.write()
            .map_err(|e| format!("session {}: {e}", meta.id))?;
        Ok(meta)
    }

    /// Delete the session `query` of `cwd`, unless it is open
    pub fn delete(&self, cwd: &Path, query: &str) -> Result<Meta, String> {
        let meta = self.find(cwd, query)?;
        if locked(&meta.dir) {
            return Err(format!("session {} is open in another vcode", meta.id));
        }
        self.remove(&meta)?;
        Ok(meta)
    }

    /// The events of the session `query` of `cwd`, as JSON lines
    pub fn export(&self, cwd: &Path, query: &str) -> Result<(Meta, String), String> {
        let meta = self.find(cwd, query)?;
        let (events, _) = events_of(&meta.dir).map_err(|e| format!("session {}: {e}", meta.id))?;
        let mut out = String::new();
        for ev in events {
            out.push_str(&ev.line());
            out.push('\n');
        }
        Ok((meta, out))
    }

    /// Delete the sessions not updated since `before` (ms), of `cwd`, or of
    /// every directory without one; those open are kept
    pub fn prune(&self, cwd: Option<&Path>, before: u64) -> Vec<Meta> {
        let projects: Vec<PathBuf> = match cwd {
            Some(c) => vec![self.project(c)],
            None => fs::read_dir(&self.root).map_or(Vec::new(), |entries| {
                entries.flatten().map(|e| e.path()).collect()
            }),
        };
        let mut deleted = Vec::new();
        for p in projects {
            // forks first: their parents may go with them
            for m in Store::metas(&p) {
                if !m.deleted && m.updated < before && !locked(&m.dir) && self.remove(&m).is_ok() {
                    deleted.push(m);
                }
            }
            crate::shadow::tidy(&self.shadow_of(&p));
            // an empty project's directory goes too
            let _ = fs::remove_dir(&p);
        }
        deleted
    }
}

/// `ev` appended to the events of the session in `dir`, its `seq` the next
fn append_event(dir: &Path, mut ev: Value) -> std::io::Result<()> {
    let path = dir.join("events.jsonl");
    let text = fs::read_to_string(&path)?;
    // a fork's after its parent's
    let next = events_of(dir)
        .ok()
        .and_then(|(e, _)| e.iter().filter_map(|e| e.int("seq")).max())
        .map_or(0, |s| s + 1);
    ev.set("seq", next);
    let mut f = OpenOptions::new().append(true).open(&path)?;
    // after a line cut short, on a line of its own
    let sep = if text.is_empty() || text.ends_with('\n') {
        ""
    } else {
        "\n"
    };
    f.write_all(format!("{sep}{}\n", ev.line()).as_bytes())
}

/// The session going on, shared by the agent and its subagents' threads
#[derive(Clone)]
pub struct Log(Arc<Mutex<Recorder>>);

impl Log {
    pub fn new(store: Store, cwd: PathBuf, source: Source, level: Level) -> Log {
        Log(Arc::new(Mutex::new(Recorder::new(
            store, cwd, source, level,
        ))))
    }

    pub fn lock(&self) -> MutexGuard<'_, Recorder> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Record `ev`
    pub fn record(&self, ev: Value) {
        self.lock().record(ev);
    }
}

/// The session going on: its events, in memory whatever the level, and on
/// disk unless the level is none. Nothing is written before its first
/// message: [`Recorder::begin`].
pub struct Recorder {
    store: Store,
    cwd: PathBuf,
    source: Source,
    level: Level,
    /// the events, as written: the header first
    lines: Vec<String>,
    /// of `lines`, after the header, those of a fork's parent: not written
    inherited: usize,
    /// recorded before the session began, written after its header
    pending: Vec<Value>,
    /// the next event's
    seq: i64,
    /// once it began
    meta: Option<Meta>,
    /// `events.jsonl`, while on disk
    file: Option<File>,
    /// the session's lock, while on disk
    lock: Option<File>,
    /// its first message, for its title
    first_message: Option<String>,
    /// the text of its first answer, for its title
    first_answer: Option<String>,
    /// the model was asked for a title
    named: bool,
    /// the first error writing it, not said yet
    error: Option<String>,
    failed: bool,
}

impl Recorder {
    fn new(store: Store, cwd: PathBuf, source: Source, level: Level) -> Recorder {
        Recorder {
            store,
            cwd,
            source,
            level,
            lines: Vec::new(),
            inherited: 0,
            pending: Vec::new(),
            seq: 0,
            meta: None,
            file: None,
            lock: None,
            first_message: None,
            first_answer: None,
            named: false,
            error: None,
            failed: false,
        }
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    pub fn source(&self) -> Source {
        self.source
    }

    /// The working directory, whose sessions these are
    pub fn cwd(&self) -> &Path {
        &self.cwd
    }

    pub fn level(&self) -> Level {
        self.level
    }

    /// Whether it began: it has had a message
    pub fn began(&self) -> bool {
        self.meta.is_some()
    }

    pub fn meta(&self) -> Option<&Meta> {
        self.meta.as_ref()
    }

    pub fn id(&self) -> Option<&str> {
        self.meta.as_ref().map(|m| m.id.as_str())
    }

    /// The first error writing the session, once
    pub fn take_error(&mut self) -> Option<String> {
        self.error.take()
    }

    fn failed(&mut self, what: &str, e: impl std::fmt::Display) {
        if !self.failed {
            self.failed = true;
            self.error = Some(format!(
                "the session can't be saved ({what}: {e}); it goes on unsaved"
            ));
        }
    }

    /// The session begins, with its first message: `header` its settings,
    /// `model` its model as `-m` names it
    pub fn begin(&mut self, mut header: Value, first: &str, model: &str) {
        let t = now_ms();
        let id = new_id(t);
        header.set("id", id.as_str());
        header.set("cwd", self.cwd.to_string_lossy().as_ref());
        header.set("source", self.source.name());
        let title = one_line(first, 100);
        self.meta = Some(Meta {
            id,
            title: title.clone(),
            titled: Titled::First,
            first: one_line(first, 200),
            created: t,
            updated: t,
            model: model.to_string(),
            level: self.level,
            turns: 0,
            tokens: 0,
            source: self.source,
            cwd: self.cwd.to_string_lossy().into_owned(),
            parent: None,
            deleted: false,
            server: None,
            dir: PathBuf::new(),
        });
        self.first_message = Some(first.to_string());
        self.seq = 0;
        self.push(header);
        for ev in std::mem::take(&mut self.pending) {
            self.push(ev);
        }
        if self.level != Level::None {
            self.persist();
        }
    }

    /// Record `ev`: written at once if the session is on disk, after its
    /// header once it begins otherwise
    pub fn record(&mut self, mut ev: Value) {
        if ev.get("t").is_none() {
            ev.set("t", now_ms());
        }
        if self.meta.is_none() {
            self.pending.push(ev);
            return;
        }
        match ev.str("type") {
            Some("user") => {
                if let Some(m) = &mut self.meta {
                    m.turns += 1;
                }
            }
            Some("answer") if self.first_answer.is_none() => {
                self.first_answer = ev
                    .str("text")
                    .filter(|t| !t.trim().is_empty())
                    .map(str::to_string);
            }
            // rebuilt for another model, which goes on with it
            Some("model") => {
                if let (Some(m), Some(spec)) = (&mut self.meta, ev.str("spec")) {
                    m.model = spec.to_string();
                }
                self.push(ev);
                self.write_meta();
                return;
            }
            _ => {}
        }
        self.push(ev);
    }

    /// `ev` with its `seq`, in the lines, and on disk
    fn push(&mut self, ev: Value) {
        let t = ev.get("t").cloned().unwrap_or_else(|| now_ms().into());
        let ev = prepend(ev, [("seq", self.seq.into()), ("t", t)]);
        self.seq += 1;
        let line = ev.line();
        if let Some(f) = &mut self.file
            && let Err(e) = f.write_all(format!("{line}\n").as_bytes())
        {
            self.failed("events", e);
        }
        self.lines.push(line);
    }

    /// The session on disk: its directory made, locked, its events and
    /// meta written
    fn persist(&mut self) {
        let Some(meta) = &mut self.meta else {
            return;
        };
        let dir = self.store.project(&self.cwd).join(&meta.id);
        meta.dir = dir.clone();
        meta.level = self.level;
        // a fork's parent gone since: its events written here
        if self.inherited > 0
            && let Some(p) = &meta.parent
            && !dir.with_file_name(&p.id).join("events.jsonl").exists()
        {
            meta.parent = None;
            self.inherited = 0;
            if let Some(h) = self.lines.first_mut()
                && let Ok(mut v) = json::parse(h)
            {
                v.set("parent", Value::Null);
                *h = v.line();
            }
        }
        let inherited = self.inherited;
        let made = fs::create_dir_all(&dir)
            .map_err(|e| e.to_string())
            .and_then(|_| lock(&dir))
            .and_then(|lock| {
                let mut f = File::create(dir.join("events.jsonl")).map_err(|e| e.to_string())?;
                let own = self
                    .lines
                    .iter()
                    .take(1)
                    .chain(self.lines.iter().skip(1 + inherited));
                let mut all = own.cloned().collect::<Vec<_>>().join("\n");
                all.push('\n');
                f.write_all(all.as_bytes()).map_err(|e| e.to_string())?;
                Ok((lock, f))
            });
        match made {
            Ok((lock, f)) => {
                self.lock = Some(lock);
                self.file = Some(f);
                self.write_meta();
            }
            Err(e) => self.failed(&dir.display().to_string(), e),
        }
    }

    fn write_meta(&mut self) {
        if self.file.is_none() {
            return;
        }
        if let Some(m) = &self.meta
            && let Err(e) = m.write()
        {
            let dir = m.dir.display().to_string();
            self.failed(&dir, e);
        }
    }

    /// A turn is over: the conversation's `tokens` (its transcript, if the
    /// model is here) written
    pub fn turn(&mut self, transcript: Option<&Transcript>, tokens: usize) {
        if self.meta.is_none() {
            return;
        }
        self.record(obj([("type", "turn".into()), ("tokens", tokens.into())]));
        if let Some(m) = &mut self.meta {
            m.tokens = tokens;
            m.updated = now_ms();
        }
        self.write_tokens(transcript);
        self.write_meta();
    }

    /// The conversation of segment `n` kept, as it ends: a compaction
    /// starts the next
    pub fn keep_tokens(&mut self, n: usize, transcript: Option<&Transcript>) {
        let (Some(t), Some(m), Some(_)) = (transcript, &self.meta, &self.file) else {
            return;
        };
        let path = m.dir.join(format!("tokens.{n}.bivt"));
        if let Err(e) = write_atomic(&path, &t.to_bytes(TokenEncoding::Compact)) {
            self.failed("tokens", e);
        }
    }

    /// The vcode server the session's model runs on, which keeps it too
    pub fn set_server(&mut self, server: Option<&str>) {
        let Some(m) = &mut self.meta else {
            return;
        };
        if m.server.as_deref() != server {
            m.server = server.map(str::to_string);
            self.write_meta();
        }
    }

    /// The next event's `seq`
    pub fn seq(&self) -> i64 {
        self.seq
    }

    /// The session's events so far, its header first
    pub fn events(&self) -> Vec<Value> {
        self.lines
            .iter()
            .filter_map(|l| json::parse(l).ok())
            .collect()
    }

    /// Go on in `fork`, made from the session going on where it is: its
    /// events from now on recorded there
    pub fn go_on_in(&mut self, fork: Meta) -> Result<(), String> {
        let lock = lock(&fork.dir)?;
        self.drop_if_empty();
        let file = OpenOptions::new()
            .append(true)
            .open(fork.dir.join("events.jsonl"))
            .map_err(|e| format!("session {}: {e}", fork.id))?;
        let header = fs::read_to_string(fork.dir.join("events.jsonl"))
            .map_err(|e| format!("session {}: {e}", fork.id))?;
        let header = header.lines().next().unwrap_or("").to_string();
        self.lock = Some(lock);
        self.file = Some(file);
        if let Some(h) = self.lines.first_mut() {
            *h = header;
        }
        self.inherited = self.lines.len().saturating_sub(1);
        self.named = fork.titled != Titled::First;
        self.meta = Some(fork);
        Ok(())
    }

    fn write_tokens(&mut self, transcript: Option<&Transcript>) {
        let (Some(t), Some(m), Some(_)) = (transcript, &self.meta, &self.file) else {
            return;
        };
        let path = m.dir.join("tokens.bivt");
        if let Err(e) = write_atomic(&path, &t.to_bytes(TokenEncoding::Compact)) {
            self.failed("tokens", e);
        }
    }

    /// Keep `level` of the session from now on: none deletes what was
    /// written, from none writes it all (the conversation's `transcript`
    /// with it)
    pub fn set_level(&mut self, level: Level, transcript: Option<&Transcript>) {
        let old = std::mem::replace(&mut self.level, level);
        if old == level {
            return;
        }
        if let Some(m) = &mut self.meta {
            m.level = level;
        }
        match (old, level) {
            (_, Level::None) => {
                self.file = None;
                self.lock = None;
                // kept, hidden, if forks need it
                if let Some(m) = &self.meta
                    && !m.dir.as_os_str().is_empty()
                {
                    let _ = self.store.remove(m);
                }
            }
            (Level::None, _) => {
                if self.meta.is_some() {
                    self.persist();
                    self.write_tokens(transcript);
                }
            }
            _ => self.write_meta(),
        }
        self.record(obj([
            ("type", "settings".into()),
            ("level", level.name().into()),
        ]));
    }

    /// Name the session: the user's name always, the model's unless the
    /// user named it
    pub fn set_title(&mut self, title: &str, by: Titled) {
        let title = one_line(title, 200);
        let Some(m) = &mut self.meta else {
            return;
        };
        if title.is_empty() || (by == Titled::Model && m.titled == Titled::User) {
            return;
        }
        m.title = title.clone();
        m.titled = by;
        self.record(obj([
            ("type", "title".into()),
            ("text", title.into()),
            ("titled", by.name().into()),
        ]));
        self.write_meta();
    }

    /// The first message and answer, for the model to name the session: once,
    /// and only while it is named by its first message
    pub fn wants_title(&mut self) -> Option<(String, String)> {
        let m = self.meta.as_ref()?;
        if self.named || m.titled != Titled::First {
            return None;
        }
        let first = self.first_message.clone()?;
        let answer = self.first_answer.clone()?;
        self.named = true;
        Some((first, answer))
    }

    /// A fork left without a message of its own deleted: as a session that
    /// never had one, nothing of it is kept
    fn drop_if_empty(&mut self) {
        let Some(m) = &self.meta else {
            return;
        };
        if m.parent.is_none()
            || m.dir.as_os_str().is_empty()
            || has_user(
                self.lines
                    .iter()
                    .skip(1 + self.inherited)
                    .map(String::as_str),
            )
        {
            return;
        }
        let m = m.clone();
        self.file = None;
        self.lock = None;
        let _ = self.store.remove(&m);
    }

    /// A new session, the one going on closed: nothing until its first
    /// message
    pub fn restart(&mut self) {
        self.drop_if_empty();
        self.file = None;
        self.lock = None;
        self.meta = None;
        self.lines.clear();
        self.inherited = 0;
        self.pending.clear();
        self.seq = 0;
        self.first_message = None;
        self.first_answer = None;
        self.named = false;
        self.failed = false;
    }

    /// Go on with `saved`, recording after its events: the session going on
    /// closed, unless `saved`'s can't be taken (another vcode has it)
    pub fn attach(&mut self, saved: &Saved) -> Result<(), String> {
        let lock = lock(&saved.meta.dir)?;
        let file = OpenOptions::new()
            .append(true)
            .open(saved.meta.dir.join("events.jsonl"))
            .map_err(|e| format!("session {}: {e}", saved.meta.id))?;
        self.restart();
        self.lock = Some(lock);
        self.file = Some(file);
        self.level = saved.meta.level;
        self.lines = saved.events.iter().map(Value::line).collect();
        self.inherited = saved.inherited;
        self.seq = saved
            .events
            .iter()
            .filter_map(|e| e.int("seq"))
            .max()
            .map_or(0, |s| s + 1);
        self.first_message = saved
            .events
            .iter()
            .find(|e| e.str("type") == Some("user"))
            .and_then(|e| e.str("shown").or(e.str("text")))
            .map(str::to_string);
        self.first_answer = saved
            .events
            .iter()
            .filter(|e| e.str("type") == Some("answer"))
            .find_map(|e| e.str("text").filter(|t| !t.trim().is_empty()))
            .map(str::to_string);
        self.named = saved.meta.titled != Titled::First;
        self.meta = Some(saved.meta.clone());
        Ok(())
    }

    /// What `/session` says
    pub fn describe(&self) -> String {
        let Some(m) = &self.meta else {
            return match self.level {
                Level::None => "this session isn't saved (/session record tokens saves it)".into(),
                l => format!(
                    "a new session, saved once you send a message (level {})",
                    l.name()
                ),
            };
        };
        let mut s = format!("session {} · {}\n", m.id, m.title);
        if let Some(p) = &m.parent {
            s.push_str(&format!("a fork of session {}\n", p.id));
        }
        s.push_str(&format!(
            "{} message{} · {} tokens · started {}\n",
            m.turns,
            if m.turns == 1 { "" } else { "s" },
            m.tokens,
            ago(m.created, now_ms())
        ));
        match self.level {
            Level::None => s.push_str("level none: not saved (/session record tokens saves it)"),
            level => {
                s.push_str(&format!(
                    "level {}: {} in {}",
                    level.name(),
                    bytes(dir_bytes(&m.dir)),
                    m.dir.display()
                ));
                if level == Level::Full {
                    let state = dir_bytes(&m.dir.join("state"));
                    s.push_str(&if crate::state::has_state(&m.dir) {
                        format!(
                            "\nthe model's state: {}, read back when it is resumed",
                            bytes(state)
                        )
                    } else {
                        "\nthe model's state: not saved (yet): a resume processes the tokens again"
                            .into()
                    });
                }
            }
        }
        s
    }
}

/// `v` with `fields` first
fn prepend<const N: usize>(v: Value, fields: [(&str, Value); N]) -> Value {
    let Value::Obj(rest) = v else {
        return v;
    };
    let mut all: Vec<(String, Value)> = fields
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    let rest: Vec<(String, Value)> = rest
        .into_iter()
        .filter(|(k, _)| all.iter().all(|(a, _)| a != k))
        .collect();
    all.extend(rest);
    Value::Obj(all)
}

/// A diff, as the events keep it: `[["s", n, text], ["r", n, text], ["a",
/// n, text], ["g"]]`
pub fn diff_json(d: &[DiffLine]) -> Value {
    Value::Arr(
        d.iter()
            .map(|l| {
                let (k, n, t) = match l {
                    DiffLine::Same(n, t) => ("s", *n, t.as_str()),
                    DiffLine::Removed(n, t) => ("r", *n, t.as_str()),
                    DiffLine::Added(n, t) => ("a", *n, t.as_str()),
                    DiffLine::Gap => return Value::Arr(vec!["g".into()]),
                };
                Value::Arr(vec![k.into(), n.into(), t.into()])
            })
            .collect(),
    )
}

fn diff_from(v: &Value) -> Option<Vec<DiffLine>> {
    let Value::Arr(lines) = v else {
        return None;
    };
    lines
        .iter()
        .map(|l| {
            let a = l.as_arr();
            let n = || a.get(1)?.as_int().map(|n| n.max(0) as usize);
            let t = || a.get(2)?.as_str().map(str::to_string);
            Some(match a.first()?.as_str()? {
                "s" => DiffLine::Same(n()?, t()?),
                "r" => DiffLine::Removed(n()?, t()?),
                "a" => DiffLine::Added(n()?, t()?),
                _ => DiffLine::Gap,
            })
        })
        .collect()
}

/// The messages the interface showed for `events`, to show them again
pub fn replay(events: &[Value]) -> Vec<Msg> {
    let mut msgs = Vec::new();
    for ev in events {
        replay_one(ev, None, &mut msgs);
    }
    msgs
}

fn replay_one(ev: &Value, task: Option<usize>, out: &mut Vec<Msg>) {
    let mut send = |m: Msg| {
        out.push(match task {
            Some(task) => Msg::Sub {
                task,
                msg: Box::new(m),
            },
            None => m,
        })
    };
    let s = |k: &str| ev.str(k).unwrap_or("").to_string();
    match ev.str("type").unwrap_or("") {
        "user" => send(Msg::User(
            ev.str("shown").map_or_else(|| s("text"), str::to_string),
        )),
        "carry" => {
            if let Some(sh) = ev.get("shell") {
                send(Msg::ShellRan {
                    cmd: sh.str("cmd").unwrap_or("").into(),
                    ok: sh.bool("ok").unwrap_or(false),
                    output: sh.str("output").unwrap_or("").into(),
                });
            }
        }
        "answer" => {
            let thinking = s("thinking");
            if !thinking.trim().is_empty() {
                send(Msg::Thought {
                    text: thinking,
                    secs: ev.int("thought_ms").unwrap_or(0) as f64 / 1000.0,
                });
            }
            let text = s("text");
            if !text.trim().is_empty() {
                send(Msg::Answer(text));
            }
            send(Msg::TurnDone {
                stats: s("stats"),
                interrupted: ev.bool("interrupted").unwrap_or(false),
            });
        }
        "call" => {
            if let Some(id) = ev.usize("id") {
                send(Msg::ToolStart {
                    id,
                    tool: ev.str("tool").and_then(Tool::from_name),
                    title: s("title"),
                    diff: ev.get("diff").and_then(diff_from),
                });
            }
        }
        "done" => {
            if let Some(id) = ev.usize("id") {
                if let Some(o) = ev.str("output").filter(|o| !o.is_empty()) {
                    send(Msg::ToolOutput {
                        id,
                        text: o.to_string(),
                    });
                }
                send(Msg::ToolDone {
                    id,
                    ok: ev.bool("ok").unwrap_or(false),
                    summary: s("summary"),
                });
            }
        }
        "task" => {
            if let (Some(call), Some(inner)) = (ev.usize("call"), ev.get("event")) {
                replay_one(inner, Some(call), out);
            }
        }
        "plan" => send(Msg::Plan {
            overview: s("overview"),
            tasks: s("tasks"),
        }),
        "info" => send(Msg::Info(s("text"))),
        "error" => send(Msg::Error(s("text"))),
        "compact" if !s("summary").is_empty() => send(Msg::Answer(s("summary"))),
        _ => {}
    }
}

/// The model of the conversation at the end of `events`, its spec and
/// vocabulary: the last rebuild's (a `model` event), else the header's.
/// No vocabulary when it ran on a vcode server.
pub fn model_of(events: &[Value]) -> (Option<&str>, Option<&str>) {
    let m = events
        .iter()
        .rev()
        .find(|e| e.str("type") == Some("model"))
        .or_else(|| events.first().and_then(|h| h.get("model")));
    (
        m.and_then(|m| m.str("spec")),
        m.and_then(|m| m.str("vocab")),
    )
}

/// The hash of the system prompt of the conversation at the end of
/// `events`: the last rebuild's, else the header's
pub fn system_of(events: &[Value]) -> Option<&str> {
    events
        .iter()
        .rev()
        .find(|e| e.str("type") == Some("model"))
        .or_else(|| events.first())
        .and_then(|e| e.str("system"))
}

/// The conversation of `events` as messages, to write it again for another
/// model: from the last compaction on, the user's messages with the texts
/// that went with them, the results of the calls, the answers. A message
/// without its answer (it failed, or vcode ended before the answer was
/// recorded) is left out, as the model never had it but for its prompt.
pub fn messages(events: &[Value]) -> Vec<Message> {
    let mut out = Vec::new();
    // the texts to go with the next message, as the agent keeps them
    let mut carry: Vec<String> = Vec::new();
    let mut asked = None;
    for e in events {
        match e.str("type") {
            Some("compact") => {
                out.clear();
                asked = None;
            }
            Some("carry") => {
                let t = e.str("text").unwrap_or("").to_string();
                if e.bool("first") == Some(true) {
                    carry.insert(0, t);
                } else {
                    carry.push(t);
                }
            }
            Some("user") => {
                let text = e.str("text").unwrap_or("");
                let text = if carry.is_empty() {
                    text.to_string()
                } else {
                    format!("{}\n\n{text}", carry.join("\n\n"))
                };
                carry.clear();
                asked = Some(Message::User(text));
            }
            Some("results") => {
                let texts = e.get("texts").map_or(&[][..], Value::as_arr);
                let texts = texts
                    .iter()
                    .map(|t| t.as_str().unwrap_or("").to_string())
                    .collect();
                asked = Some(Message::Results(texts));
            }
            Some("answer") => {
                let Some(m) = asked.take() else {
                    continue;
                };
                let s = |k| e.str(k).unwrap_or("").to_string();
                let calls = e.get("calls").map_or(&[][..], Value::as_arr);
                let calls = calls
                    .iter()
                    .map(|c| ToolCall {
                        name: c.str("name").unwrap_or("").to_string(),
                        arguments: match c.get("args") {
                            Some(Value::Obj(args)) => args
                                .iter()
                                .map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string()))
                                .collect(),
                            _ => Vec::new(),
                        },
                    })
                    .collect();
                out.push(m);
                out.push(Message::Answer(Answer {
                    reasoning: s("thinking"),
                    text: s("text"),
                    calls,
                }));
            }
            _ => {}
        }
    }
    out
}

/// The texts of `messages`, to count their tokens
pub fn message_texts(messages: &[Message]) -> Vec<&str> {
    let mut texts = Vec::new();
    for m in messages {
        match m {
            Message::User(t) => texts.push(t.as_str()),
            Message::Results(r) => texts.extend(r.iter().map(String::as_str)),
            Message::Answer(a) => {
                texts.extend([a.reasoning.as_str(), a.text.as_str()]);
                for c in &a.calls {
                    texts.push(&c.name);
                    texts.extend(
                        c.arguments
                            .iter()
                            .flat_map(|(k, v)| [k.as_str(), v.as_str()]),
                    );
                }
            }
        }
    }
    texts
}

/// The carry of a conversation resumed: the texts recorded to go with its
/// next message, those of a compaction first
pub fn pending_carry(events: &[Value]) -> Vec<String> {
    let since = events
        .iter()
        .rposition(|e| e.str("type") == Some("user"))
        .map_or(0, |i| i + 1);
    let mut first = Vec::new();
    let mut rest = Vec::new();
    for e in &events[since..] {
        if e.str("type") == Some("carry")
            && let Some(t) = e.str("text")
        {
            if e.bool("first") == Some(true) {
                first.push(t.to_string());
            } else {
                rest.push(t.to_string());
            }
        }
    }
    first.extend(rest);
    first
}

/// The settings of a session at its end: its header's, as changed since
pub fn last_settings(events: &[Value]) -> Value {
    let mut s = events.first().cloned().unwrap_or_else(|| obj([]));
    for e in events.iter().filter(|e| e.str("type") == Some("settings")) {
        if let Value::Obj(fields) = e {
            for (k, v) in fields {
                if k != "seq" && k != "t" && k != "type" {
                    s.set(k, v.clone());
                }
            }
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_from_events() {
        let ev = |j: &str| json::parse(j).unwrap();
        let events: Vec<Value> = [
            r#"{"type":"session","model":{"spec":"a","vocab":"v1"},"system":"s1"}"#,
            r#"{"type":"user","text":"gone"}"#,
            r#"{"type":"answer","text":"gone too"}"#,
            r#"{"type":"carry","text":"pending"}"#,
            r#"{"type":"compact","summary":"S"}"#,
            r#"{"type":"carry","text":"summary","first":true}"#,
            r#"{"type":"user","text":"one"}"#,
            r#"{"type":"answer","thinking":"hm","calls":[{"name":"read","args":{"path":"a.rs"}}]}"#,
            r#"{"type":"results","texts":["full"]}"#,
            r#"{"type":"results","texts":["no room"]}"#,
            r#"{"type":"answer","text":"done","interrupted":true}"#,
            r#"{"type":"task","event":{"type":"answer","text":"sub"}}"#,
            r#"{"type":"user","text":"failed"}"#,
            r#"{"type":"model","spec":"b","vocab":"v2","system":"s2"}"#,
            r#"{"type":"user","text":"two"}"#,
            r#"{"type":"answer","text":"2"}"#,
            r#"{"type":"user","text":"cut"}"#,
        ]
        .into_iter()
        .map(ev)
        .collect();
        let text = |t: &str| {
            Message::Answer(Answer {
                text: t.into(),
                ..Default::default()
            })
        };
        assert_eq!(
            messages(&events),
            [
                Message::User("summary\n\npending\n\none".into()),
                Message::Answer(Answer {
                    reasoning: "hm".into(),
                    text: String::new(),
                    calls: vec![ToolCall {
                        name: "read".into(),
                        arguments: vec![("path".into(), "a.rs".into())],
                    }],
                }),
                Message::Results(vec!["no room".into()]),
                text("done"),
                Message::User("two".into()),
                text("2"),
            ]
        );
        assert_eq!(model_of(&events), (Some("b"), Some("v2")));
        assert_eq!(model_of(&events[..13]), (Some("a"), Some("v1")));
        assert_eq!(system_of(&events), Some("s2"));
        assert_eq!(system_of(&events[..13]), Some("s1"));
    }

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("vcode-session-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    fn header() -> Value {
        obj([("type", "session".into()), ("v", VERSION.into())])
    }

    fn user(text: &str) -> Value {
        obj([("type", "user".into()), ("text", text.into())])
    }

    #[test]
    fn ids_sort_by_time() {
        let a = new_id(1_765_000_000_000);
        let b = new_id(1_765_000_001_000);
        assert!(a < b, "{a} {b}");
        assert_eq!(a.len(), "20251206-054640-abcd".len(), "{a}");
        assert!(a.starts_with("20251206-"), "{a}");
    }

    #[test]
    fn dates() {
        assert_eq!(date(0), "1970-01-01 00:00");
        assert_eq!(ago(0, 30_000), "just now");
        assert_eq!(ago(0, 7_200_000), "2h ago");
        assert_eq!(ago(0, 3 * 86_400_000), "3d ago");
        assert_eq!(ago(0, 90 * 86_400_000), "1970-01-01");
        assert_eq!(
            one_line("\n  fix the\ttests \nplease", 100),
            "fix the\ttests"
        );
        assert_eq!(one_line("abcdef", 3), "abc…");
    }

    #[test]
    fn nothing_before_a_message() {
        let root = tmp("lazy");
        let cwd = PathBuf::from("/work/proj");
        let log = Log::new(
            Store::at(root.clone()),
            cwd.clone(),
            Source::Interactive,
            Level::Tokens,
        );
        log.record(obj([("type", "info".into()), ("text", "hello".into())]));
        assert!(!root.exists());
        log.lock().restart();
        assert!(Store::at(root.clone()).list(&cwd, true).is_empty());
    }

    #[test]
    fn recorded_and_read_back() {
        let root = tmp("rw");
        let store = Store::at(root.clone());
        let cwd = PathBuf::from("/work/proj");
        let log = Log::new(
            store.clone(),
            cwd.clone(),
            Source::Interactive,
            Level::Tokens,
        );
        // before the first message: kept for after the header
        log.record(obj([
            ("type", "carry".into()),
            ("text", "(I ran ls)".into()),
        ]));
        {
            let mut r = log.lock();
            r.begin(header(), "fix the tests\nplease", "hf.co/m:Q8_0");
            r.record(user("fix the tests"));
            r.record(obj([("type", "answer".into()), ("text", "Done.".into())]));
            let t = Transcript {
                tokens: vec![1, 2, 3, 70000],
                pending: 1,
                generated: vec![3, 70000],
            };
            r.turn(Some(&t), 4);
        }
        let id = log.lock().id().unwrap().to_string();
        let list = store.list(&cwd, false);
        assert_eq!(list.len(), 1);
        let m = &list[0];
        assert_eq!(
            (m.id.as_str(), m.title.as_str()),
            (id.as_str(), "fix the tests")
        );
        assert_eq!((m.turns, m.tokens, m.level), (1, 4, Level::Tokens));
        // open here: another can't take it, nor delete it
        assert!(
            store
                .delete(&cwd, &id)
                .unwrap_err()
                .contains("another vcode")
        );
        let saved = store.load(&cwd, &id[..10]).unwrap();
        let types: Vec<&str> = saved.events.iter().filter_map(|e| e.str("type")).collect();
        assert_eq!(types, ["session", "carry", "user", "answer", "turn"]);
        let seqs: Vec<i64> = saved.events.iter().filter_map(|e| e.int("seq")).collect();
        assert_eq!(seqs, [0, 1, 2, 3, 4]);
        assert_eq!(saved.header().and_then(|h| h.str("id")), Some(id.as_str()));
        assert_eq!(saved.tokens.as_ref().map(|t| t.tokens.len()), Some(4));
        assert_eq!(saved.tokens.as_ref().map(|t| t.pending), Some(1));

        // closed: another vcode goes on with it, after its events
        log.lock().restart();
        let other = Log::new(store.clone(), cwd.clone(), Source::Interactive, Level::Full);
        other.lock().attach(&saved).unwrap();
        assert!(other.lock().wants_title().is_some());
        other
            .lock()
            .set_title("Fix the failing tests", Titled::Model);
        other.record(user("and the docs"));
        other.lock().turn(None, 9);
        assert!(log.lock().attach(&saved).is_err());
        drop(other);
        let saved = store.load(&cwd, "Fix the failing tests").unwrap();
        assert_eq!(saved.events.len(), 8);
        assert_eq!(saved.events[7].int("seq"), Some(7));
        assert_eq!((saved.meta.turns, saved.meta.tokens), (2, 9));
        // its tokens: those of the last turn that had them
        assert_eq!(saved.tokens.as_ref().map(|t| t.tokens.len()), Some(4));
        // a rename wins over the model's
        let m = store.rename(&cwd, &id, "tests").unwrap();
        assert_eq!((m.title.as_str(), m.titled), ("tests", Titled::User));
        let saved = store.load(&cwd, "tests").unwrap();
        let log = Log::new(
            store.clone(),
            cwd.clone(),
            Source::Interactive,
            Level::Tokens,
        );
        log.lock().attach(&saved).unwrap();
        assert!(log.lock().wants_title().is_none());
        log.lock().set_title("something else", Titled::Model);
        assert_eq!(log.lock().meta().unwrap().title, "tests");
        drop(log);

        let (_, out) = store.export(&cwd, &id).unwrap();
        assert_eq!(out.lines().count(), 9);
        assert!(store.delete(&cwd, &id).is_ok());
        assert!(store.list(&cwd, true).is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn forks() {
        let root = tmp("forks");
        let store = Store::at(root.clone());
        let cwd = PathBuf::from("/work/proj");
        let log = Log::new(
            store.clone(),
            cwd.clone(),
            Source::Interactive,
            Level::Tokens,
        );
        let t = |n: usize| Transcript {
            tokens: (0..n as u32).collect(),
            pending: 0,
            generated: Vec::new(),
        };
        let parent = {
            let mut r = log.lock();
            r.begin(header(), "one", "m");
            r.record(user("one"));
            r.record(obj([("type", "answer".into()), ("text", "1".into())]));
            r.turn(Some(&t(10)), 10);
            r.keep_tokens(0, Some(&t(10)));
            r.record(user("two"));
            r.record(obj([("type", "answer".into()), ("text", "2".into())]));
            r.turn(Some(&t(20)), 20);
            r.meta().unwrap().clone()
        };
        // a rewind to "two" (seq 4): the events before it
        let events = log.lock().events();
        assert_eq!(events[4].str("text"), Some("two"));
        let at = Parent {
            id: parent.id.clone(),
            seq: 4,
            pos: 10,
        };
        let f = store
            .fork(
                &parent,
                events[0].clone(),
                at,
                &parent.title,
                parent.titled,
                1,
                Source::Interactive,
                Some(&t(10)),
                1,
            )
            .unwrap();
        assert!(
            f.dir.join("tokens.0.bivt").exists(),
            "the segments before, copied"
        );
        let saved = store.load(&cwd, &f.id).unwrap();
        let types: Vec<&str> = saved.events.iter().filter_map(|e| e.str("type")).collect();
        assert_eq!(types, ["session", "user", "answer", "turn"]);
        assert_eq!(saved.inherited, 3);
        assert_eq!(
            saved.header().and_then(|h| h.str("id")),
            Some(f.id.as_str())
        );
        assert_eq!(saved.tokens.as_ref().map(Transcript::len), Some(10));
        // going on in it: only its own events are written there
        log.lock().restart();
        let other = Log::new(
            store.clone(),
            cwd.clone(),
            Source::Interactive,
            Level::Tokens,
        );
        other.lock().attach(&saved).unwrap();
        assert_eq!(other.lock().seq(), 4);
        other.record(user("two, again"));
        other.lock().turn(Some(&t(15)), 15);
        let own = fs::read_to_string(f.dir.join("events.jsonl")).unwrap();
        assert_eq!(own.lines().count(), 3, "{own}");
        let saved = store.load(&cwd, &f.id).unwrap();
        let seqs: Vec<i64> = saved.events.iter().filter_map(|e| e.int("seq")).collect();
        assert_eq!(seqs, [0, 1, 2, 3, 4, 5]);
        assert_eq!(saved.events[4].str("text"), Some("two, again"));
        // /fork: a fork of the fork where it is, gone on with at once
        let (fm, seq) = {
            let r = other.lock();
            (r.meta().unwrap().clone(), r.seq())
        };
        let h = other.lock().events()[0].clone();
        let g = store
            .fork(
                &fm,
                h,
                Parent {
                    id: fm.id.clone(),
                    seq,
                    pos: 15,
                },
                "g",
                Titled::User,
                2,
                Source::Interactive,
                Some(&t(15)),
                1,
            )
            .unwrap();
        other.lock().go_on_in(g.clone()).unwrap();
        other.record(user("three"));
        drop(other);
        let saved = store.load(&cwd, &g.id).unwrap();
        let texts: Vec<&str> = saved
            .events
            .iter()
            .filter(|e| e.str("type") == Some("user"))
            .filter_map(|e| e.str("text"))
            .collect();
        assert_eq!(texts, ["one", "two, again", "three"]);
        assert_eq!(saved.inherited, 5);
        let (_, out) = store.export(&cwd, &g.id).unwrap();
        assert_eq!(out.lines().count(), 7, "an export stands alone");

        // deleted with forks: hidden, kept for them
        store.delete(&cwd, &parent.id).unwrap();
        store.delete(&cwd, &f.id).unwrap();
        let ids: Vec<String> = store.list(&cwd, true).into_iter().map(|m| m.id).collect();
        assert_eq!(ids, [g.id.as_str()]);
        assert!(parent.dir.exists() && f.dir.exists());
        assert!(store.load(&cwd, &g.id).is_ok());
        // the last fork gone, they go too
        store.delete(&cwd, &g.id).unwrap();
        assert!(!parent.dir.exists() && !f.dir.exists() && !g.dir.exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn levels() {
        let root = tmp("levels");
        let store = Store::at(root.clone());
        let cwd = PathBuf::from("/work/levels");
        let log = Log::new(store.clone(), cwd.clone(), Source::Headless, Level::None);
        {
            let mut r = log.lock();
            r.begin(header(), "hello", "m");
            r.record(user("hello"));
            r.turn(None, 10);
        }
        // headless, and not saved
        assert!(store.list(&cwd, true).is_empty());
        let t = Transcript {
            tokens: vec![1, 2],
            pending: 0,
            generated: vec![],
        };
        log.lock().set_level(Level::Tokens, Some(&t));
        assert!(store.list(&cwd, false).is_empty());
        let all = store.list(&cwd, true);
        assert_eq!(all.len(), 1);
        let saved = store.load(&cwd, &all[0].id).unwrap();
        // everything recorded before, written
        let types: Vec<&str> = saved.events.iter().filter_map(|e| e.str("type")).collect();
        assert_eq!(types, ["session", "user", "turn", "settings"]);
        assert!(saved.tokens.is_some());
        log.lock().set_level(Level::None, None);
        assert!(store.list(&cwd, true).is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_cut_line() {
        let events = read_events("{\"seq\":0}\n{\"seq\":1}\n{\"seq\":2,\"text\":\"ha").unwrap();
        assert_eq!(events.len(), 2);
        assert!(read_events("{\"seq\":0}\n{bad\n{\"seq\":2}\n").is_err());
    }

    #[test]
    fn pruned() {
        let root = tmp("prune");
        let store = Store::at(root.clone());
        let cwd = PathBuf::from("/work/prune");
        for _ in 0..2 {
            let log = Log::new(
                store.clone(),
                cwd.clone(),
                Source::Interactive,
                Level::Tokens,
            );
            log.lock().begin(header(), "hi", "m");
        }
        assert_eq!(store.list(&cwd, false).len(), 2);
        // both still open (their logs dropped: closed)
        assert_eq!(store.prune(Some(&cwd), now_ms() + 1000).len(), 2);
        assert!(store.list(&cwd, false).is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn replayed() {
        let diff = crate::tools::diff("a\nb\n", "a\nc\n");
        let events = vec![
            header(),
            user("fix it"),
            obj([
                ("type", "answer".into()),
                ("thinking", "hmm".into()),
                ("thought_ms", 1500usize.into()),
                ("text", "Let me look.".into()),
                ("stats", "prompt 3 tok".into()),
                ("interrupted", false.into()),
            ]),
            obj([
                ("type", "call".into()),
                ("id", 4usize.into()),
                ("tool", "edit_file".into()),
                ("title", "Edit a".into()),
                ("diff", diff_json(&diff)),
            ]),
            obj([
                ("type", "done".into()),
                ("id", 4usize.into()),
                ("ok", true.into()),
                ("summary", "+1 -1".into()),
            ]),
            obj([
                ("type", "task".into()),
                ("call", 5usize.into()),
                (
                    "event",
                    obj([
                        ("type", "call".into()),
                        ("id", 6usize.into()),
                        ("tool", "grep".into()),
                        ("title", "Grep x".into()),
                    ]),
                ),
            ]),
            obj([
                ("type", "carry".into()),
                ("text", "(ran)".into()),
                (
                    "shell",
                    obj([
                        ("cmd", "ls".into()),
                        ("ok", true.into()),
                        ("output", "a b".into()),
                    ]),
                ),
            ]),
        ];
        let msgs = replay(&events);
        let names: Vec<String> = msgs
            .iter()
            .map(|m| match m {
                Msg::User(t) => format!("user {t}"),
                Msg::Thought { secs, .. } => format!("thought {secs}"),
                Msg::Answer(t) => format!("answer {t}"),
                Msg::TurnDone { stats, .. } => format!("turn {stats}"),
                Msg::ToolStart { id, diff, .. } => {
                    format!("start {id} {}", diff.as_ref().map_or(0, Vec::len))
                }
                Msg::ToolDone { id, .. } => format!("done {id}"),
                Msg::Sub { task, msg } => match &**msg {
                    Msg::ToolStart { id, .. } => format!("sub {task} start {id}"),
                    _ => "sub".into(),
                },
                Msg::ShellRan { cmd, .. } => format!("shell {cmd}"),
                _ => "other".into(),
            })
            .collect();
        assert_eq!(
            names,
            [
                "user fix it",
                "thought 1.5",
                "answer Let me look.",
                "turn prompt 3 tok",
                &format!("start 4 {}", diff.len()),
                "done 4",
                "sub 5 start 6",
                "shell ls",
            ]
        );
    }

    #[test]
    fn carry_and_settings() {
        let events = vec![
            obj([
                ("type", "session".into()),
                ("pilot", false.into()),
                ("context", 1000usize.into()),
            ]),
            obj([("type", "carry".into()), ("text", "old".into())]),
            user("hi"),
            obj([("type", "carry".into()), ("text", "b".into())]),
            obj([
                ("type", "carry".into()),
                ("text", "a".into()),
                ("first", true.into()),
            ]),
            obj([("type", "settings".into()), ("context", 2000usize.into())]),
        ];
        assert_eq!(pending_carry(&events), ["a", "b"]);
        let s = last_settings(&events);
        assert_eq!(s.usize("context"), Some(2000));
        assert_eq!(s.bool("pilot"), Some(false));
    }
}
