//! The model's state of the sessions on disk, for the level `full` (see
//! docs/sessions.md): what makes going on with a session take a second
//! rather than minutes.
//!
//! biv copies a conversation's state out in parts ([`biv::state`]): the rows
//! of its caches that only grow, and checkpoints of the rest. A session's
//! `state/` holds them by segment (a compaction starts the next):
//!
//! - `<segment>.kv`: rows records, appended at the end of each turn, from
//!   the segment's first token (the end of the system prompt) on;
//! - `<segment>.<tokens>.ckpt`: a checkpoint after that many tokens, one at
//!   the end of each turn.
//!
//! The rows of the tokens a segment starts after are in `prefixes/`, shared:
//! a file per state id and tokens (a system prompt), its rows and, when it
//! was written as a conversation started, a checkpoint, which starts the
//! next conversations with the same system prompt without processing it.
//!
//! All of it is a cache: missing or refused, the tokens are processed
//! instead. It is kept under a budget, the least recently used going first
//! ([`trim`]).

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use biv::state::{self as bs, Checkpoint, PREFIX, Peek, Rows, StateRecord};
use biv::tokenizer::TokenId;
use biv::transcript::Transcript;

use crate::conv::Conversation;
use crate::sandbox::fnv;

/// Tokens of a rows record, at most: what is copied out of the model's
/// memory at once (~90 MB on the 35B-A3B)
const CHUNK: usize = 4096;

/// The state budget when the configuration doesn't say: 32 GB
pub const DEFAULT_BUDGET: u64 = 32_000_000_000;

/// Where the system prompts' state is kept
pub fn prefixes_dir() -> PathBuf {
    crate::sandbox::data_dir().join("prefixes")
}

/// The state of the conversation going on, as written to its session
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Written {
    /// the session's `state/`
    dir: PathBuf,
    segment: u32,
    /// the segment's first token
    start: usize,
    /// the tokens whose rows are written
    end: usize,
}

impl Written {
    /// The segment's files
    fn kv(&self) -> PathBuf {
        self.dir.join(format!("{}.kv", self.segment))
    }

    fn checkpoint(&self, n: usize) -> PathBuf {
        self.dir.join(format!("{}.{n}.ckpt", self.segment))
    }

    /// The next segment, from the conversation's first `start` tokens (a
    /// compaction): the one before deleted
    pub fn next_segment(&mut self, start: usize) {
        remove_segment(&self.dir, self.segment);
        self.segment += 1;
        self.start = start;
        self.end = start;
    }
}

/// The name of the prefix file of `tokens` for state `id`
pub fn prefix_path(prefixes: &Path, id: &str, tokens: &[TokenId]) -> PathBuf {
    prefixes.join(format!("{:016x}{:016x}.state", fnv(id), bs::tokens_hash(tokens)))
}

/// `n` bytes in a size: `32g`, `500m`, `1t` (powers of 1000, as sizes are
/// shown), or bytes
pub fn parse_size(s: &str) -> Option<u64> {
    let s = s.trim().to_ascii_lowercase();
    let s = s.strip_suffix('b').unwrap_or(&s);
    let (n, unit) = match s.as_bytes().last()? {
        b'k' => (&s[..s.len() - 1], 1e3),
        b'm' => (&s[..s.len() - 1], 1e6),
        b'g' => (&s[..s.len() - 1], 1e9),
        b't' => (&s[..s.len() - 1], 1e12),
        _ => (s, 1.0),
    };
    let n: f64 = n.trim().parse().ok()?;
    (n >= 0.0).then_some((n * unit) as u64)
}

fn io_err(what: &Path, e: impl std::fmt::Display) -> String {
    format!("{}: {e}", what.display())
}

/// Append a record to `f`
fn write_record(f: &mut impl Write, header: &[u8], data: &[u8]) -> io::Result<()> {
    f.write_all(header)?;
    f.write_all(data)
}

/// Append the rows `from..to` of `chat` to `path`, in records of at most
/// [`CHUNK`] tokens: the bytes written
fn append_rows(chat: &dyn Conversation, path: &Path, from: usize, to: usize) -> Result<u64, String> {
    if from >= to {
        return Ok(0);
    }
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| io_err(path, e))?;
    let mut bytes = 0;
    for a in (from..to).step_by(CHUNK) {
        let rows = chat
            .state_rows(a, (a + CHUNK).min(to))
            .map_err(|e| e.to_string())?;
        let header = rows.header();
        write_record(&mut f, &header, rows.data()).map_err(|e| io_err(path, e))?;
        bytes += (header.len() + rows.bytes()) as u64;
    }
    Ok(bytes)
}

/// Write `records` to `path` whole: to a temporary file, renamed over it
fn write_whole(path: &Path, records: &[(Vec<u8>, &[u8])]) -> Result<u64, String> {
    let tmp = path.with_extension("tmp");
    let mut f = File::create(&tmp).map_err(|e| io_err(&tmp, e))?;
    let mut bytes = 0;
    for (h, d) in records {
        write_record(&mut f, h, d).map_err(|e| io_err(&tmp, e))?;
        bytes += (h.len() + d.len()) as u64;
    }
    drop(f);
    fs::rename(&tmp, path).map_err(|e| io_err(path, e))?;
    Ok(bytes)
}

/// The records of a file, read one by one: those whole, up to one cut
/// short (a write that didn't finish), which ends them
pub struct Records {
    r: BufReader<File>,
    /// the end of the last record read
    pub at: u64,
}

impl Records {
    pub fn open(path: &Path) -> io::Result<Records> {
        Ok(Records {
            r: BufReader::with_capacity(1 << 20, File::open(path)?),
            at: 0,
        })
    }

    /// The next record's header, and its data's bytes: None at the end, or
    /// at a record cut short
    fn header(&mut self) -> Option<Result<(Vec<u8>, usize), biv::Error>> {
        let mut prefix = [0u8; PREFIX];
        self.r.read_exact(&mut prefix).ok()?;
        let (h, d) = match bs::record_size(&prefix) {
            Ok(s) => s,
            Err(e) => return Some(Err(e)),
        };
        let mut header = prefix.to_vec();
        header.resize(h, 0);
        self.r.read_exact(&mut header[PREFIX..]).ok()?;
        Some(Ok((header, d)))
    }
}

impl Iterator for Records {
    type Item = Result<StateRecord, biv::Error>;

    fn next(&mut self) -> Option<Self::Item> {
        let (header, d) = match self.header()? {
            Ok(x) => x,
            Err(e) => return Some(Err(e)),
        };
        let mut data = Vec::new();
        if data.try_reserve_exact(d).is_err() {
            return Some(Err(biv::Error::OutOfMemory { bytes: d }));
        }
        let read = (&mut self.r).take(d as u64).read_to_end(&mut data).ok()?;
        if read != d {
            return None;
        }
        self.at += (header.len() + d) as u64;
        Some(StateRecord::from_parts(&header, data))
    }
}

/// What the records of a file are, and where each ends, without reading
/// their data: up to one cut short or unreadable
fn index(path: &Path) -> Vec<(Peek, u64)> {
    let Ok(mut recs) = Records::open(path) else {
        return Vec::new();
    };
    let len = recs.r.get_ref().metadata().map_or(0, |m| m.len());
    let mut out = Vec::new();
    while let Some(Ok((header, d))) = recs.header() {
        let end = recs.at + (header.len() + d) as u64;
        let Ok(peek) = bs::peek(&header) else { break };
        if end > len || recs.r.seek(SeekFrom::Start(end)).is_err() {
            break;
        }
        recs.at = end;
        out.push((peek, end));
    }
    out
}

/// A file's rows records, up to the first error
fn rows_of(path: &Path) -> impl Iterator<Item = Result<Rows, biv::Error>> + use<> {
    Records::open(path)
        .into_iter()
        .flatten()
        .filter_map(|r| match r {
            Ok(StateRecord::Rows(r)) => Some(Ok(r)),
            Ok(StateRecord::Checkpoint(_)) => None,
            Err(e) => Some(Err(e)),
        })
}

/// The last checkpoint of a file
fn checkpoint_of(path: &Path) -> Option<Checkpoint> {
    Records::open(path).ok()?.flatten().fold(None, |c, r| match r {
        StateRecord::Checkpoint(c) => Some(c),
        _ => c,
    })
}

/// Mark `path` used now, for the budget
fn touch(path: &Path) {
    if let Ok(f) = OpenOptions::new().append(true).open(path) {
        let _ = f.set_modified(SystemTime::now());
    }
}

/// Delete the files of a segment of a session's `state/`
fn remove_segment(dir: &Path, segment: u32) {
    let kv = format!("{segment}.kv");
    let ckpt = format!("{segment}.");
    for e in fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name == kv || (name.starts_with(&ckpt) && name.ends_with(".ckpt")) {
            let _ = fs::remove_file(e.path());
        }
    }
}

/// The segments of a session's `state/`, and of each its checkpoints'
/// token counts, in order
fn segments(dir: &Path) -> Vec<(u32, Vec<usize>)> {
    let mut segs: Vec<(u32, Vec<usize>)> = Vec::new();
    for e in fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let mut parts = name.split('.');
        let (Some(seg), Some(second)) = (parts.next(), parts.next()) else {
            continue;
        };
        let Ok(seg) = seg.parse::<u32>() else { continue };
        let i = match segs.iter().position(|(s, _)| *s == seg) {
            Some(i) => i,
            None => {
                segs.push((seg, Vec::new()));
                segs.len() - 1
            }
        };
        if parts.next() == Some("ckpt")
            && let Ok(n) = second.parse()
        {
            segs[i].1.push(n);
        }
    }
    segs.sort();
    for (_, c) in &mut segs {
        c.sort();
    }
    segs
}

/// The system prompt's state of a new conversation of `chat`, read back
/// from `prefixes`: whether it was
pub fn load_prefix(chat: &mut dyn Conversation, prefixes: &Path) -> bool {
    let Some(id) = chat.state_id() else {
        return false;
    };
    let Ok(tokens) = chat.opening_tokens() else {
        return false;
    };
    let path = prefix_path(prefixes, &id, &tokens);
    let Some(cp) = checkpoint_of(&path) else {
        return false;
    };
    let t = Transcript {
        tokens,
        pending: 0,
        generated: Vec::new(),
    };
    let ok = chat
        .restore_state(&t, &mut rows_of(&path), cp)
        .is_ok();
    if ok {
        touch(&path);
    }
    ok
}

/// The state of `chat`, a conversation's system prompt alone, written to
/// `prefixes` for the next ones
pub fn save_prefix(chat: &dyn Conversation, prefixes: &Path) -> Result<u64, String> {
    let Some(id) = chat.state_id() else {
        return Ok(0);
    };
    let t = chat.transcript().ok_or("no tokens")?;
    let n = chat.n_past();
    fs::create_dir_all(prefixes).map_err(|e| io_err(prefixes, e))?;
    let rows = chat.state_rows(0, n).map_err(|e| e.to_string())?;
    let cp = chat.checkpoint().map_err(|e| e.to_string())?;
    write_whole(
        &prefix_path(prefixes, &id, &t.tokens[..n]),
        &[(rows.header(), rows.data()), (cp.header(), cp.data())],
    )
}

/// Write what the conversation `chat` added to its session's state since
/// `w` (made if None, in `session`'s `state/`): the rows of the tokens
/// processed, and a checkpoint after them. The bytes written.
pub fn save(
    chat: &dyn Conversation,
    w: &mut Option<Written>,
    session: &Path,
    prefixes: &Path,
) -> Result<u64, String> {
    let Some(id) = chat.state_id() else {
        return Ok(0);
    };
    let n = chat.n_past();
    let t = chat.transcript().ok_or("no tokens")?;
    // a new segment, or one the conversation went back from: written again
    if w.as_ref().is_none_or(|w| w.end > n) {
        let dir = session.join("state");
        fs::create_dir_all(&dir).map_err(|e| io_err(&dir, e))?;
        let segment = w.as_ref().map_or(0, |w| w.segment);
        remove_segment(&dir, segment);
        let start = chat.n_system().min(n);
        *w = Some(Written {
            dir,
            segment,
            start,
            end: start,
        });
    }
    let w = w.as_mut().expect("made above");
    let mut bytes = 0;
    // the rows before the segment's, shared, if no conversation wrote them
    if w.start > 0 && w.end == w.start {
        let path = prefix_path(prefixes, &id, &t.tokens[..w.start]);
        if !path.exists() {
            fs::create_dir_all(prefixes).map_err(|e| io_err(prefixes, e))?;
            let rows = chat.state_rows(0, w.start).map_err(|e| e.to_string())?;
            bytes += write_whole(&path, &[(rows.header(), rows.data())])?;
        } else {
            touch(&path);
        }
    }
    bytes += append_rows(chat, &w.kv(), w.end, n)?;
    w.end = n;
    let cp = chat.checkpoint().map_err(|e| e.to_string())?;
    bytes += write_whole(&w.checkpoint(n), &[(cp.header(), cp.data())])?;
    Ok(bytes)
}

/// Put back in `chat` the conversation `transcript` of the session in
/// `session`, from its state: its last segment, up to its last checkpoint
/// within the tokens processed, after the rows of `prefixes` its segment
/// starts after (processed when they are gone). The state as written, then;
/// an error when there is none to use or it is refused, and the
/// conversation is then empty or as it was.
pub fn restore(
    chat: &mut dyn Conversation,
    session: &Path,
    prefixes: &Path,
    transcript: &Transcript,
) -> Result<Written, String> {
    let id = chat.state_id().ok_or("this model's state can't be read back here")?;
    let dir = session.join("state");
    let (segment, checkpoints) = segments(&dir)
        .pop()
        .ok_or("no saved state")?;
    let w = Written {
        dir: dir.clone(),
        segment,
        start: 0,
        end: 0,
    };
    let processed = transcript.split().0.len();
    let index = index(&w.kv());
    // the segment's rows, whole from its start
    let start = match index.first() {
        Some((Peek::Rows { from, .. }, _)) => *from,
        _ => checkpoints.first().copied().unwrap_or(0),
    };
    let mut reach = vec![(start, 0u64)];
    for (peek, end) in &index {
        match peek {
            Peek::Rows { from, to } if *from == reach.last().expect("start").0 => {
                reach.push((*to, *end))
            }
            _ => break,
        }
    }
    // the last checkpoint the rows reach, within the tokens processed
    let (n, cut) = checkpoints
        .iter()
        .rev()
        .filter(|&&c| c <= processed)
        .find_map(|&c| reach.iter().find(|(to, _)| *to == c).map(|&(_, at)| (c, at)))
        .ok_or("no checkpoint the saved rows reach")?;
    let cp = checkpoint_of(&w.checkpoint(n)).ok_or("its checkpoint can't be read")?;
    if start > 0 && start > transcript.tokens.len() {
        return Err("a segment past the conversation".into());
    }
    let prefix = prefix_path(prefixes, &id, &transcript.tokens[..start]);
    let mut rows = rows_of(&prefix)
        .take_while(move |r| r.as_ref().map_or(true, |r| r.to() <= start))
        .chain(rows_of(&w.kv()).take_while(move |r| {
            r.as_ref().map_or(true, |r| r.from() < n)
        }));
    chat.restore_state(transcript, &mut rows, cp)
        .map_err(|e| e.to_string())?;
    // what was written after the checkpoint goes: the next turn writes it again
    if let Ok(f) = OpenOptions::new().write(true).open(w.kv()) {
        let _ = f.set_len(cut);
        let _ = f.set_modified(SystemTime::now());
    }
    for c in checkpoints.into_iter().filter(|&c| c > n) {
        let _ = fs::remove_file(w.checkpoint(c));
    }
    touch(&w.checkpoint(n));
    if start > 0 {
        touch(&prefix);
    }
    Ok(Written {
        start,
        end: n,
        ..w
    })
}

/// Whether the session in `session` has state to go on from
pub fn has_state(session: &Path) -> bool {
    segments(&session.join("state"))
        .last()
        .is_some_and(|(_, c)| !c.is_empty())
}

/// What the budget weighs: a segment of a session, or a prefix
#[derive(Debug)]
struct Unit {
    files: Vec<PathBuf>,
    bytes: u64,
    used: SystemTime,
}

/// The units of state under `sessions` (every project's sessions) and
/// `prefixes`
fn units(sessions: &Path, prefixes: &Path) -> Vec<Unit> {
    let mut units = Vec::new();
    let mut add = |files: Vec<PathBuf>| {
        let metas: Vec<_> = files.iter().filter_map(|f| fs::metadata(f).ok()).collect();
        let bytes = metas.iter().map(|m| m.len()).sum();
        let used = metas
            .iter()
            .filter_map(|m| m.modified().ok())
            .max()
            .unwrap_or(SystemTime::UNIX_EPOCH);
        units.push(Unit { files, bytes, used });
    };
    let entries = |d: &Path| -> Vec<PathBuf> {
        fs::read_dir(d)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .collect()
    };
    for project in entries(sessions) {
        for session in entries(&project) {
            let dir = session.join("state");
            for (seg, _) in segments(&dir) {
                let mine = format!("{seg}.");
                let files = entries(&dir)
                    .into_iter()
                    .filter(|f| {
                        f.file_name()
                            .is_some_and(|n| n.to_string_lossy().starts_with(&mine))
                    })
                    .collect();
                add(files);
            }
        }
    }
    for f in entries(prefixes) {
        if f.extension().is_some_and(|e| e == "state") {
            add(vec![f]);
        }
    }
    units
}

/// The bytes of all the state
pub fn total(sessions: &Path, prefixes: &Path) -> u64 {
    units(sessions, prefixes).iter().map(|u| u.bytes).sum()
}

/// Keep the state under `budget` bytes: the least recently used units go
/// first, but not the segment of `keep` (the conversation going on). The
/// bytes deleted.
pub fn trim(sessions: &Path, prefixes: &Path, budget: u64, keep: Option<&Written>) -> u64 {
    let mut units = units(sessions, prefixes);
    let mut total: u64 = units.iter().map(|u| u.bytes).sum();
    if total <= budget {
        return 0;
    }
    let kept = keep.map(|w| w.kv());
    units.sort_by_key(|u| u.used);
    let mut freed = 0;
    for u in units {
        if total <= budget {
            break;
        }
        if kept.as_ref().is_some_and(|k| {
            u.files
                .iter()
                .any(|f| f.parent() == k.parent() && same_segment(f, k))
        }) {
            continue;
        }
        for f in &u.files {
            let _ = fs::remove_file(f);
        }
        total -= u.bytes;
        freed += u.bytes;
    }
    freed
}

/// Whether two files of a `state/` are of the same segment
fn same_segment(a: &Path, b: &Path) -> bool {
    let seg = |p: &Path| {
        p.file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.split('.').next())
            .map(str::to_string)
    };
    seg(a) == seg(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        assert_eq!(parse_size("32g"), Some(DEFAULT_BUDGET));
        assert_eq!(parse_size("500M"), Some(500_000_000));
        assert_eq!(parse_size("1.5g"), Some(1_500_000_000));
        assert_eq!(parse_size("2tb"), Some(2_000_000_000_000));
        assert_eq!(parse_size("4096"), Some(4096));
        assert_eq!(parse_size("lots"), None);
        assert_eq!(parse_size("-1g"), None);
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("vcode-state-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn segments_and_budget() {
        let root = scratch("budget");
        let sessions = root.join("sessions");
        let prefixes = root.join("prefixes");
        let a = sessions.join("p-1/20261210-000000-aaaa/state");
        let b = sessions.join("p-1/20261210-000001-bbbb/state");
        fs::create_dir_all(&a).unwrap();
        fs::create_dir_all(&b).unwrap();
        fs::create_dir_all(&prefixes).unwrap();
        let write = |p: PathBuf, n: usize| fs::write(p, vec![0u8; n]).unwrap();
        write(a.join("0.kv"), 100);
        write(a.join("0.40.ckpt"), 10);
        write(a.join("0.90.ckpt"), 10);
        write(a.join("1.kv"), 50);
        write(a.join("1.12.ckpt"), 10);
        write(prefixes.join("x.state"), 30);
        std::thread::sleep(std::time::Duration::from_millis(20));
        write(b.join("0.kv"), 200);
        write(b.join("0.7.ckpt"), 10);
        assert_eq!(
            segments(&a),
            vec![(0, vec![40, 90]), (1, vec![12])]
        );
        assert!(has_state(a.parent().unwrap()));
        assert_eq!(total(&sessions, &prefixes), 420);
        // under budget: nothing goes
        assert_eq!(trim(&sessions, &prefixes, 1000, None), 0);
        // the oldest go first, but not the one kept
        let keep = Written {
            dir: a.clone(),
            segment: 0,
            start: 0,
            end: 90,
        };
        let freed = trim(&sessions, &prefixes, 330, Some(&keep));
        assert!(a.join("0.kv").exists());
        assert!(!a.join("1.kv").exists() || !prefixes.join("x.state").exists());
        assert!(freed >= 30, "{freed}");
        assert!(total(&sessions, &prefixes) <= 330);
        // a segment's files go together
        let mut w = keep.clone();
        w.next_segment(5);
        assert!(!a.join("0.kv").exists() && !a.join("0.40.ckpt").exists());
        assert_eq!((w.segment, w.start, w.end), (1, 5, 5));
        let _ = fs::remove_dir_all(&root);
    }
}
