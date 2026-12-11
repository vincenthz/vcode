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
//!   the end of each turn;
//! - `<segment>.base`, in a fork: its segment starts where its parent's
//!   segment it names has a checkpoint, and the rows before are its
//!   parent's ([`Base`]). A segment a fork starts from is kept when its
//!   session would delete it (a compaction, the level changed, the session
//!   deleted), until no fork uses it.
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
    /// of a fork's first segment
    base: Option<Base>,
}

/// Where a fork's segment starts: the checkpoint after `pos` tokens of
/// the segment `segment` of the session `id`, whose rows before are the
/// fork's
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Base {
    pub id: String,
    pub segment: u32,
    pub pos: usize,
}

impl Base {
    fn read(dir: &Path, segment: u32) -> Option<Base> {
        let text = fs::read_to_string(dir.join(format!("{segment}.base"))).ok()?;
        let mut w = text.split_whitespace();
        Some(Base {
            id: w.next()?.to_string(),
            segment: w.next()?.parse().ok()?,
            pos: w.next()?.parse().ok()?,
        })
    }

    /// The `state/` of the session it names, a sibling of `dir`'s
    fn dir(&self, dir: &Path) -> Option<PathBuf> {
        Some(dir.parent()?.parent()?.join(&self.id).join("state"))
    }
}

impl Written {
    /// The segment's files
    fn kv(&self) -> PathBuf {
        self.dir.join(format!("{}.kv", self.segment))
    }

    fn checkpoint(&self, n: usize) -> PathBuf {
        self.dir.join(format!("{}.{n}.ckpt", self.segment))
    }

    /// The tokens whose state is written
    pub fn end(&self) -> usize {
        self.end
    }

    /// The next segment, from the conversation's first `start` tokens (a
    /// compaction): the one before deleted, unless a fork uses it
    pub fn next_segment(&mut self, start: usize) {
        if !referenced(&self.dir).contains(&self.segment) {
            remove_segment(&self.dir, self.segment);
        }
        self.segment = segments(&self.dir)
            .last()
            .map_or(self.segment + 1, |(s, _)| (s + 1).max(self.segment + 1));
        self.start = start;
        self.end = start;
        self.base = None;
    }

    /// Where a fork of this conversation after `n` tokens starts, if it
    /// has a checkpoint there: in this segment, or in one it starts from
    pub fn base_at(&self, n: usize) -> Option<Base> {
        let links = chain(&self.dir, self.segment).ok()?;
        links.iter().find_map(|l| {
            let id = l.dir.parent()?.file_name()?.to_string_lossy().into_owned();
            let own = l.start <= n
                && l.upto.is_none_or(|u| n <= u)
                && l.dir.join(format!("{}.{n}.ckpt", l.segment)).exists();
            match &l.base {
                _ if own => Some(Base {
                    id,
                    segment: l.segment,
                    pos: n,
                }),
                Some(b) if b.pos == n => Some(b.clone()),
                _ => None,
            }
        })
    }
}

/// The state of a fork of `base`, in the session `session`: from its
/// parent's, nothing of its own yet
pub fn start_fork(session: &Path, base: Base) -> Result<Written, String> {
    let dir = session.join("state");
    fs::create_dir_all(&dir).map_err(|e| io_err(&dir, e))?;
    let path = dir.join("0.base");
    fs::write(
        &path,
        format!("{} {} {}\n", base.id, base.segment, base.pos),
    )
    .map_err(|e| io_err(&path, e))?;
    Ok(Written {
        dir,
        segment: 0,
        start: base.pos,
        end: base.pos,
        base: Some(base),
    })
}

/// A segment's part of the state of a conversation: its rows and
/// checkpoints, up to where a fork of it starts
struct Link {
    /// `state/`
    dir: PathBuf,
    segment: u32,
    /// its first token: its rows' start, or its base's
    start: usize,
    /// a fork starts there: its rows used up to it
    upto: Option<usize>,
    base: Option<Base>,
}

impl Link {
    fn kv(&self) -> PathBuf {
        self.dir.join(format!("{}.kv", self.segment))
    }

    fn checkpoint(&self, n: usize) -> PathBuf {
        self.dir.join(format!("{}.{n}.ckpt", self.segment))
    }
}

/// The segment `segment` of `dir`, then those it starts from, up to the
/// first
fn chain(dir: &Path, segment: u32) -> Result<Vec<Link>, String> {
    let mut links: Vec<Link> = Vec::new();
    let (mut dir, mut segment, mut upto) = (dir.to_path_buf(), segment, None);
    loop {
        if links.len() > 100 {
            return Err("forks of forks, too deep".into());
        }
        let base = Base::read(&dir, segment);
        let start = match (&base, index(&dir.join(format!("{segment}.kv"))).first()) {
            (Some(b), _) => b.pos,
            (None, Some((Peek::Rows { from, .. }, _))) => *from,
            _ => segments(&dir)
                .into_iter()
                .find(|(s, _)| *s == segment)
                .and_then(|(_, c)| c.first().copied())
                .unwrap_or(0),
        };
        let next = base
            .as_ref()
            .map(|b| (b.dir(&dir).ok_or("a session without a directory"), b));
        links.push(Link {
            dir: dir.clone(),
            segment,
            start,
            upto,
            base: base.clone(),
        });
        let Some((d, b)) = next else {
            return Ok(links);
        };
        dir = d?;
        segment = b.segment;
        upto = Some(b.pos);
    }
}

/// The name of the prefix file of `tokens` for state `id`
pub fn prefix_path(prefixes: &Path, id: &str, tokens: &[TokenId]) -> PathBuf {
    prefixes.join(format!(
        "{:016x}{:016x}.state",
        fnv(id),
        bs::tokens_hash(tokens)
    ))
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
fn append_rows(
    chat: &dyn Conversation,
    path: &Path,
    from: usize,
    to: usize,
) -> Result<u64, String> {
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
    Records::open(path)
        .ok()?
        .flatten()
        .fold(None, |c, r| match r {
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
    let base = format!("{segment}.base");
    let ckpt = format!("{segment}.");
    for e in fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name == kv || name == base || (name.starts_with(&ckpt) && name.ends_with(".ckpt")) {
            let _ = fs::remove_file(e.path());
        }
    }
}

/// The segments of the session of `dir` (its `state/`) that forks start
/// from
fn referenced(dir: &Path) -> Vec<u32> {
    let (Some(session), Some(project)) = (dir.parent(), dir.parent().and_then(Path::parent)) else {
        return Vec::new();
    };
    let id = session.file_name().unwrap_or_default().to_string_lossy();
    let mut used = Vec::new();
    for e in fs::read_dir(project).into_iter().flatten().flatten() {
        let state = e.path().join("state");
        for (seg, _) in segments(&state) {
            if let Some(b) = Base::read(&state, seg)
                && b.id == id
            {
                used.push(b.segment);
            }
        }
    }
    used
}

/// Delete the model's state of the session in `session`, but the segments
/// forks start from
pub fn drop_state(session: &Path) {
    let dir = session.join("state");
    let used = referenced(&dir);
    for (seg, _) in segments(&dir) {
        if !used.contains(&seg) {
            remove_segment(&dir, seg);
        }
    }
    // gone if empty
    let _ = fs::remove_dir(&dir);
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
        let Ok(seg) = seg.parse::<u32>() else {
            continue;
        };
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
    let ok = chat.restore_state(&t, &mut rows_of(&path), cp).is_ok();
    if ok {
        touch(&path);
    }
    ok
}

/// Put back in `chat` the conversation `transcript` from the state of its
/// system prompt in `prefixes`, if it starts with this conversation's: the
/// rest is processed. Whether it could.
pub fn restore_from_prefix(
    chat: &mut dyn Conversation,
    prefixes: &Path,
    transcript: &Transcript,
) -> bool {
    let (Some(id), Ok(opening)) = (chat.state_id(), chat.opening_tokens()) else {
        return false;
    };
    if !transcript.split().0.starts_with(&opening) {
        return false;
    }
    let path = prefix_path(prefixes, &id, &opening);
    let Some(cp) = checkpoint_of(&path) else {
        return false;
    };
    let ok = chat
        .restore_state(transcript, &mut rows_of(&path), cp)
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
    // a new segment, or one the conversation went back from: written again,
    // what forks don't use deleted
    if w.as_ref().is_none_or(|w| w.end > n) {
        drop_state(session);
        let dir = session.join("state");
        fs::create_dir_all(&dir).map_err(|e| io_err(&dir, e))?;
        let segment = segments(&dir).last().map_or(0, |(s, _)| s + 1);
        let start = chat.n_system().min(n);
        *w = Some(Written {
            dir,
            segment,
            start,
            end: start,
            base: None,
        });
    }
    let w = w.as_mut().expect("made above");
    let mut bytes = 0;
    if w.base.is_some() {
        // its parent's rows are used: by recency, as its own
        if let Ok(links) = chain(&w.dir, w.segment) {
            for l in links.iter().skip(1) {
                touch(&l.kv());
            }
        }
    } else if w.start > 0 && w.end == w.start {
        // the rows before the segment's, shared, if no conversation wrote them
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
    // a fork's first checkpoint is its parent's
    let theirs = w.base.as_ref().is_some_and(|b| b.pos == n);
    if !theirs && !w.checkpoint(n).exists() {
        let cp = chat.checkpoint().map_err(|e| e.to_string())?;
        bytes += write_whole(&w.checkpoint(n), &[(cp.header(), cp.data())])?;
    }
    Ok(bytes)
}

/// Put back in `chat` the conversation `transcript` of the session in
/// `session`, from its state: its last segment, up to its last checkpoint
/// within the tokens processed, after the rows its segment starts after:
/// those of `prefixes` (processed when they are gone), or for a fork its
/// parent's. The state as written, then; an error when there is none to
/// use or it is refused, and the conversation is then empty or as it was.
pub fn restore(
    chat: &mut dyn Conversation,
    session: &Path,
    prefixes: &Path,
    transcript: &Transcript,
) -> Result<Written, String> {
    let id = chat
        .state_id()
        .ok_or("this model's state can't be read back here")?;
    let dir = session.join("state");
    let (segment, checkpoints) = segments(&dir).pop().ok_or("no saved state")?;
    let links = chain(&dir, segment)?;
    let leaf = &links[0];
    let processed = transcript.split().0.len();
    // the rows, contiguous from the first segment's start: where each of
    // the segment's own ends in its file
    let root = links.last().expect("one at least");
    let mut at = root.start;
    let mut reach = Vec::new();
    for (i, l) in links.iter().enumerate().rev() {
        if i == 0 {
            reach.push((at, 0u64));
        }
        for (peek, end) in index(&l.kv()) {
            match peek {
                Peek::Rows { from, to } if from == at && l.upto.is_none_or(|u| to <= u) => {
                    at = to;
                    if i == 0 {
                        reach.push((to, end));
                    }
                }
                _ => break,
            }
        }
        if l.upto.is_some_and(|u| at != u) {
            return Err("the state of the session it was forked from is gone".into());
        }
    }
    // the last checkpoint they reach, within the tokens processed: the
    // segment's own, or the one its fork starts from
    let theirs = leaf
        .base
        .as_ref()
        .map(|b| (b.pos, links[1].checkpoint(b.pos)));
    let (n, cut, path) = checkpoints
        .iter()
        .map(|&c| (c, leaf.checkpoint(c)))
        .chain(theirs)
        .filter(|(c, _)| *c <= processed)
        .filter_map(|(c, p)| {
            let cut = reach.iter().find(|(to, _)| *to == c)?.1;
            Some((c, cut, p))
        })
        .max_by_key(|(c, ..)| *c)
        .ok_or("no checkpoint the saved rows reach")?;
    let cp = checkpoint_of(&path).ok_or("its checkpoint can't be read")?;
    if root.start > transcript.tokens.len() {
        return Err("a segment past the conversation".into());
    }
    let prefix = prefix_path(prefixes, &id, &transcript.tokens[..root.start]);
    let mut files: Vec<(PathBuf, usize)> = links
        .iter()
        .rev()
        .map(|l| (l.kv(), l.upto.unwrap_or(n)))
        .collect();
    let first = root.start;
    let mut rows = rows_of(&prefix)
        .take_while(move |r| r.as_ref().map_or(true, |r| r.to() <= first))
        .chain(files.drain(..).flat_map(|(kv, upto)| {
            rows_of(&kv).take_while(move |r| r.as_ref().map_or(true, |r| r.from() < upto))
        }));
    chat.restore_state(transcript, &mut rows, cp)
        .map_err(|e| e.to_string())?;
    // what was written after the checkpoint goes: the next turn writes it again
    if let Ok(f) = OpenOptions::new().write(true).open(leaf.kv()) {
        let _ = f.set_len(cut);
        let _ = f.set_modified(SystemTime::now());
    }
    for c in checkpoints.into_iter().filter(|&c| c > n) {
        let _ = fs::remove_file(leaf.checkpoint(c));
    }
    touch(&path);
    for l in links.iter().skip(1) {
        touch(&l.kv());
    }
    if root.start > 0 {
        touch(&prefix);
    }
    Ok(Written {
        dir,
        segment,
        start: leaf.start,
        end: n,
        base: leaf.base.clone(),
    })
}

/// Whether the session in `session` has state to go on from: checkpoints,
/// or a fork's parent's
pub fn has_state(session: &Path) -> bool {
    let dir = session.join("state");
    segments(&dir)
        .last()
        .is_some_and(|(s, c)| !c.is_empty() || Base::read(&dir, *s).is_some())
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
/// first, but not the segment of `keep` (the conversation going on), nor
/// those it starts from. The bytes deleted.
pub fn trim(sessions: &Path, prefixes: &Path, budget: u64, keep: Option<&Written>) -> u64 {
    let mut units = units(sessions, prefixes);
    let mut total: u64 = units.iter().map(|u| u.bytes).sum();
    if total <= budget {
        return 0;
    }
    let kept: Vec<PathBuf> = keep.map_or_else(Vec::new, |w| {
        chain(&w.dir, w.segment).map_or_else(|_| vec![w.kv()], |c| c.iter().map(Link::kv).collect())
    });
    units.sort_by_key(|u| u.used);
    let mut freed = 0;
    for u in units {
        if total <= budget {
            break;
        }
        if kept.iter().any(|k| {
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
        assert_eq!(segments(&a), vec![(0, vec![40, 90]), (1, vec![12])]);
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
            base: None,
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

    #[test]
    fn forks_keep_their_base() {
        let root = scratch("forks");
        let project = root.join("sessions/p-1");
        let a = project.join("a").join("state");
        fs::create_dir_all(&a).unwrap();
        for f in ["0.kv", "0.10.ckpt", "0.20.ckpt"] {
            fs::write(a.join(f), b"x").unwrap();
        }
        let wa = Written {
            dir: a.clone(),
            segment: 0,
            start: 10,
            end: 20,
            base: None,
        };
        assert_eq!(wa.base_at(15), None, "no checkpoint there");
        let base = wa.base_at(20).unwrap();
        assert_eq!(
            base,
            Base {
                id: "a".into(),
                segment: 0,
                pos: 20
            }
        );
        // b, a fork of a at 20
        let wb = start_fork(&project.join("b"), base.clone()).unwrap();
        assert!(has_state(&project.join("b")));
        assert_eq!((wb.start, wb.end), (20, 20));
        assert_eq!(
            wb.base_at(20),
            Some(base.clone()),
            "its parent's checkpoint"
        );
        fs::write(wb.dir.join("0.30.ckpt"), b"x").unwrap();
        assert_eq!(wb.base_at(30).map(|b| b.id), Some("b".into()));
        assert_eq!(wb.base_at(10).map(|b| b.id), Some("a".into()), "further up");
        // a's segment is kept while b starts from it
        assert_eq!(referenced(&a), vec![0]);
        let mut w = wa.clone();
        w.next_segment(3);
        assert!(a.join("0.kv").exists() && w.segment == 1);
        drop_state(&project.join("a"));
        assert!(a.join("0.20.ckpt").exists());
        // and goes when b's state does
        drop_state(&project.join("b"));
        assert!(referenced(&a).is_empty());
        drop_state(&project.join("a"));
        assert!(!a.exists());
        let _ = fs::remove_dir_all(&root);
    }
}
