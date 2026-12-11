//! A vcode server's side of the conversations: each on a chat of the
//! engine of its model, driven by the requests of a stream.
//!
//! The server runs the models and nothing else: the tools the model calls
//! are run by the client, whose results come back as text. A stream's
//! requests are read on a thread of their own, so that a [`Request::Stop`]
//! reaches the turn being generated; they are done in their order on the
//! stream's thread.
//!
//! A model is loaded when a conversation first asks for it, on a thread of
//! its own that runs its batch scheduler; conversations hold a [`Lease`] of
//! it (a handle of the scheduler, the tokenizer). It is unloaded once no
//! conversation has held it for [`Options::idle`], or sooner when another
//! needs its memory, the one unused the longest first. Those `-m` named
//! are loaded at the start and kept.
//!
//! A conversation told which session of its client it is
//! ([`Request::Session`]) is saved after each change, in the server's
//! [`keep::Store`], and a later one of that client can go on with it
//! ([`Request::Resume`]).

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

use biv::batch::{self, BatchOptions, Handle};
use biv::chat::Event;
use biv::engine::Engine;
use biv::tokenizer::Tokenizer;

use super::keep::{self, Kept};
use super::models::{self, Available, size};
use super::wire::{self, Info, Load, Reply, Request, State};
use crate::conv::{self, Conversation, Local, LocalChat, Prefixes};
use crate::session::Level;

/// How often idle models are looked for
const REAP: Duration = Duration::from_secs(1);
/// How old the list of models of the cache may be: when asked for, and when
/// a conversation asks for a model not in it
const RESCAN: Duration = Duration::from_secs(60);
const RESCAN_MISSING: Duration = Duration::from_secs(5);

/// How a server serves
#[derive(Debug, Clone)]
pub struct Options {
    /// conversations at most, of all models
    pub slots: usize,
    /// tokens of context of a conversation, at most
    pub max_context: usize,
    pub cpu: bool,
    /// the models' temperature instead of their own
    pub temperature: Option<f32>,
    /// how long a model stays loaded without conversations
    pub idle: Duration,
    /// bytes of models loaded at most
    pub memory: u64,
    /// where the clients' sessions are kept: not kept if None
    pub keep: Option<keep::Store>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A model, loaded or being loaded
struct Host {
    spec: String,
    bytes: u64,
    /// never unloaded
    pinned: AtomicBool,
    state: Mutex<HostState>,
    changed: Condvar,
}

struct HostState {
    phase: Phase,
    /// conversations holding it
    leases: usize,
    /// when the last let it go
    last_used: Instant,
}

enum Phase {
    Loading,
    Ready(Ready),
    /// it couldn't be loaded
    Failed(String),
    /// unloaded: asked for again, it is loaded again
    Gone,
}

/// What a conversation needs of a loaded model; dropping it (with its
/// handles') unloads it
struct Ready {
    engine: Handle,
    tok: Arc<Tokenizer>,
    /// its vocabulary, as sessions record it
    vocab: Arc<str>,
    prefixes: Prefixes,
    /// dropped: the model's thread ends
    _stop: Sender<()>,
}

/// A model held by a conversation: it stays loaded meanwhile
pub struct Lease {
    host: Arc<Host>,
    engine: Handle,
    tok: Arc<Tokenizer>,
    vocab: Arc<str>,
    prefixes: Prefixes,
}

impl Lease {
    fn local(&self) -> Local<'_> {
        Local {
            engine: &self.engine,
            tok: &self.tok,
            prefixes: self.prefixes.clone(),
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut st = lock(&self.host.state);
        st.leases -= 1;
        st.last_used = Instant::now();
    }
}

/// The models in memory
#[derive(Default)]
struct Hosts {
    all: HashMap<String, Arc<Host>>,
    /// bytes of those being unloaded
    unloading: u64,
}

impl Hosts {
    fn bytes(&self) -> u64 {
        self.all.values().map(|h| h.bytes).sum()
    }
}

/// Why a model isn't given
enum Refused {
    /// not now: the memory is taken
    Busy(String),
    Failed(String),
}

/// What is served: the models, and the conversations' slots
pub struct Server {
    pub opts: Options,
    /// the models of the cache, as last scanned, and when
    cache: Mutex<(Option<Instant>, Vec<Available>)>,
    /// the models named with `-m`
    named: Mutex<Vec<Available>>,
    hosts: Mutex<Hosts>,
    /// a model unloaded
    unloaded: Condvar,
    /// the engine, as it describes itself, lately
    place: Mutex<String>,
    busy: AtomicUsize,
    running: AtomicUsize,
    /// tokens per second lately, of prompts and of answers
    rates: Mutex<(f64, f64)>,
    /// what was done, for the log
    log: Option<Box<dyn Fn(String) + Send + Sync>>,
}

/// One less conversation open when dropped
struct Slot<'a>(&'a AtomicUsize);

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

fn state(c: &dyn Conversation) -> State {
    State {
        n_past: c.n_past(),
        n_tokens: c.n_tokens(),
        system: c.n_system(),
        context: c.opts().context,
    }
}

fn error(e: conv::Error, state: State) -> Reply {
    Reply::Error {
        context_full: e == conv::Error::ContextFull,
        message: e.to_string(),
        state,
    }
}

fn failed(message: String) -> Reply {
    Reply::Error {
        context_full: false,
        message,
        state: State::default(),
    }
}

fn send(w: &mut impl Write, r: &Reply) -> io::Result<()> {
    wire::write_frame(w, &r.encode())
}

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.to_string())
}

/// `d` for people: `10m`, `90s`
pub fn duration(d: Duration) -> String {
    let s = d.as_secs();
    match s {
        _ if s >= 3600 && s.is_multiple_of(3600) => format!("{}h", s / 3600),
        _ if s >= 60 && s.is_multiple_of(60) => format!("{}m", s / 60),
        _ => format!("{s}s"),
    }
}

impl Server {
    /// A server, looking for its idle models from now on
    pub fn start(opts: Options, log: Option<Box<dyn Fn(String) + Send + Sync>>) -> Arc<Server> {
        let server = Arc::new(Server {
            // known once a model is loaded
            place: Mutex::default(),
            opts: Options {
                slots: opts.slots.max(1),
                ..opts
            },
            cache: Mutex::default(),
            named: Mutex::default(),
            hosts: Mutex::default(),
            unloaded: Condvar::new(),
            busy: AtomicUsize::new(0),
            running: AtomicUsize::new(0),
            rates: Mutex::new((0.0, 0.0)),
            log,
        });
        let weak: Weak<Server> = Arc::downgrade(&server);
        let _ = std::thread::Builder::new()
            .name("idle models".into())
            .spawn(move || {
                while let Some(server) = weak.upgrade() {
                    server.unload_idle();
                    drop(server);
                    std::thread::sleep(REAP);
                }
            });
        server
    }

    fn log(&self, s: String) {
        if let Some(l) = &self.log {
            l(s);
        }
    }

    pub fn load(&self) -> Load {
        let (p, g) = *lock(&self.rates);
        Load {
            slots: self.opts.slots,
            busy: self.busy.load(Ordering::SeqCst),
            running: self.running.load(Ordering::SeqCst),
            prompt_tps: p.round() as usize,
            gen_tps: g.round() as usize,
        }
    }

    pub fn info(&self) -> Info {
        Info {
            version: wire::VERSION,
            place: lock(&self.place).clone(),
            load: self.load(),
            models: self.models(RESCAN),
        }
    }

    /// The models it has, those named first, the cache scanned again if it
    /// is older than `fresh`; whether each is loaded, and how busy
    pub fn models(&self, fresh: Duration) -> Vec<Available> {
        let mut all = lock(&self.named).clone();
        {
            let mut cache = lock(&self.cache);
            if cache.0.is_none_or(|t| t.elapsed() >= fresh) {
                *cache = (Some(Instant::now()), models::available());
            }
            for a in &cache.1 {
                // a named one may be of the cache too, by a path
                if !all.iter().any(|n| n.file == a.file && n.bytes == a.bytes) {
                    all.push(a.clone());
                }
            }
        }
        let hosts = lock(&self.hosts);
        for a in &mut all {
            a.max_context = a.max_context.min(self.opts.max_context);
            if let Some(t) = self.opts.temperature {
                a.sampling.temperature = t;
            }
            if let Some(h) = hosts.all.get(&a.spec) {
                let st = lock(&h.state);
                a.loaded = matches!(st.phase, Phase::Ready(_));
                a.busy = st.leases;
            }
        }
        all
    }

    /// `spec` loaded now, and kept
    pub fn preload(self: &Arc<Self>, spec: &str) -> Result<Available, String> {
        let mut a = models::named(spec)?;
        a.max_context = a.max_context.min(self.opts.max_context);
        lock(&self.named).push(a.clone());
        match self.acquire(&a, true, &mut || {}) {
            Ok(_) => Ok(a),
            Err(Refused::Busy(e) | Refused::Failed(e)) => Err(e),
        }
    }

    /// The model `a` held, loaded first if it isn't (`loading` called then)
    fn acquire(
        self: &Arc<Self>,
        a: &Available,
        pin: bool,
        loading: &mut dyn FnMut(),
    ) -> Result<Lease, Refused> {
        loop {
            let host = {
                let mut hosts = lock(&self.hosts);
                match hosts.all.get(&a.spec) {
                    Some(h) => h.clone(),
                    None => self.load_new(&mut hosts, a)?,
                }
            };
            if pin {
                host.pinned.store(true, Ordering::SeqCst);
            }
            let mut st = lock(&host.state);
            if matches!(st.phase, Phase::Loading) {
                loading();
            }
            while matches!(st.phase, Phase::Loading) {
                st = host.changed.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            match &st.phase {
                Phase::Ready(r) => {
                    let lease = Lease {
                        host: host.clone(),
                        engine: r.engine.clone(),
                        tok: r.tok.clone(),
                        vocab: r.vocab.clone(),
                        prefixes: r.prefixes.clone(),
                    };
                    st.leases += 1;
                    return Ok(lease);
                }
                Phase::Failed(e) => return Err(Refused::Failed(e.clone())),
                // unloaded meanwhile: loaded again
                Phase::Gone | Phase::Loading => continue,
            }
        }
    }

    /// `a` being loaded, on a thread of its own, room made for it
    fn load_new(self: &Arc<Self>, hosts: &mut Hosts, a: &Available) -> Result<Arc<Host>, Refused> {
        let budget = self.opts.memory;
        if a.bytes > budget {
            return Err(Refused::Failed(format!(
                "{} ({}) is larger than the memory this server gives models ({}, --memory)",
                a.spec,
                size(a.bytes),
                size(budget)
            )));
        }
        // the models unused the longest unloaded, while it doesn't fit
        while hosts.bytes() + a.bytes > budget {
            let victim = hosts
                .all
                .values()
                .filter(|h| !h.pinned.load(Ordering::SeqCst))
                .filter_map(|h| {
                    let st = lock(&h.state);
                    let idle = matches!(st.phase, Phase::Ready(_)) && st.leases == 0;
                    idle.then(|| (st.last_used, h.spec.clone()))
                })
                .min();
            let Some((_, spec)) = victim else {
                return Err(Refused::Busy(format!(
                    "no memory to load {} ({}): {} of {} taken by models in use",
                    a.spec,
                    size(a.bytes),
                    size(hosts.bytes()),
                    size(budget)
                )));
            };
            self.unload(hosts, &spec, &format!("to make room for {}", a.spec));
        }
        let host = Arc::new(Host {
            spec: a.spec.clone(),
            bytes: a.bytes,
            pinned: AtomicBool::new(false),
            state: Mutex::new(HostState {
                phase: Phase::Loading,
                leases: 0,
                last_used: Instant::now(),
            }),
            changed: Condvar::new(),
        });
        let (me, h) = (self.clone(), host.clone());
        let a = a.clone();
        std::thread::Builder::new()
            .name(format!("model {}", a.name))
            .spawn(move || me.run_model(a, h))
            .map_err(|e| Refused::Failed(e.to_string()))?;
        hosts.all.insert(host.spec.clone(), host.clone());
        Ok(host)
    }

    /// The model `spec` let go: its thread ends once its conversations'
    /// handles are dropped, which they are (it has none)
    fn unload(&self, hosts: &mut Hosts, spec: &str, why: &str) {
        let Some(h) = hosts.all.remove(spec) else {
            return;
        };
        hosts.unloading += h.bytes;
        let ready = {
            let mut st = lock(&h.state);
            std::mem::replace(&mut st.phase, Phase::Gone)
        };
        h.changed.notify_all();
        drop(ready);
        self.log(format!("unloading {spec} ({why})"));
    }

    /// The models without conversations for long enough unloaded
    fn unload_idle(&self) {
        let mut hosts = lock(&self.hosts);
        let idle: Vec<String> = hosts
            .all
            .values()
            .filter(|h| !h.pinned.load(Ordering::SeqCst))
            .filter(|h| {
                let st = lock(&h.state);
                matches!(st.phase, Phase::Ready(_))
                    && st.leases == 0
                    && st.last_used.elapsed() >= self.opts.idle
            })
            .map(|h| h.spec.clone())
            .collect();
        let why = format!("unused for {}", duration(self.opts.idle));
        for spec in idle {
            self.unload(&mut hosts, &spec, &why);
        }
    }

    /// The thread of a model: loaded, ready until unloaded
    fn run_model(&self, a: Available, host: Arc<Host>) {
        // the memory of those unloaded for it given back first
        {
            let mut hosts = lock(&self.hosts);
            while hosts.unloading > 0 && hosts.bytes() + hosts.unloading > self.opts.memory {
                hosts = self.unloaded.wait(hosts).unwrap_or_else(|e| e.into_inner());
            }
        }
        self.log(format!("loading {} ({})", a.spec, size(a.bytes)));
        let t = Instant::now();
        let mut ready = false;
        let result = crate::agent::with_model(&a.spec, self.opts.cpu, None, &|_| {}, |m| {
            let tok = m.tok.clone();
            let vocab: Arc<str> = crate::agent::vocab_id(&tok).into();
            batch::serve(m.engine.as_ref(), &BatchOptions::default(), |h| {
                let (stop, stopped) = channel::<()>();
                *lock(&self.place) = h.description();
                {
                    let mut st = lock(&host.state);
                    st.phase = Phase::Ready(Ready {
                        engine: h.clone(),
                        tok,
                        vocab,
                        prefixes: Prefixes::default(),
                        _stop: stop,
                    });
                    st.last_used = Instant::now();
                }
                host.changed.notify_all();
                ready = true;
                self.log(format!(
                    "{} loaded in {:.1}s",
                    a.spec,
                    t.elapsed().as_secs_f64()
                ));
                drop(h);
                // until the server lets it go
                let _ = stopped.recv();
            })
            .map_err(|e| e.to_string())
        });
        let mut hosts = lock(&self.hosts);
        match result {
            Ok(()) if ready => {
                hosts.unloading -= a.bytes;
                self.log(format!("{} unloaded", a.spec));
            }
            Ok(()) | Err(_) => {
                let e = result.err().unwrap_or_else(|| "not loaded".into());
                self.log(format!("{}: {e}", a.spec));
                if hosts
                    .all
                    .get(&a.spec)
                    .is_some_and(|h| Arc::ptr_eq(h, &host))
                {
                    hosts.all.remove(&a.spec);
                }
                lock(&host.state).phase = Phase::Failed(e);
                host.changed.notify_all();
            }
        }
        self.unloaded.notify_all();
    }

    /// A turn's rates, in the averages
    fn measured(&self, prompt: (usize, f64), answer: (usize, f64)) {
        let mut r = lock(&self.rates);
        let mix = |avg: &mut f64, (n, s): (usize, f64)| {
            // too few tokens say more of the overhead than of the rate
            if n < 16 || s <= 0.0 {
                return;
            }
            let rate = n as f64 / s;
            *avg = if *avg == 0.0 {
                rate
            } else {
                0.7 * *avg + 0.3 * rate
            };
        };
        mix(&mut r.0, prompt);
        mix(&mut r.1, answer);
    }

    /// The requests of a stream of `who` (whose key is `client`), until it
    /// ends: its two halves, read on another thread
    pub fn serve(
        self: &Arc<Self>,
        who: &str,
        client: &str,
        reader: impl Read + Send,
        mut writer: impl Write,
    ) -> io::Result<()> {
        let (tx, rx) = channel();
        // turns asked so far, and up to which one to stop
        let asked = AtomicUsize::new(0);
        let stop = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|s| {
            let stop_r = stop.clone();
            let asked_r = &asked;
            s.spawn(move || {
                let mut reader = reader;
                while let Ok(Some(frame)) = wire::read_frame(&mut reader) {
                    match Request::decode(&frame) {
                        Ok(Request::Stop) => {
                            stop_r.store(asked_r.load(Ordering::SeqCst), Ordering::SeqCst)
                        }
                        Ok(r) => {
                            if matches!(r, Request::User(_) | Request::Tools(_)) {
                                asked_r.fetch_add(1, Ordering::SeqCst);
                            }
                            if tx.send(Ok(r)).is_err() {
                                break;
                            }
                        }
                        Err(_) => {
                            let _ = tx.send(Err(bad("malformed request")));
                            break;
                        }
                    }
                }
                // gone: what is being generated is for no one
                stop_r.store(usize::MAX, Ordering::SeqCst);
            });
            let next = || rx.recv().ok().transpose();
            match next()? {
                Some(Request::Hello { version })
                    if (wire::OLDEST..=wire::VERSION).contains(&version) =>
                {
                    send(&mut writer, &Reply::Hello(self.info()))?
                }
                Some(Request::Hello { version }) => {
                    let why = format!(
                        "protocol version {version}, this server speaks {} to {}",
                        wire::OLDEST,
                        wire::VERSION
                    );
                    send(&mut writer, &Reply::Busy(why))?;
                    return Ok(());
                }
                Some(_) => return Err(bad("no hello")),
                None => return Ok(()),
            }
            // until a conversation is opened
            let (key, mut opts, sampling) = loop {
                match next()? {
                    Some(Request::Status) => send(&mut writer, &Reply::Status(self.load()))?,
                    Some(Request::Open(o)) => break *o,
                    Some(Request::Hello { .. }) => return Err(bad("hello again")),
                    Some(_) => return Err(bad("no conversation open")),
                    None => return Ok(()),
                }
            };
            // a slot, unless they are all taken
            let n = self.busy.fetch_add(1, Ordering::SeqCst);
            let _slot = Slot(&self.busy);
            if n >= self.opts.slots {
                let why = format!("all {} conversations taken", self.opts.slots);
                return send(&mut writer, &Reply::Busy(why));
            }
            let find = |fresh| models::pick(&self.models(fresh), &key).cloned();
            let found = find(RESCAN).or_else(|| find(RESCAN_MISSING));
            let Some(a) = found else {
                return send(&mut writer, &failed(format!("no model {key} here")));
            };
            let mut loading = || {
                self.log(format!("{who}: waiting for {} to load", a.spec));
                let _ = send(&mut writer, &Reply::Loading(a.spec.clone()));
            };
            let lease = match self.acquire(&a, false, &mut loading) {
                Ok(l) => l,
                Err(Refused::Busy(why)) => return send(&mut writer, &Reply::Busy(why)),
                Err(Refused::Failed(e)) => return send(&mut writer, &failed(e)),
            };
            opts.context = opts.context.min(a.max_context);
            let mut chat = match lease.local().open(opts, sampling) {
                Ok((c, opened)) => {
                    self.log(format!(
                        "{who}: conversation of {} tokens with {}{}",
                        c.opts().context,
                        a.spec,
                        match opened.processed {
                            Some(t) => format!(
                                ", system prompt {} tokens in {:.1}s",
                                opened.system,
                                t.as_secs_f64()
                            ),
                            None => String::new(),
                        }
                    ));
                    send(&mut writer, &Reply::Opened(opened, state(&c)))?;
                    c
                }
                Err(e) => return send(&mut writer, &error(e, State::default())),
            };
            let c = &mut chat;
            let mut turns = 0;
            // the session it is kept as
            let mut kept: Option<Kept> = None;
            let save = |c: &LocalChat<'_>, kept: &mut Option<Kept>| {
                if let (Some(store), Some(k)) = (&self.opts.keep, kept.as_mut())
                    && let Err(e) = store.save(c, k, &a.spec, &lease.vocab)
                {
                    self.log(format!("{who}: session {}: {e}", k.id()));
                }
            };
            while let Some(req) = next()? {
                let input = match &req {
                    Request::User(t) => Some(conv::Input::User(t)),
                    Request::Tools(r) => Some(conv::Input::Tools(r)),
                    _ => None,
                };
                if let Some(input) = input {
                    turns += 1;
                    let reply = self.turn(c, input, &mut writer, &|| {
                        stop.load(Ordering::SeqCst) >= turns
                    })?;
                    save(c, &mut kept);
                    send(&mut writer, &reply)?;
                    continue;
                }
                let reply = match req {
                    Request::Hello { .. } => return Err(bad("hello again")),
                    Request::Open(_) => return Err(bad("open again")),
                    Request::Status => Reply::Status(self.load()),
                    Request::Count(texts) => {
                        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
                        Reply::Counts(c.count(&texts))
                    }
                    Request::Reply {
                        thinking,
                        max_tokens,
                    } => {
                        c.set_reply(thinking, max_tokens);
                        continue;
                    }
                    Request::Clear => match c.clear() {
                        Ok(()) => {
                            save(c, &mut kept);
                            Reply::Ok(None, state(c))
                        }
                        Err(e) => error(e, state(c)),
                    },
                    Request::Resize(n) => match c.resize(n.min(a.max_context)) {
                        Ok(()) => {
                            save(c, &mut kept);
                            Reply::Ok(None, state(c))
                        }
                        Err(e) => error(e, state(c)),
                    },
                    Request::Reconfigure(o) => {
                        let mut o = *o;
                        o.context = c.opts().context;
                        match c.reconfigure(o) {
                            Ok(opened) => {
                                save(c, &mut kept);
                                Reply::Ok(Some(opened), state(c))
                            }
                            Err(e) => error(e, state(c)),
                        }
                    }
                    Request::Session { id, level } => {
                        let Some(store) = &self.opts.keep else {
                            continue;
                        };
                        // one of a later vcode: what is kept stays
                        let level = Level::parse(&level).unwrap_or(Level::Tokens);
                        match store.keep(client, id.as_deref(), level, kept.take()) {
                            Ok(k) => kept = k,
                            Err(e) => self.log(format!("{who}: {e}")),
                        }
                        // what it has so far, at once
                        save(c, &mut kept);
                        continue;
                    }
                    Request::Resume { id, level, tokens } => {
                        let level = Level::parse(&level).unwrap_or(Level::Tokens);
                        let resumed = match &self.opts.keep {
                            None => Err("that server keeps no sessions".to_string()),
                            Some(store) => {
                                store.resume(c, client, (&id, level, tokens), &lease.vocab)
                            }
                        };
                        match resumed {
                            Ok((k, read)) => {
                                self.log(format!(
                                    "{who}: session {id} resumed ({tokens} tokens{})",
                                    if read { ", its state read back" } else { "" }
                                ));
                                kept = Some(k);
                                if !read {
                                    save(c, &mut kept);
                                }
                                Reply::Ok(None, state(c))
                            }
                            Err(e) => {
                                // as it was, or empty: then from its system prompt
                                if c.n_past() < c.n_system() {
                                    let _ = c.clear();
                                }
                                Reply::Error {
                                    context_full: false,
                                    message: e,
                                    state: state(c),
                                }
                            }
                        }
                    }
                    Request::Write(messages) => match c.write(&messages) {
                        Ok(_) => {
                            save(c, &mut kept);
                            Reply::Ok(None, state(c))
                        }
                        Err(e) => error(e, state(c)),
                    },
                    Request::User(_) | Request::Tools(_) | Request::Stop => {
                        unreachable!("handled above")
                    }
                };
                send(&mut writer, &reply)?;
            }
            // the chat before the lease it is of
            drop(chat);
            drop(lease);
            Ok(())
        })
    }

    /// One turn of `chat`, its events written as they come: its last reply
    fn turn(
        &self,
        chat: &mut LocalChat<'_>,
        input: conv::Input<'_>,
        writer: &mut impl Write,
        stop: &(dyn Fn() -> bool + Sync),
    ) -> io::Result<Reply> {
        self.running.fetch_add(1, Ordering::SeqCst);
        let t0 = Instant::now();
        let mut t1 = None;
        let mut failed = None;
        let result = chat.turn(
            input,
            &mut |ev| {
                if failed.is_some() {
                    return;
                }
                let r = match ev {
                    Event::PromptDone => {
                        t1 = Some(Instant::now());
                        Reply::PromptDone
                    }
                    Event::Thinking(t) => Reply::Thinking(t.into()),
                    Event::ThinkingDone => Reply::ThinkingDone,
                    Event::Answer(t) => Reply::Answer(t.into()),
                    // in the stats at the end
                    Event::ToolCall(_) => return,
                };
                if let Err(e) = send(writer, &r) {
                    failed = Some(e);
                }
            },
            // a client gone stops the turn too
            &|| stop(),
        );
        self.running.fetch_sub(1, Ordering::SeqCst);
        if let Some(e) = failed {
            return Err(e);
        }
        Ok(match result {
            Ok(stats) => {
                let t1 = t1.unwrap_or(t0);
                self.measured(
                    (stats.prompt_tokens, (t1 - t0).as_secs_f64()),
                    (stats.gen_tokens, t1.elapsed().as_secs_f64()),
                );
                Reply::Done(stats, state(chat))
            }
            Err(e) => error(e, state(chat)),
        })
    }
}
