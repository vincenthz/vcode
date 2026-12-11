//! The vcode servers of the collective, as this vcode sees them: which are
//! online, what models they have (and have loaded), how busy they are.
//! Conversations go to the one best placed to take them: one with the
//! model loaded first, then the fastest.
//!
//! The relay's directory says which servers there are and which are
//! online; each online one is asked for its [`Info`] on a `status` stream.
//! This is done when the pool starts, then every [`REFRESH`], and sooner
//! when a conversation finds no server.

use std::io::{self, Read, Write};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use biv::chat::ChatOptions;
use biv::sampler::SamplerConfig;
use collective::control::Pending;
use collective::{Identity, Membership, PublicKey};
use collective_node::admin;
use collective_node::{Node, Stream};

use super::client::{self, OpenError, RemoteChat};
use super::member::{Dirs, Result, Side, err};
use super::models::Available;
use super::wire::{self, Info};
use crate::conv::{Conversation, Opened, Remote, RemoteModel};

/// How often the servers are looked at again
pub const REFRESH: Duration = Duration::from_secs(30);
/// How often at most when a conversation finds no server
const RETRY: Duration = Duration::from_secs(2);

/// A server, as last seen
#[derive(Debug, Clone)]
pub struct Seen {
    pub name: String,
    pub key: PublicKey,
    /// the relay says so
    pub online: bool,
    /// what it said of itself, when asked
    pub info: Option<Info>,
    /// why asking it failed
    pub error: Option<String>,
}

impl Seen {
    fn free(&self) -> usize {
        self.info
            .as_ref()
            .filter(|_| self.online)
            .map_or(0, |i| i.load.slots.saturating_sub(i.load.busy))
    }

    /// Its model a conversation of `model` would get
    fn has(&self, model: &str) -> Option<&Available> {
        let i = self.info.as_ref().filter(|_| self.online)?;
        super::models::pick(&i.models, model)
    }

    /// How fast a conversation would go there: its answers' rate, shared
    /// with those generating
    fn speed(&self) -> f64 {
        let Some(i) = &self.info else { return 0.0 };
        // not measured yet: as good as any
        let tps = if i.load.gen_tps == 0 {
            50
        } else {
            i.load.gen_tps
        };
        tps as f64 / (i.load.running + 1) as f64
    }
}

/// The halves of a stream, for a [`RemoteChat`]
struct Half(Arc<Stream>);

impl Read for Half {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        (&*self.0).read(buf)
    }
}

impl Write for Half {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        (&*self.0).write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        (&*self.0).flush()
    }
}

pub struct Pool {
    node: Node,
    me: Identity,
    membership: Membership,
    dirs: Dirs,
    servers: Mutex<Vec<Seen>>,
    /// the join requests waiting, when this machine is an admin's
    pending: Mutex<Vec<Pending>>,
    /// when the servers were last looked at
    refreshed: Mutex<Option<Instant>>,
    /// how that went: when, and why it failed if it did
    looked: Mutex<Option<(Instant, Option<String>)>>,
}

impl Pool {
    /// The client's node started, the servers looked at now and from then on
    pub fn start(dirs: &Dirs) -> Result<Arc<Pool>> {
        let membership = dirs
            .membership(Side::Client)?
            .ok_or_else(|| super::member::not_in(Side::Client))?;
        let node = dirs.start(Side::Client, None)?;
        let pool = Arc::new(Pool {
            node,
            me: dirs.identity(Side::Client)?,
            membership,
            dirs: dirs.clone(),
            servers: Mutex::default(),
            pending: Mutex::default(),
            refreshed: Mutex::default(),
            looked: Mutex::default(),
        });
        let weak: Weak<Pool> = Arc::downgrade(&pool);
        std::thread::Builder::new()
            .name("servers".into())
            .spawn(move || {
                while let Some(pool) = weak.upgrade() {
                    let _ = pool.refresh();
                    drop(pool);
                    std::thread::sleep(REFRESH);
                }
            })
            .map_err(err)?;
        Ok(pool)
    }

    pub fn servers(&self) -> Vec<Seen> {
        self.servers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn pending(&self) -> Vec<Pending> {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// When the servers were last looked at, and why that failed if it did
    pub fn looked(&self) -> Option<(Instant, Option<String>)> {
        self.looked
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// What this vcode's node says of itself: whether it is connected to the
    /// relay, its endpoints, its sessions with the servers
    pub fn status(&self) -> Result<collective_node::Status> {
        self.node.status().map_err(err)
    }

    /// The servers looked at again: the directory, then each online one
    /// asked how it is
    pub fn refresh(&self) -> Result<()> {
        let r = self.look();
        *self.looked.lock().unwrap_or_else(|e| e.into_inner()) =
            Some((Instant::now(), r.as_ref().err().cloned()));
        r
    }

    fn look(&self) -> Result<()> {
        *self.refreshed.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
        if self.dirs.is_admin()
            && let Ok(p) = self.dirs.admin().and_then(|a| a.pending().map_err(err))
        {
            *self.pending.lock().unwrap_or_else(|e| e.into_inner()) = p;
        }
        let listed = admin::services(&self.me, &self.membership).map_err(err)?;
        let probes: Vec<Seen> = std::thread::scope(|s| {
            let threads: Vec<_> = listed
                .into_iter()
                .map(|(cert, member)| {
                    s.spawn(move || {
                        let mut seen = Seen {
                            name: cert.name.clone(),
                            key: cert.key,
                            online: member.online,
                            info: None,
                            error: None,
                        };
                        if member.online {
                            match self.probe(&cert.key) {
                                Ok(i) => seen.info = Some(i),
                                Err(e) => seen.error = Some(e),
                            }
                        }
                        seen
                    })
                })
                .collect();
            threads.into_iter().filter_map(|t| t.join().ok()).collect()
        });
        *self.servers.lock().unwrap_or_else(|e| e.into_inner()) = probes;
        Ok(())
    }

    /// Looked at again if it wasn't lately
    fn refresh_soon(&self) {
        let last = *self.refreshed.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_none_or(|t| t.elapsed() >= RETRY) {
            let _ = self.refresh();
        }
    }

    fn connect(&self, key: &PublicKey, stream: &str) -> Result<(Half, Half)> {
        let s = Arc::new(self.node.connect(&key.to_string(), stream).map_err(err)?);
        Ok((Half(s.clone()), Half(s)))
    }

    /// Why no server takes a conversation of `model`: none has room, or
    /// none has it
    fn none_runs(&self, model: &str) -> String {
        if self.servers().iter().any(|s| s.has(model).is_some()) {
            format!("no vcode server with {model} has room")
        } else {
            format!("no vcode server has {model}")
        }
    }

    /// What a server says of itself
    fn probe(&self, key: &PublicKey) -> Result<Info> {
        let (mut r, mut w) = self.connect(key, wire::STATUS)?;
        let info = client::hello(&mut r, &mut w).map_err(err)?;
        r.0.finish();
        Ok(info)
    }
}

impl Remote for Pool {
    fn model(
        &self,
        wanted: &str,
        strict: bool,
        wait: Duration,
    ) -> std::result::Result<RemoteModel, String> {
        let until = Instant::now() + wait;
        loop {
            let servers: Vec<Seen> = self
                .servers()
                .into_iter()
                .filter(|s| s.online && s.info.is_some())
                .collect();
            // `wanted`, where it is best placed; else, unless it must be it, a
            // model loaded somewhere, else any
            let mut found: Vec<(&Seen, &Available)> = servers
                .iter()
                .filter_map(|s| s.has(wanted).map(|a| (s, a)))
                .collect();
            if found.is_empty() && !strict {
                found = servers
                    .iter()
                    .flat_map(|s| s.info.iter().flat_map(|i| &i.models).map(move |a| (s, a)))
                    .collect();
            }
            found.sort_by(|(s, a), (t, b)| {
                (b.loaded, t.free())
                    .cmp(&(a.loaded, s.free()))
                    .then(t.speed().total_cmp(&s.speed()))
            });
            if let Some((s, a)) = found.first() {
                return Ok(RemoteModel {
                    name: a.name.clone(),
                    key: a.spec.clone(),
                    max_context: a.max_context,
                    sampling: a.sampling.clone(),
                    server: s.name.clone(),
                });
            }
            if Instant::now() >= until {
                if servers.is_empty() {
                    return Err(
                        "no vcode server online in the collective (`/collective servers`)".into(),
                    );
                }
                let mut have: Vec<&str> = servers
                    .iter()
                    .flat_map(|s| s.info.iter().flat_map(|i| &i.models))
                    .map(|a| a.spec.as_str())
                    .collect();
                have.sort();
                have.dedup();
                return Err(format!(
                    "no vcode server has {wanted}; they have: {}",
                    if have.is_empty() {
                        "none".into()
                    } else {
                        have.join(", ")
                    }
                ));
            }
            std::thread::sleep(RETRY);
            self.refresh_soon();
        }
    }

    fn open(
        &self,
        model: &str,
        opts: ChatOptions,
        sampling: SamplerConfig,
        prefer: Option<&str>,
    ) -> std::result::Result<(Box<dyn Conversation + Send>, Opened), String> {
        let mut candidates: Vec<Seen> = self
            .servers()
            .into_iter()
            .filter(|s| s.has(model).is_some() && s.free() > 0)
            .collect();
        if candidates.is_empty() {
            self.refresh_soon();
            candidates = self
                .servers()
                .into_iter()
                .filter(|s| s.has(model).is_some() && s.free() > 0)
                .collect();
        }
        if candidates.is_empty() {
            return Err(self.none_runs(model));
        }
        // the one preferred (that has the session), then the model loaded
        // first: no wait
        let preferred = |s: &Seen| Some(s.name.as_str()) == prefer;
        let loaded = |s: &Seen| s.has(model).is_some_and(|a| a.loaded);
        candidates.sort_by(|a, b| {
            preferred(b)
                .cmp(&preferred(a))
                .then(loaded(b).cmp(&loaded(a)))
                .then(b.speed().total_cmp(&a.speed()))
        });
        let mut why = Vec::new();
        for s in candidates {
            let attempt = (|| {
                let failed = |e: String| OpenError::Failed(crate::conv::Error::Other(e));
                let (mut r, mut w) = self.connect(&s.key, wire::CHAT).map_err(failed)?;
                let info = client::hello(&mut r, &mut w).map_err(OpenError::Failed)?;
                RemoteChat::open(
                    s.name.clone(),
                    info.version,
                    Box::new(r),
                    Box::new(w),
                    model,
                    opts.clone(),
                    sampling.clone(),
                )
            })();
            match attempt {
                Ok((chat, opened)) => {
                    // counted until it says so itself
                    let mut servers = self.servers.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(i) = servers
                        .iter_mut()
                        .find(|x| x.key == s.key)
                        .and_then(|x| x.info.as_mut())
                    {
                        i.load.busy += 1;
                    }
                    return Ok((Box::new(chat), opened));
                }
                Err(e) => why.push(format!("{}: {e}", s.name)),
            }
        }
        Err(why.join("; "))
    }

    fn free(&self, model: &str) -> usize {
        self.servers()
            .iter()
            .filter(|s| s.has(model).is_some())
            .map(Seen::free)
            .sum()
    }
}
