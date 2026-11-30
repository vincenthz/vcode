//! `/collective` in the interface: the collective's commands, and this
//! vcode's servers started (or stopped) when one of them puts it in a
//! collective (or out of it), or changes its relay.

use std::sync::{Arc, Mutex};

use super::cli::{self, Ctx};
use super::member::{Dirs, Result, Side};
use super::pool::Pool;
use crate::conv::{Collective, Remote, Servers};

/// What a membership is, to see it changed
fn fingerprint(dirs: &Dirs) -> Option<String> {
    let m = dirs.membership(Side::Client).ok().flatten()?;
    Some(format!("{} {} {}", m.collective, m.relay, m.cert))
}

pub struct Setup {
    dirs: Dirs,
    /// where the agent finds the servers
    servers: Servers,
    /// whether its conversations may go to them (not with `--compute local`)
    attach: bool,
    /// the membership of this vcode last seen, and the servers as seen with it
    state: Mutex<(Option<String>, Option<Arc<Pool>>)>,
}

impl Setup {
    /// `pool`: the servers seen with the membership there is now, if any
    pub fn new(dirs: Dirs, servers: Servers, attach: bool, pool: Option<Arc<Pool>>) -> Setup {
        let seen = fingerprint(&dirs);
        Setup {
            dirs,
            servers,
            attach,
            state: Mutex::new((seen, pool)),
        }
    }

    fn pool(&self) -> Option<Arc<Pool>> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .1
            .clone()
    }

    /// The servers started again if this vcode's membership changed, stopped
    /// if it left: a word on it, if it did
    fn sync(&self) -> Option<String> {
        let now = fingerprint(&self.dirs);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 == now {
            return None;
        }
        state.0 = now.clone();
        state.1 = None;
        if self.attach {
            self.servers.set(None);
        }
        now.as_ref()?;
        let pool = match Pool::start(&self.dirs) {
            Ok(p) => p,
            Err(e) => return Some(format!("the collective: {e}")),
        };
        // its thread looks at the servers: the relay may not serve the
        // collective yet, right after it is founded
        state.1 = Some(pool.clone());
        if !self.attach {
            return Some("(--compute local: the conversations stay here)".into());
        }
        self.servers.set(Some(pool as Arc<dyn Remote>));
        Some("the conversations may go to the collective's servers now".into())
    }
}

impl Collective for Setup {
    fn command(&self, args: &[&str], say: &dyn Fn(String)) -> Result<String> {
        let cx = Ctx {
            cmd: "/collective",
            say,
            ask: None,
        };
        let pool = self.pool();
        let mut out = cli::run(&self.dirs, args, &cx, pool.as_deref());
        if let Some(note) = self.sync() {
            if let Ok(out) = &mut out {
                out.push('\n');
                out.push_str(&note);
            } else {
                say(note);
            }
        } else if let Some(p) = &pool {
            if args.is_empty() {
                // and the servers
                let _ = p.refresh();
                if let Ok(out) = &mut out {
                    out.push_str("\n\n");
                    out.push_str(&cli::servers(p, &cx));
                }
            } else if !matches!(
                args,
                ["servers" | "info" | "help" | "status" | "relay" | "key", ..]
            ) {
                // what changed shows soon
                let _ = p.refresh();
            }
        }
        out
    }

    fn waiting(&self) -> Vec<String> {
        self.pool()
            .map(|p| p.pending().into_iter().map(|p| p.name).collect())
            .unwrap_or_default()
    }
}
