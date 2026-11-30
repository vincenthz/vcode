//! The collective's commands: `vcode collective …` and, in the interface,
//! `/collective …`, the same. This machine in a collective (founding one,
//! joining it, its server's membership, the relay), and an admin's
//! operations on it. And `vcode serve join`, the server's side of joining.

use std::io::{BufRead, Write};
use std::time::{Duration, Instant};

use collective::cert::Role;
use collective::keys::AdminId;
use collective::{Invite, RelayAddr};
use collective_node::admin::{self, INVITE_TTL};

use super::member::{Dirs, JOIN_WAIT, Result, Side, err, hostname};
use super::models::size;
use super::pool::Pool;

pub const USAGE: &str = "\
usage: vcode collective [command]     (or /collective [command] in vcode)

vcode can give its conversations to vcode servers (`vcode serve`) of a
collective: machines that reach each other directly or through a relay
(`collective-relay`, run on a machine every member can reach). The
model runs on the server; the tools still run here.

  (none)                       this machine in the collective, and the join
                               requests waiting if it is an admin's
  found [RELAY] [NAME]         a new collective: this machine its admin, and
                               this vcode a client named NAME (the host's
                               name by default). RELAY is KEY@HOST:PORT, as
                               `collective-relay keygen` printed it
  join [INVITE] [NAME]         this vcode in a collective, as a client, with
                               an invite from an admin; waits for the admin
                               to approve it
  server join [INVITE] [NAME]  this machine's vcode server (`vcode serve`)
                               in the collective, with an invite; on an
                               admin's machine, without one
  relay [KEY@HOST:PORT]        the relay; with an address, the relay from
                               now on (when it moved, or has a new key)
  leave [client|server]        out of the collective: this vcode (the
                               client), or its server; their keys are kept
  servers                      the vcode servers: online, load, how they are
                               reached, and the models they have
  info                         what is wrong, if something is: the relay
                               (does it answer, serve the collective, is
                               this vcode connected to it), this machine's
                               members as the relay sees them, the servers
  key                          this machine's admin key (made the first
                               time), for an admin to add (`admin add KEY`)
  invite client|server [NAME]  (admin) an invite for a vcode, or a vcode
                               server
  pending                      (admin) the join requests waiting
  approve NAME|KEY             (admin) let one in: check its key is the one
                               it printed
  deny NAME|KEY                (admin)
  invites                      (admin) the invites not used yet
  revoke NAME|KEY              (admin) put a client or a server out
  admin add|remove KEY         (admin) another admin, by its key

What isn't given is asked for, on the command line.
The files are in ~/.config/vcode/collective ($VCODE_COLLECTIVE_DIR).";

/// Asks the user for a line after a prompt
type Ask<'a> = &'a dyn Fn(&str) -> Result<String>;

/// Where a command runs: on the command line, or in the interface
pub struct Ctx<'a> {
    /// how the commands are typed there: `vcode collective`, `/collective`
    pub cmd: &'static str,
    /// says now what a command waits for
    pub say: &'a dyn Fn(String),
    /// asks the user for what wasn't given, when there is a terminal for it
    pub ask: Option<Ask<'a>>,
}

impl Ctx<'_> {
    /// What the user gives after `prompt`, or else how to give it
    fn ask(&self, prompt: &str, usage: &str) -> Result<String> {
        match self.ask {
            Some(ask) => ask(prompt),
            None => Err(format!(
                "{}: {} {usage}",
                prompt.trim_end_matches([':', ' ']),
                self.cmd
            )),
        }
    }

    /// How the other side of an invite uses it
    fn using(&self, r: Role) -> &'static str {
        match r {
            Role::Client => "/collective join INVITE in vcode, or vcode collective join INVITE",
            Role::Service => "/collective server join INVITE in vcode, or vcode serve join INVITE",
        }
    }
}

/// A line of what a command says
macro_rules! say {
    ($out:ident, $($t:tt)*) => {{
        $out.push_str(&format!($($t)*));
        $out.push('\n');
    }};
}

/// A line typed by the user after `prompt`, on the terminal
pub fn ask_terminal(prompt: &str) -> Result<String> {
    eprint!("{prompt}");
    let _ = std::io::stderr().flush();
    let mut line = String::new();
    std::io::stdin().lock().read_line(&mut line).map_err(err)?;
    let line = line.trim().to_string();
    if line.is_empty() {
        return Err("nothing given".into());
    }
    Ok(line)
}

/// Commands on the command line
pub fn terminal() -> Ctx<'static> {
    Ctx {
        cmd: "vcode collective",
        say: &|s| eprintln!("{s}"),
        ask: Some(&ask_terminal),
    }
}

fn role(s: &str) -> Result<Role> {
    match s {
        "client" => Ok(Role::Client),
        "server" | "service" => Ok(Role::Service),
        _ => Err(format!("client or server, not '{s}'")),
    }
}

fn shown(r: Role) -> &'static str {
    match r {
        Role::Client => "client",
        Role::Service => "server",
    }
}

/// How long ago `ms` (unix time) was
fn ago(ms: u64) -> String {
    let now = collective_node::os::now_ms();
    let s = now.saturating_sub(ms) / 1000;
    match s {
        0..60 => format!("{s}s ago"),
        60..3600 => format!("{}m ago", s / 60),
        3600..86400 => format!("{}h ago", s / 3600),
        _ => format!("{}d ago", s / 86400),
    }
}

/// `vcode collective ARGS`: what it says, to print
pub fn collective(args: &[String]) -> Result<String> {
    let dirs = Dirs::new()?;
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    run(&dirs, &args, &terminal(), None)
}

/// A collective command, `args`, where `cx` says: what it says. `pool` is
/// this vcode's view of the servers, if it has one
pub fn run(dirs: &Dirs, args: &[&str], cx: &Ctx, pool: Option<&Pool>) -> Result<String> {
    let mut out = String::new();
    match *args {
        [] | ["status"] => return status(dirs, cx),
        ["-h" | "--help" | "help"] => say!(out, "{USAGE}"),
        ["found", ref rest @ ..] if rest.len() <= 2 => {
            let relay = match rest.first() {
                Some(r) => r.to_string(),
                None => cx.ask("the relay (KEY@HOST:PORT): ", "found KEY@HOST:PORT [NAME]")?,
            };
            let relay: RelayAddr = relay.parse().map_err(err)?;
            let name = rest.get(1).map_or_else(hostname, |n| n.to_string());
            let id = dirs.found(relay, &name)?;
            let cmd = cx.cmd;
            say!(
                out,
                "collective {id}, founded: this machine is its admin, and {name} its first client"
            );
            say!(
                out,
                "on the relay's machine, serve it with: collective-relay add {id}"
            );
            say!(
                out,
                "then let a server in: `{cmd} invite server`, or this machine's: `{cmd} server join`"
            );
        }
        ["join", ref rest @ ..] if rest.len() <= 2 => {
            let invite = match rest.first() {
                Some(i) => i.to_string(),
                None => cx.ask("the invite (cv1:…): ", "join INVITE [NAME]")?,
            };
            let name = rest.get(1).map_or_else(hostname, |n| n.to_string());
            return join(dirs, Side::Client, &invite, &name, cx);
        }
        ["server", "join", ref rest @ ..] if rest.len() <= 2 => return server_join(dirs, rest, cx),
        ["relay"] => {
            let m = [Side::Client, Side::Server]
                .into_iter()
                .find_map(|s| dirs.membership(s).ok().flatten())
                .ok_or_else(|| super::member::not_in(Side::Client))?;
            say!(out, "{}", m.relay);
        }
        ["relay", addr] => {
            let relay: RelayAddr = addr.parse().map_err(err)?;
            let mut any = false;
            for side in [Side::Client, Side::Server] {
                if let Some(mut m) = dirs.membership(side)? {
                    m.relay = relay.clone();
                    dirs.save_membership(side, &m)?;
                    any = true;
                }
            }
            if !any {
                return Err(format!(
                    "not in a collective: the relay is given to `{} found` or comes with an invite",
                    cx.cmd
                ));
            }
            say!(out, "the relay is {relay} now");
            if dirs.membership(Side::Server)?.is_some() {
                say!(out, "(a `vcode serve` running uses it once started again)");
            }
        }
        ["leave"] => return leave(dirs, Side::Client, cx),
        ["leave", side] => {
            let side = match role(side)? {
                Role::Client => Side::Client,
                Role::Service => Side::Server,
            };
            return leave(dirs, side, cx);
        }
        ["info"] => return info(dirs, cx, pool),
        ["servers"] => {
            let started;
            let pool = match pool {
                Some(p) => p,
                None => {
                    started = Pool::start(dirs)?;
                    &started
                }
            };
            pool.refresh()?;
            return Ok(servers(pool, cx));
        }
        _ => return admin_command(dirs, args, cx),
    }
    out.truncate(out.trim_end().len());
    Ok(out)
}

/// An admin's commands, and `key`: what they say
fn admin_command(dirs: &Dirs, args: &[&str], cx: &Ctx) -> Result<String> {
    let mut out = String::new();
    match *args {
        ["invite", r, ref rest @ ..] if rest.len() <= 1 => {
            let r = role(r)?;
            let invite = dirs
                .admin()?
                .invite(r, rest.first().copied(), INVITE_TTL)
                .map_err(err)?;
            say!(out, "{invite}");
            say!(
                out,
                "(valid {}h; on the {} to let in: {})",
                INVITE_TTL.as_secs() / 3600,
                shown(r),
                cx.using(r)
            );
        }
        ["pending"] => {
            let p = dirs.admin()?.pending().map_err(err)?;
            if p.is_empty() {
                say!(out, "no join request waiting");
            }
            for p in p {
                say!(
                    out,
                    "{} ({}) {} · {}",
                    p.name,
                    shown(p.role),
                    p.key,
                    ago(p.at_ms)
                );
            }
        }
        ["approve", who] => {
            let c = dirs.admin()?.approve(who).map_err(err)?;
            say!(out, "{} is a {} now", c.name, shown(c.role));
        }
        ["deny", who] => {
            dirs.admin()?.deny(who).map_err(err)?;
            say!(out, "{who} denied");
        }
        ["invites"] => {
            let all = dirs.admin()?.invites().map_err(err)?;
            if all.is_empty() {
                say!(out, "no invite waiting to be used");
            }
            let now = collective_node::os::now_ms();
            for i in all {
                let left = i.expires_ms.saturating_sub(now) / 60_000;
                say!(
                    out,
                    "{} {} · {}h{:02}m left",
                    shown(i.role),
                    i.name.as_deref().unwrap_or("(any name)"),
                    left / 60,
                    left % 60
                );
            }
        }
        ["revoke", who] => {
            dirs.admin()?.revoke(who).map_err(err)?;
            say!(out, "{who} revoked");
        }
        ["admin", op @ ("add" | "remove"), key] => {
            let id: AdminId = key.parse().map_err(err)?;
            let a = dirs.admin()?;
            if op == "add" {
                a.add_admin(id).map_err(err)?;
                say!(out, "{id} is an admin now");
            } else {
                a.remove_admin(id).map_err(err)?;
                say!(
                    out,
                    "{id} is no longer an admin; what it signed is signed again"
                );
            }
        }
        ["key"] => {
            say!(out, "{}", dirs.admin_key()?.public);
        }
        _ => return Err(format!("unknown command (`{} help`)", cx.cmd)),
    }
    out.truncate(out.trim_end().len());
    Ok(out)
}

/// `side` of this machine joins with `invite`, as `name`
pub fn join(dirs: &Dirs, side: Side, invite: &str, name: &str, cx: &Ctx) -> Result<String> {
    if let Some(m) = dirs.membership(side)? {
        return Err(format!(
            "already in collective {} as {}",
            m.collective,
            m.cert().map(|c| c.name).unwrap_or_default()
        ));
    }
    let invite: Invite = invite.parse().map_err(err)?;
    let me = dirs.identity(side)?;
    let waiting = |k: &collective::PublicKey| {
        (cx.say)(format!(
            "waiting for an admin to approve {name}: `/collective approve {name}` (or `vcode collective approve {name}`)\nthe admin should check it sees this key: {k}"
        ));
    };
    let m = admin::join(&me, &invite, name, &waiting, JOIN_WAIT).map_err(err)?;
    let cert = m.cert().map_err(err)?;
    if cert.role != side.role() {
        let how = match cert.role {
            Role::Client => "join",
            Role::Service => "server join",
        };
        return Err(format!(
            "the invite was for a {}: it is joined with `{} {how}`",
            shown(cert.role),
            cx.cmd
        ));
    }
    dirs.save_membership(side, &m)?;
    Ok(format!(
        "{} is a {} of {}",
        cert.name,
        shown(cert.role),
        m.collective
    ))
}

/// This machine's server in the collective, with an invite if `args` has
/// one, else by this machine's admin: `[INVITE] [NAME]`
pub fn server_join(dirs: &Dirs, args: &[&str], cx: &Ctx) -> Result<String> {
    let invite = args.first().filter(|a| a.starts_with("cv1:"));
    let name = args
        .get(invite.is_some() as usize)
        .map_or_else(hostname, |n| n.to_string());
    if let Some(invite) = invite {
        return join(dirs, Side::Server, invite, &name, cx);
    }
    if dirs.is_admin() {
        if dirs.membership(Side::Server)?.is_some() {
            return Err("this machine's server is in the collective already".into());
        }
        let m = dirs.certify(Side::Server, &name)?;
        return Ok(format!(
            "{name} is a server of {}, let in by this machine's admin: start it with `vcode serve`",
            m.collective
        ));
    }
    let invite = cx.ask(
        "an invite from an admin (`invite server` on its machine): ",
        "server join INVITE [NAME]",
    )?;
    join(dirs, Side::Server, &invite, &name, cx)
}

/// `side` of this machine out of the collective
fn leave(dirs: &Dirs, side: Side, cx: &Ctx) -> Result<String> {
    let m = dirs
        .membership(side)?
        .ok_or_else(|| super::member::not_in(side))?;
    let name = m.cert().map(|c| c.name).unwrap_or_default();
    dirs.leave(side)?;
    let mut out = format!("{name} left collective {}", m.collective);
    let other = match side {
        Side::Client => Side::Server,
        Side::Server => Side::Client,
    };
    if dirs.is_admin() && dirs.membership(other)?.is_none() {
        let key = dirs.admin_key()?;
        if key.collective() == m.collective {
            out.push_str(&format!(
                "\nthis machine's admin key, the founder's, is kept: `{} found {}` lets this vcode in again",
                cx.cmd, m.relay
            ));
        } else {
            out.push_str(&format!(
                "\nthis machine's admin key is kept ({}): an invite from an admin lets this vcode in again",
                key.public
            ));
        }
    }
    Ok(out)
}

fn status(dirs: &Dirs, cx: &Ctx) -> Result<String> {
    let mut out = String::new();
    let mut any = false;
    for side in [Side::Client, Side::Server] {
        let Some(m) = dirs.membership(side)? else {
            continue;
        };
        if !any {
            say!(out, "collective {}", m.collective);
            say!(out, "relay      {}", m.relay);
            any = true;
        }
        let cert = m.cert().map_err(err)?;
        let what = match side {
            Side::Client => "vcode",
            Side::Server => "vcode serve",
        };
        say!(
            out,
            "{:<10} {} ({what}) {}",
            shown(cert.role),
            cert.name,
            cert.key
        );
    }
    let cmd = cx.cmd;
    if !any && !dirs.is_admin() {
        say!(
            out,
            "not in a collective: `{cmd} found RELAY` for a new one, `{cmd} join INVITE` for one there is (`{cmd} help`)"
        );
        say!(out, "files: {}", dirs.root.display());
        out.truncate(out.trim_end().len());
        return Ok(out);
    }
    if !any {
        say!(
            out,
            "not in a collective (`{cmd} found RELAY`, `{cmd} join INVITE`)"
        );
    }
    if dirs.is_admin() {
        say!(out, "admin      {}", dirs.admin_key()?.public);
        if any {
            match dirs.admin().and_then(|a| a.pending().map_err(err)) {
                Ok(p) if p.is_empty() => {}
                Ok(p) => {
                    say!(
                        out,
                        "\n{} join request(s) waiting (`{cmd} approve NAME`):",
                        p.len()
                    );
                    for p in p {
                        say!(
                            out,
                            "  {} ({}) {} · {}",
                            p.name,
                            shown(p.role),
                            p.key,
                            ago(p.at_ms)
                        );
                    }
                }
                Err(e) => say!(out, "(the relay: {e})"),
            }
        }
    }
    out.truncate(out.trim_end().len());
    Ok(out)
}

/// `d` in milliseconds, as shown
fn ms(d: Duration) -> String {
    format!("{} ms", d.as_millis())
}

/// `info`: the relay checked, this machine's members as it sees them, and
/// the servers
fn info(dirs: &Dirs, cx: &Ctx, pool: Option<&Pool>) -> Result<String> {
    let client = dirs.membership(Side::Client)?;
    let server = dirs.membership(Side::Server)?;
    let Some((side, m)) = (client.clone().map(|m| (Side::Client, m)))
        .or_else(|| server.clone().map(|m| (Side::Server, m)))
    else {
        return status(dirs, cx);
    };
    let mut out = String::new();
    let cmd = cx.cmd;
    say!(out, "collective {}", m.collective);
    say!(out, "relay      {}", m.relay);

    // this vcode's node: its own session with the relay
    let started;
    let fresh = pool.is_none();
    let pool = match (pool, &client) {
        (Some(p), _) => Some(p),
        (None, Some(_)) => match Pool::start(dirs) {
            Ok(p) => {
                started = p;
                Some(&*started)
            }
            Err(e) => {
                say!(out, "  this vcode can't start in the collective: {e}");
                None
            }
        },
        (None, None) => None,
    };
    // the relay, asked directly for its directory
    let t = Instant::now();
    let listed = admin::services(&dirs.identity(side)?, &m);
    match &listed {
        Ok(l) => say!(
            out,
            "  answers, in {}: it serves the collective; {} server(s) in its directory, {} online",
            ms(t.elapsed()),
            l.len(),
            l.iter().filter(|(_, m)| m.online).count()
        ),
        Err(e) => {
            say!(out, "  doesn't answer, after {}: {e}", ms(t.elapsed()));
            say!(
                out,
                "  on the relay's machine: `collective-relay run` running, its port open to UDP and TCP, \
                 and this collective in `collective-relay list`; a relay moved or with a new key: `{cmd} relay KEY@HOST:PORT`"
            );
        }
    }

    if let Some(p) = pool {
        // a node just started takes a moment to reach the relay (it had
        // the relay's check for it)
        let until = Instant::now() + Duration::from_secs(if fresh { 2 } else { 0 });
        let st = loop {
            let st = p.status();
            match &st {
                Ok(s) if !s.relay && Instant::now() < until => {
                    std::thread::sleep(Duration::from_millis(200))
                }
                _ => break st,
            }
        };
        match st {
            Ok(s) => {
                let how = if s.relay {
                    "connected to it"
                } else {
                    "NOT connected to it"
                };
                let endpoints = if s.endpoints.is_empty() {
                    "none".to_string()
                } else {
                    s.endpoints.join(", ")
                };
                say!(
                    out,
                    "  this vcode: {how} (port {}; endpoints: {endpoints})",
                    s.port
                );
                // a relay answers anyone's UDP probes: one running there
                // that drops the handshake has another key, or doesn't
                // serve the collective
                let probed = s.endpoints.iter().any(|e| e.ends_with("(reflexive)"));
                if listed.is_err() && !s.relay && probed {
                    say!(
                        out,
                        "  a relay runs there (it answers this vcode's UDP probes) but drops the handshake: \
                         its key isn't {}, or it doesn't serve this collective. On its machine, as the user \
                         and with the --dir it runs with: `collective-relay pubkey` should print the same, \
                         and `collective-relay list` should have {}",
                        m.relay.key,
                        m.collective
                    );
                }
            }
            Err(e) => say!(out, "  this vcode: {e}"),
        }
    }

    // this machine's members, as the relay sees them
    say!(out, "");
    for (side, m) in [(Side::Client, &client), (Side::Server, &server)] {
        let Some(m) = m else { continue };
        let cert = m.cert().map_err(err)?;
        let seen = match (side, &listed) {
            (Side::Server, Ok(l)) => match l.iter().find(|(c, _)| c.key == cert.key) {
                Some((_, x)) if x.online => " · online".to_string(),
                Some(_) => " · offline: is `vcode serve` running on this machine?".to_string(),
                None => " · not in the relay's directory".to_string(),
            },
            _ => String::new(),
        };
        let what = match side {
            Side::Client => "vcode",
            Side::Server => "vcode serve",
        };
        say!(
            out,
            "{:<10} {} ({what}) {}{seen}",
            shown(cert.role),
            cert.name,
            cert.key
        );
    }
    let relay = listed.is_ok();
    if dirs.is_admin() {
        say!(out, "admin      {}", dirs.admin_key()?.public);
        // (not asked without the relay: it would wait as long again)
        let pending = relay.then(|| dirs.admin().and_then(|a| a.pending().map_err(err)));
        match pending.unwrap_or(Ok(Vec::new())) {
            Ok(p) if p.is_empty() => {}
            Ok(p) => say!(
                out,
                "  {} join request(s) waiting: {} (`{cmd} approve NAME`)",
                p.len(),
                p.iter()
                    .map(|p| p.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Err(e) => say!(out, "  the join requests: {e}"),
        }
    }

    // the servers
    if let Some(p) = pool.filter(|_| relay) {
        say!(out, "");
        // what this vcode saw on its own, before this look
        if !fresh && let Some((at, why)) = p.looked() {
            let ago = at.elapsed().as_secs();
            match why {
                Some(e) => say!(out, "the servers' last look, {ago}s ago, failed: {e}"),
                None => say!(out, "the servers were last looked at {ago}s ago"),
            }
        }
        match p.refresh() {
            Ok(()) => out.push_str(&servers(p, cx)),
            Err(e) => {
                say!(out, "the servers can't be looked at: {e}");
            }
        }
    } else if pool.is_some() {
        say!(out, "\nthe servers can't be looked at without the relay");
    } else if client.is_none() {
        say!(
            out,
            "\nthis vcode is not in the collective: only its server is (`{cmd} join INVITE`)"
        );
    }
    out.truncate(out.trim_end().len());
    Ok(out)
}

/// The servers, as `pool` last saw them
pub fn servers(pool: &Pool, cx: &Ctx) -> String {
    let mut out = String::new();
    let all = pool.servers();
    // how each is reached, when there is a session with it
    let peers = pool.status().map(|s| s.peers).unwrap_or_default();
    let path = |key| {
        let p = peers.iter().find(|p| p.key == key)?;
        let path = p.path.as_ref()?;
        let rtt = p.rtt.map(|d| format!(", {}", ms(d))).unwrap_or_default();
        Some(format!(" · {path}{rtt}"))
    };
    if all.is_empty() {
        say!(
            out,
            "no vcode server in the collective (`{0} invite server`, or this machine's: `{0} server join`)",
            cx.cmd
        );
    }
    for s in all {
        if !s.online {
            say!(out, "{:<16} offline", s.name);
            continue;
        }
        match (&s.info, &s.error) {
            (Some(i), _) => {
                let l = &i.load;
                let rate = if l.gen_tps > 0 {
                    format!(" · {} tok/s", l.gen_tps)
                } else {
                    String::new()
                };
                let place = if i.place.is_empty() {
                    String::new()
                } else {
                    format!(" · {}", i.place)
                };
                let path = path(s.key).unwrap_or_default();
                say!(
                    out,
                    "{:<16} {} of {} conversations{rate}{place}{path}",
                    s.name,
                    l.busy,
                    l.slots
                );
                if i.models.is_empty() {
                    say!(out, "  no model biv runs in its cache");
                }
                for a in &i.models {
                    let state = match (a.loaded, a.busy) {
                        (false, _) => String::new(),
                        (true, 0) => " · loaded".into(),
                        (true, 1) => " · loaded, 1 conversation".into(),
                        (true, n) => format!(" · loaded, {n} conversations"),
                    };
                    say!(
                        out,
                        "  {:<18} {} · {} · {}k context{state}",
                        a.name,
                        a.spec,
                        size(a.bytes),
                        a.max_context >> 10
                    );
                }
            }
            (None, Some(e)) => say!(
                out,
                "{:<16} online, not answering{}: {e}",
                s.name,
                path(s.key).unwrap_or_default()
            ),
            (None, None) => say!(out, "{:<16} online", s.name),
        }
    }
    out.truncate(out.trim_end().len());
    out
}
