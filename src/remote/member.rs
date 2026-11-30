//! vcode in a collective: its identities, memberships and the admin key,
//! in files of its own.
//!
//! A machine can be in the collective twice: as a client (the vcode the
//! user runs, which opens conversations) and as a service (`vcode serve`,
//! which runs them), each with an identity of its own, as collective
//! wants. An admin's key, if this machine has one, is kept beside them.
//!
//! ```text
//! ~/.config/vcode/collective/      (or $VCODE_COLLECTIVE_DIR)
//!   admin.key                      an admin of the collective, if any
//!   client/key, member.json, state.json
//!   server/key, member.json, state.json
//! ```

use std::path::PathBuf;
use std::time::Duration;

use collective::cert::{Cert, Role, Trust};
use collective::{AdminKey, Identity, Membership, RelayAddr};
use collective_node::admin::Admin;
use collective_node::files::{
    load_admin_key, load_identity, load_membership, save_admin_key, save_identity, save_membership,
};
use collective_node::os::{now_ms, random};
use collective_node::{Config, Node};

pub type Result<T> = std::result::Result<T, String>;

pub fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Which of this machine's members
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// the vcode the user runs
    Client,
    /// `vcode serve`
    Server,
}

impl Side {
    fn dir(self) -> &'static str {
        match self {
            Side::Client => "client",
            Side::Server => "server",
        }
    }

    pub fn role(self) -> Role {
        match self {
            Side::Client => Role::Client,
            Side::Server => Role::Service,
        }
    }
}

/// Where the files are
#[derive(Debug, Clone)]
pub struct Dirs {
    pub root: PathBuf,
}

/// The configuration directory of the user
fn config_dir() -> Option<PathBuf> {
    if cfg!(windows) {
        return std::env::var_os("APPDATA").map(PathBuf::from);
    }
    std::env::var_os("XDG_CONFIG_HOME")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
}

impl Dirs {
    pub fn new() -> Result<Dirs> {
        if let Some(d) = std::env::var_os("VCODE_COLLECTIVE_DIR").filter(|d| !d.is_empty()) {
            return Ok(Dirs { root: d.into() });
        }
        let root = config_dir()
            .ok_or("no configuration directory: set HOME or VCODE_COLLECTIVE_DIR")?
            .join("vcode")
            .join("collective");
        Ok(Dirs { root })
    }

    fn key_path(&self, side: Side) -> PathBuf {
        self.root.join(side.dir()).join("key")
    }

    fn member_path(&self, side: Side) -> PathBuf {
        self.root.join(side.dir()).join("member.json")
    }

    pub fn state_path(&self, side: Side) -> PathBuf {
        self.root.join(side.dir()).join("state.json")
    }

    fn admin_path(&self) -> PathBuf {
        self.root.join("admin.key")
    }

    /// The identity of `side`, made the first time
    pub fn identity(&self, side: Side) -> Result<Identity> {
        let path = self.key_path(side);
        if !path.exists() {
            save_identity(&Identity::generate(random()), &path, false).map_err(err)?;
        }
        load_identity(&path).map_err(err)
    }

    /// The membership of `side`, if it is in a collective
    pub fn membership(&self, side: Side) -> Result<Option<Membership>> {
        let path = self.member_path(side);
        if !path.exists() {
            return Ok(None);
        }
        load_membership(&path).map(Some).map_err(err)
    }

    pub fn save_membership(&self, side: Side, m: &Membership) -> Result<()> {
        save_membership(m, &self.member_path(side)).map_err(err)
    }

    pub fn is_admin(&self) -> bool {
        self.admin_path().exists()
    }

    /// This machine's admin key, made the first time: an admin once the
    /// collective's admins add it
    pub fn admin_key(&self) -> Result<AdminKey> {
        let path = self.admin_path();
        if !path.exists() {
            save_admin_key(&AdminKey::generate(random()), &path, false).map_err(err)?;
        }
        load_admin_key(&path).map_err(err)
    }

    /// This machine as an admin: its key, and the collective and relay of
    /// its members here
    pub fn admin(&self) -> Result<Admin> {
        if !self.is_admin() {
            return Err(format!(
                "not an admin here: no {}",
                self.admin_path().display()
            ));
        }
        let key = load_admin_key(&self.admin_path()).map_err(err)?;
        let (side, m) = [Side::Client, Side::Server]
            .into_iter()
            .find_map(|s| self.membership(s).ok().flatten().map(|m| (s, m)))
            .ok_or("an admin key but no membership here: its relay isn't known")?;
        Ok(Admin::new(key, m.collective, m.relay, self.identity(side)?))
    }

    /// A new collective, with this machine's admin as its founder and its
    /// client as its first member, `name`: the collective's id
    /// (its admin key, the one this machine has if it has one)
    pub fn found(&self, relay: RelayAddr, name: &str) -> Result<String> {
        for side in [Side::Client, Side::Server] {
            if let Some(m) = self.membership(side)? {
                return Err(format!(
                    "this machine is in collective {} already (`leave` it first)",
                    m.collective
                ));
            }
        }
        let key = self.admin_key()?;
        let me = self.identity(Side::Client)?;
        let id = key.collective();
        let cert = Cert::sign(&key, id, Role::Client, me.public, name, 0, now_ms()).map_err(err)?;
        self.save_membership(
            Side::Client,
            &Membership::new(&cert, relay, &Trust::new(id)),
        )?;
        Ok(id.to_string())
    }

    /// `side` out of its collective: its membership and what its node
    /// remembered gone, its key kept
    pub fn leave(&self, side: Side) -> Result<()> {
        for path in [self.member_path(side), self.state_path(side)] {
            match std::fs::remove_file(&path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(format!("{}: {e}", path.display())),
            }
        }
        Ok(())
    }

    /// `side` let in by this machine's admin, as `name`, without an invite
    pub fn certify(&self, side: Side, name: &str) -> Result<Membership> {
        let admin = self.admin()?;
        let me = self.identity(side)?;
        let cert = admin
            .certify(side.role(), me.public, name, 0)
            .map_err(err)?;
        let trust = admin.state().map_err(err)?.trust;
        let m = Membership::new(&cert, admin.relay.clone(), &trust);
        self.save_membership(side, &m)?;
        Ok(m)
    }

    /// The node of `side`, started
    pub fn start(&self, side: Side, log: Option<collective_node::Log>) -> Result<Node> {
        let m = self.membership(side)?.ok_or_else(|| not_in(side))?;
        let mut config = Config::new(self.identity(side)?, m);
        config.state = Some(self.state_path(side));
        // a port of its own: a client and a server may run on one machine
        config.port = 0;
        config.log = log;
        Node::start(config).map_err(err)
    }
}

/// What to do when `side` isn't in a collective
pub fn not_in(side: Side) -> String {
    match side {
        Side::Client => {
            "not in a collective: `/collective found RELAY` or `/collective join INVITE` \
             in vcode (or `vcode collective found|join`)"
                .into()
        }
        Side::Server => "this machine's server is not in a collective: `/collective server join` \
             in vcode, or `vcode serve join [INVITE]`"
            .into(),
    }
}

/// How long `join` waits for an admin
pub const JOIN_WAIT: Duration = Duration::from_secs(24 * 3600);

/// This machine's name, for its members' default names
pub fn hostname() -> String {
    let out = std::process::Command::new("hostname").output();
    let name = out
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    // the short name: `box.local` is `box`
    let name = name.split('.').next().unwrap_or("").to_string();
    if name.is_empty() {
        "vcode".into()
    } else {
        name
    }
}
