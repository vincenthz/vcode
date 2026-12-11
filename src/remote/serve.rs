//! `vcode serve`: a vcode server of the collective. It runs the
//! conversations vcode clients open on it, each model loaded when one asks
//! for it, on the model's batch scheduler; the clients run the tools.

use std::time::Duration;

use super::cli;
use super::member::{Dirs, Result, Side, err};
use super::models::size;
use super::server::{self, Server};
use super::wire;

pub const USAGE: &str = "\
usage: vcode serve [options]
       vcode serve join [INVITE] [NAME]

A vcode server: this machine runs models for the vcode clients of its
collective, which give it their conversations (or only their subagents'
when they have the model too). The tools still run on the clients.

The models are those of its Hugging Face cache biv runs: one is loaded
when a conversation asks for it, and unloaded once none has used it for
--idle, or sooner when another needs the memory (the one unused the
longest first).

  join [INVITE] [NAME]    this machine in the collective as a server named
                          NAME (the host's name by default), with an invite
                          (`/collective invite server` on an admin's
                          machine); on an admin's machine, without one.
                          The same as `/collective server join` in vcode

  -m, --model <path|name> a model loaded now and kept loaded, as for vcode;
                          again for another
      --idle <time>       how long a model stays loaded unused, e.g. 90s,
                          10m, 1h [default: 10m]
      --memory <size>     bytes of models loaded at most, e.g. 48g
                          [default: three quarters of this machine's]
      --slots <n>         conversations at the same time at most, each with
                          its own session in memory [default: 4]
      --state-budget <size>
                          bytes of the model's state kept of the clients'
                          sessions, so that they resume at once, e.g. 64g
                          [default: 32g; 0 keeps their tokens only]
  -c, --ctx <n>           tokens of context of a conversation at most
                          [default: 256k, at most the model's]
      --temp <f>          sampling temperature [default: the model's]
      --cpu               run on the CPU instead of the GPU
  -h, --help

Clients use a server that has their model, loaded or not; one with it
loaded first. `/collective servers` in vcode lists the models of each.";

/// `90s`, `10m`, `1h`, or seconds
fn parse_duration(s: &str) -> Option<Duration> {
    let (n, unit) = match s.char_indices().find(|(_, c)| !c.is_ascii_digit()) {
        Some((i, _)) => s.split_at(i),
        None => (s, "s"),
    };
    let n: u64 = n.parse().ok()?;
    let secs = match unit {
        "s" => 1,
        "m" | "min" => 60,
        "h" => 3600,
        _ => return None,
    };
    Some(Duration::from_secs(n.checked_mul(secs)?))
}

/// `48g`, `48GB`, `512m`, or bytes
fn parse_size(s: &str) -> Option<u64> {
    let lower = s.to_ascii_lowercase();
    let lower = lower.strip_suffix('b').unwrap_or(&lower);
    let (n, unit) = match lower
        .char_indices()
        .find(|(_, c)| !c.is_ascii_digit() && *c != '.')
    {
        Some((i, _)) => lower.split_at(i),
        None => (lower, ""),
    };
    let n: f64 = n.parse().ok()?;
    let unit = match unit {
        "" => 1.0,
        "k" => 1e3,
        "m" => 1e6,
        "g" => 1e9,
        "t" => 1e12,
        _ => return None,
    };
    (n >= 0.0).then_some((n * unit) as u64)
}

struct Options {
    models: Vec<String>,
    server: server::Options,
}

/// `vcode serve ARGS`
pub fn serve(args: &[String]) -> Result<()> {
    let dirs = Dirs::new()?;
    if args.first().map(String::as_str) == Some("join") {
        return join(&dirs, &args[1..]);
    }
    let mut o = Options {
        models: Vec::new(),
        server: server::Options {
            slots: 4,
            max_context: 256 << 10,
            cpu: !cfg!(target_os = "macos"),
            temperature: None,
            idle: Duration::from_secs(600),
            memory: crate::download::physical_memory().map_or(u64::MAX, |m| m / 4 * 3),
            keep: Some(super::keep::Store {
                root: crate::sandbox::data_dir().join("serve"),
                budget: crate::state::DEFAULT_BUDGET,
            }),
        },
    };
    let s = &mut o.server;
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let mut val = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        match flag.as_str() {
            "-m" | "--model" => o.models.push(val()?),
            "--idle" => {
                let v = val()?;
                s.idle = parse_duration(&v).ok_or_else(|| format!("--idle: invalid time '{v}'"))?
            }
            "--memory" => {
                let v = val()?;
                s.memory = parse_size(&v).ok_or_else(|| format!("--memory: invalid size '{v}'"))?
            }
            "--state-budget" => {
                let v = val()?;
                let b = crate::state::parse_size(&v)
                    .ok_or_else(|| format!("--state-budget: invalid size '{v}'"))?;
                if let Some(k) = &mut s.keep {
                    k.budget = b;
                }
            }
            "--slots" => {
                s.slots = val()?.parse().map_err(|_| "--slots: a number")?;
                if s.slots == 0 {
                    return Err("--slots: at least 1".into());
                }
            }
            "-c" | "--ctx" => {
                let v = val()?;
                s.max_context = crate::agent::parse_tokens(&v)
                    .ok_or_else(|| format!("--ctx: invalid size '{v}'"))?
            }
            "--temp" => s.temperature = Some(val()?.parse().map_err(|_| "--temp: a number")?),
            "--cpu" => s.cpu = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            f => return Err(format!("unknown option {f}\n\n{USAGE}")),
        }
    }
    run(&dirs, o)
}
fn join(dirs: &Dirs, args: &[String]) -> Result<()> {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    println!("{}", cli::server_join(dirs, &args, &cli::terminal())?);
    Ok(())
}

fn log(s: &str) {
    eprintln!("vcode serve: {s}");
}

fn run(dirs: &Dirs, o: Options) -> Result<()> {
    let node = dirs.start(Side::Server, None)?;
    let name = node.name().to_string();
    let s = &o.server;
    if let Some(k) = &s.keep {
        let n = k.prune(super::keep::KEPT_DAYS);
        if n > 0 {
            log(&format!(
                "{n} session(s) no client went on with for {} days deleted",
                super::keep::KEPT_DAYS
            ));
        }
    }
    let server = Server::start(s.clone(), Some(Box::new(|s: String| log(&s))));
    for spec in &o.models {
        server.preload(spec)?;
    }
    let models = server.models(Duration::ZERO);
    log(&format!(
        "{name} serving {} model(s), loaded when asked for and unloaded after {} unused, \
         {} of them at most; {} conversations of {}k tokens at most",
        models.len(),
        server::duration(s.idle),
        size(s.memory),
        s.slots,
        s.max_context >> 10
    ));
    for a in &models {
        let kept = if a.loaded { " (kept loaded)" } else { "" };
        log(&format!("  {} · {}{kept}", a.spec, size(a.bytes)));
    }
    let server = &server;
    std::thread::scope(|sc| {
        loop {
            let inc = node.accept().map_err(err)?;
            if inc.service != wire::CHAT && inc.service != wire::STATUS {
                inc.stream.reset(1);
                continue;
            }
            let chat = inc.service == wire::CHAT;
            let who = inc.peer.name.clone();
            let client = inc.peer.key.to_string();
            sc.spawn(move || {
                let stream = inc.stream;
                let r = server.serve(&who, &client, &stream, &stream);
                if chat {
                    match r {
                        Ok(()) => log(&format!("{who}: conversation over")),
                        Err(e) => log(&format!("{who}: {e}")),
                    }
                }
                stream.finish();
                let _ = stream.close(Duration::from_secs(5));
            });
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations() {
        assert_eq!(parse_duration("90s"), Some(Duration::from_secs(90)));
        assert_eq!(parse_duration("10m"), Some(Duration::from_secs(600)));
        assert_eq!(parse_duration("1h"), Some(Duration::from_secs(3600)));
        assert_eq!(parse_duration("30"), Some(Duration::from_secs(30)));
        assert_eq!(parse_duration("0"), Some(Duration::ZERO));
        assert_eq!(parse_duration("m"), None);
        assert_eq!(parse_duration("5d"), None);
        assert_eq!(server::duration(Duration::from_secs(600)), "10m");
        assert_eq!(server::duration(Duration::from_secs(90)), "90s");
    }

    #[test]
    fn sizes() {
        assert_eq!(parse_size("48g"), Some(48_000_000_000));
        assert_eq!(parse_size("48GB"), Some(48_000_000_000));
        assert_eq!(parse_size("1.5g"), Some(1_500_000_000));
        assert_eq!(parse_size("512M"), Some(512_000_000));
        assert_eq!(parse_size("1000"), Some(1000));
        assert_eq!(parse_size("lots"), None);
    }
}
