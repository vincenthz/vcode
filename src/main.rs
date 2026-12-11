//! vcode: a terminal coding agent, with a Qwen model running locally on biv.

mod agent;
mod config;
mod conv;
mod download;
mod json;
mod procs;
mod prompt;
#[cfg(feature = "collective")]
mod remote;
mod roles;
mod sandbox;
mod session;
mod shadow;
mod skills;
mod state;
mod tar;
mod tools;
mod trace;
mod ui;

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::channel;

use agent::{Cmd, Config, Decision, Given, Msg};
use biv::chat::ReasoningEffort;

const USAGE: &str = "\
usage: vcode [options] [directory]
       vcode download [model]       download the models vcode is made for, or
                                    another of Hugging Face (--help)
       vcode sessions [command]     the sessions of a directory: list, rename,
                                    delete, export, prune (--help)
       vcode collective [command]   vcode servers in a collective, as /collective
                                    does in vcode (--help)
       vcode serve [options]        a vcode server (--help)

  -m, --model <path|name>  GGUF file, or a model of the Hugging Face cache
                           [default: the first of `vcode download --list` that
                           is downloaded; with none, vcode offers to download one]
  -p, --prompt <text>      do one task without the interface, printing the
                           transcript, then exit; \"/SKILL args\" uses one of
                           the project's skills
  -c, --continue           go on with the last session of the directory
  -r, --resume [id]        go on with a session: by its id (or the start of
                           it) or its title; without one, pick it from a list
      --all                with -c or -r, the sessions of -p runs too
      --record <level>     what is kept of the session: full, tokens or none
                           (also /session record) [default: the configuration's,
                           else full]
      --state-budget <n>   the disk the model's state of all sessions takes at
                           most, e.g. 32g; the least recently used goes first
                           [default: the configuration's, else 32g]
  -y, --yolo               run commands and edit files without asking
  -P, --pilot              pilot mode: the agent only plans and directs
                           subagents (explore, implement, verify, review,
                           formalize, document), keeping the overall view
      --no-think           answer without reasoning first (faster)
      --effort <level>     reasoning effort: low, medium, high, xhigh [default: medium]
      --ctx <n>            context size in tokens, e.g. 262144 or 256k; /context
                           changes it while running [default: 256k]
      --sub-ctx <n>        context size of the subagents the agent gives tasks
                           to, 0 for no subagents [default: 128k]
      --parallel <n>       subagents working at the same time at most, their
                           passes batched on the engine; 1 for one at a time
                           [default: 4]
  -n, --max-tokens <n>     tokens per answer, reasoning included [default: 16384]
      --max-steps <n>      tool calls the agent answers per message, at most
                           [default: 128]
      --cpu                run on the CPU instead of the GPU
  -d, --draft <n>          tokens drafted per step by the MTP head [default: engine's]
  -l, --lookup <n>         tokens proposed per step from the conversation, which
                           speeds up edits that copy code, 0 to disable [default: 7]
      --temp <f>           sampling temperature [default: the model's]
      --no-mouse           leave the mouse to the terminal, rather than scroll
                           and select in vcode
      --no-bell            don't ring the terminal's bell when an approval waits
                           or a long answer ends while you're elsewhere (also
                           /bell off)
      --notify             show desktop notifications at those times too, through
                           the terminal (iTerm2, kitty, WezTerm, Ghostty, foot)
                           or the system (also /notify on, /notify off)
      --trace <file>       trace the prompts, tokens and tool calls of the
                           agents to a file (also /debug <file>, /debug off)
  -s, --sandbox <spec>     run the tools in a sandbox, on a copy of the directory:
                             ssh:[user@]host[:port][,dir=PATH]
                               a host reached by ssh, in ~/vcode/<project> (or dir)
                             vemu:NAME[,image=PATH,kernel=PATH,memory=4G,cpus=4,
                                  key=PATH,vemu=PATH,append=CMDLINE]
                               a VM of vemu's, made on first use from the golden
                               image and its kernel, kept afterwards; nothing asks
                               for approval in it
                           Later starts copy only what changed. Changes made there
                           come here with /sandbox pull
      --pull               with -p and --sandbox: pull the changes made in the
                           sandbox once the task is done
      --compute <where>    where the model runs, in a collective (/collective):
                             local   here only
                             auto    here, and the subagents that don't fit here
                                     on vcode servers; only on servers when the
                                     model isn't here or is too large for this
                                     machine [default]
                             remote  on vcode servers only: no model loaded here;
                                     until in a collective, waits for /collective
                                     to join one
  -h, --help

The directory, the current one by default, is where the agent works. Its
AGENTS.md (or VCODE.md, CLAUDE.md) goes into the system prompt, with its
skills: the SKILL.md of each directory in .agents/skills, .vcode/skills or
.claude/skills. Only the directory's skills are used, not those of the user's
home directory.

Sessions are kept in ~/.local/share/vcode/sessions ($XDG_DATA_HOME), and the
configuration in ~/.config/vcode/config ($XDG_CONFIG_HOME): see
docs/sessions.md.";

const SESSIONS_USAGE: &str = "\
usage: vcode sessions [command] [directory]

  list [--all]                 the sessions of the directory (the current one),
                               the last updated first; those of -p runs too
                               with --all
  rename ID TITLE              name a session
  delete ID                    delete a session
  export ID [-o FILE]          the events of a session, as JSON lines
  prune [--older-than 30d] [--all-dirs]
                               delete the sessions not updated since (days d,
                               weeks w, hours h), of the directory or of all

A session is named by its id, the start of its id, or its title.";

/// Where the model runs
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Compute {
    Local,
    Auto,
    Remote,
}

struct Args {
    cfg: Config,
    compute: Compute,
    prompt: Option<String>,
    yolo: bool,
    mouse: bool,
    bell: bool,
    notify: bool,
    trace: Option<PathBuf>,
    sandbox: Option<sandbox::Spec>,
    pull: bool,
    /// -c
    continue_last: bool,
    /// -r, with its id if given
    resume: Option<Option<String>>,
    /// -c and -r take the sessions of -p runs too
    all: bool,
    /// --record
    record: Option<session::Level>,
    /// --state-budget
    state_budget: Option<u64>,
    /// no model vcode is made for is here, and none was named: offer them
    offer_download: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        cfg: Config {
            model: String::new(),
            model_given: false,
            cpu: !cfg!(target_os = "macos"),
            context: 256 << 10,
            sub_context: 128 << 10,
            pilot: false,
            max_tokens: 16384,
            max_steps: 128,
            thinking: true,
            effort: ReasoningEffort::Medium,
            draft: None,
            lookup: 7,
            temperature: None,
            cwd: std::env::current_dir().map_err(|e| e.to_string())?,
            parallel: 4,
            procs: procs::Procs::default(),
            sandbox: None,
            remote: conv::Servers::default(),
            local: true,
            skills: Arc::default(),
            record: session::Level::Full,
            resume: None,
            headless: false,
            given: Given::default(),
            state_budget: state::DEFAULT_BUDGET,
        },
        compute: Compute::Auto,
        prompt: None,
        yolo: false,
        mouse: true,
        bell: true,
        notify: false,
        trace: None,
        sandbox: None,
        pull: false,
        continue_last: false,
        resume: None,
        all: false,
        record: None,
        state_budget: None,
        offer_download: false,
    };
    let mut it = std::env::args().skip(1).peekable();
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        fn num<T: std::str::FromStr>(flag: &str, v: String) -> Result<T, String> {
            v.parse()
                .map_err(|_| format!("{flag}: invalid value '{v}'"))
        }
        fn tokens(flag: &str, v: String) -> Result<usize, String> {
            agent::parse_tokens(&v).ok_or_else(|| format!("{flag}: invalid size '{v}'"))
        }
        match flag.as_str() {
            "-m" | "--model" => a.cfg.model = val()?,
            "-p" | "--prompt" => a.prompt = Some(val()?),
            "-c" | "--continue" => a.continue_last = true,
            "-r" | "--resume" => {
                // an id, unless what follows is an option or the directory
                let id = it.next_if(|v| !v.starts_with('-') && !std::path::Path::new(v).is_dir());
                a.resume = Some(id);
            }
            "--all" => a.all = true,
            "--record" => {
                let v = val()?;
                a.record = Some(
                    session::Level::parse(&v)
                        .ok_or_else(|| format!("--record: full, tokens or none, not '{v}'"))?,
                );
            }
            "--state-budget" => {
                let v = val()?;
                a.state_budget = Some(
                    state::parse_size(&v)
                        .ok_or_else(|| format!("--state-budget: a size, e.g. 32g, not '{v}'"))?,
                );
            }
            "-y" | "--yolo" => a.yolo = true,
            "-P" | "--pilot" => {
                a.cfg.pilot = true;
                a.cfg.given.pilot = true;
            }
            "--no-think" => {
                a.cfg.thinking = false;
                a.cfg.given.thinking = true;
            }
            "--effort" => {
                let v = val()?;
                a.cfg.effort = ReasoningEffort::parse(&v)
                    .ok_or_else(|| format!("--effort: unknown level '{v}'"))?
            }
            "--ctx" => {
                a.cfg.context = tokens(&flag, val()?)?;
                a.cfg.given.context = true;
            }
            "--sub-ctx" => {
                a.cfg.sub_context = tokens(&flag, val()?)?;
                a.cfg.given.sub_context = true;
            }
            "--parallel" => {
                a.cfg.parallel = num(&flag, val()?)?;
                if a.cfg.parallel == 0 {
                    return Err("--parallel: at least 1".into());
                }
            }
            "-n" | "--max-tokens" => a.cfg.max_tokens = num(&flag, val()?)?,
            "--max-steps" => {
                a.cfg.max_steps = num(&flag, val()?)?;
                if a.cfg.max_steps == 0 {
                    return Err("--max-steps: at least 1".into());
                }
            }
            "--cpu" => a.cfg.cpu = true,
            "-d" | "--draft" => a.cfg.draft = Some(num(&flag, val()?)?),
            "-l" | "--lookup" => a.cfg.lookup = num(&flag, val()?)?,
            "--temp" => a.cfg.temperature = Some(num(&flag, val()?)?),
            "--no-mouse" => a.mouse = false,
            "--no-bell" => a.bell = false,
            "--notify" => a.notify = true,
            "--trace" => a.trace = Some(PathBuf::from(val()?)),
            "-s" | "--sandbox" => a.sandbox = Some(sandbox::Spec::parse(&val()?)?),
            "--pull" => a.pull = true,
            "--compute" => {
                a.compute = match val()?.as_str() {
                    "local" => Compute::Local,
                    "auto" => Compute::Auto,
                    "remote" => Compute::Remote,
                    v => return Err(format!("--compute: local, auto or remote, not '{v}'")),
                }
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            f if f.starts_with('-') => return Err(format!("unknown option {f}\n\n{USAGE}")),
            dir => {
                let path = PathBuf::from(dir);
                a.cfg.cwd = path.canonicalize().map_err(|e| format!("{dir}: {e}"))?;
                if !a.cfg.cwd.is_dir() {
                    return Err(format!("{dir}: not a directory"));
                }
            }
        }
    }
    a.cfg.model_given = !a.cfg.model.is_empty();
    if a.pull && (a.sandbox.is_none() || a.prompt.is_none()) {
        return Err("--pull goes with --sandbox and -p".into());
    }
    if a.continue_last && a.resume.is_some() {
        return Err("-c goes on with the last session, -r with another: one of them".into());
    }
    a.cfg.headless = a.prompt.is_some();
    Ok(a)
}

/// The configuration file's settings, and those of the session to go on
/// with (-c, -r): its model, unless -m names one. Without an id, -r picks
/// it in the interface.
fn settle(a: &mut Args) -> Result<(), String> {
    let (settings, warnings) = config::load()?;
    for w in warnings {
        eprintln!("vcode: {w}");
    }
    a.cfg.record = a.record.or(settings.record).unwrap_or(session::Level::Full);
    a.cfg.state_budget = a
        .state_budget
        .or(settings.state_budget)
        .unwrap_or(state::DEFAULT_BUDGET);
    let store = session::Store::default();
    let all = a.all || a.cfg.headless;
    let meta = match (&a.resume, a.continue_last) {
        (Some(Some(id)), _) => Some(store.find(&a.cfg.cwd, id)?),
        (Some(None), _) if a.cfg.headless => {
            return Err("-r with -p needs the session's id (vcode sessions list)".into());
        }
        (_, true) => Some(store.last(&a.cfg.cwd, all).ok_or_else(|| {
            format!(
                "no session to go on with in {}{}",
                a.cfg.cwd.display(),
                if all {
                    ""
                } else {
                    " (--all for those of -p runs)"
                }
            )
        })?),
        _ => None,
    };
    if let Some(m) = meta {
        if !a.cfg.model_given && !m.model.is_empty() {
            a.cfg.model = m.model.clone();
        }
        a.cfg.resume = Some(m.id);
    }
    if a.cfg.model.is_empty() {
        a.cfg.model = download::default_model();
        a.offer_download = !download::CHOICES.iter().any(|c| download::here(c.spec));
    }
    Ok(())
}

/// `vcode sessions ...`
fn sessions(argv: &[String]) -> Result<(), String> {
    let mut words = Vec::new();
    let mut all = false;
    let mut all_dirs = false;
    let mut out: Option<PathBuf> = None;
    let mut older = 30 * 86_400_000u64;
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "-h" | "--help" | "help" => {
                println!("{SESSIONS_USAGE}");
                return Ok(());
            }
            "--all" => all = true,
            "--all-dirs" => all_dirs = true,
            "-o" => out = Some(it.next().ok_or("-o needs a file")?.into()),
            "--older-than" => {
                let v = it.next().ok_or("--older-than needs a duration, e.g. 30d")?;
                older = duration_ms(v)
                    .ok_or_else(|| format!("--older-than: '{v}': e.g. 30d, 2w, 12h"))?;
            }
            f if f.starts_with('-') => {
                return Err(format!("unknown option {f}\n\n{SESSIONS_USAGE}"));
            }
            w => words.push(w.to_string()),
        }
    }
    // a last word that is a directory is the one whose sessions these are
    let mut cwd = std::env::current_dir().map_err(|e| e.to_string())?;
    let n_args = match words.first().map(String::as_str) {
        Some("rename") => 3,
        Some("delete" | "export") => 2,
        _ => 1,
    };
    if words.len() > n_args
        && let Some(dir) = words.last()
    {
        cwd = PathBuf::from(dir)
            .canonicalize()
            .map_err(|e| format!("{dir}: {e}"))?;
        words.pop();
    }
    let store = session::Store::default();
    let now = session::now_ms();
    let need = |i: usize, what: &str| {
        words
            .get(i)
            .cloned()
            .ok_or_else(|| format!("{} needs {what}\n\n{SESSIONS_USAGE}", words[0]))
    };
    match words.first().map(String::as_str).unwrap_or("list") {
        "list" | "ls" => {
            let list = store.list(&cwd, all);
            if list.is_empty() {
                let others = if all { 0 } else { store.list(&cwd, true).len() };
                match others {
                    0 => println!("no sessions in {}", cwd.display()),
                    n => println!(
                        "no sessions in {}, but {n} of -p runs: vcode sessions list --all",
                        cwd.display()
                    ),
                }
            }
            for m in list {
                println!(
                    "{}  {:>9}  {:>3} msg  {:>6} tok  {}{}",
                    m.id,
                    session::ago(m.updated, now),
                    m.turns,
                    m.tokens,
                    m.title,
                    if m.source == session::Source::Headless {
                        "  (-p)"
                    } else {
                        ""
                    },
                );
            }
        }
        "rename" => {
            let m = store.rename(&cwd, &need(1, "an id")?, &need(2, "a title")?)?;
            println!("{}  {}", m.id, m.title);
        }
        "delete" | "rm" => {
            let m = store.delete(&cwd, &need(1, "an id")?)?;
            println!("deleted {}  {}", m.id, m.title);
        }
        "export" => {
            let (_, text) = store.export(&cwd, &need(1, "an id")?)?;
            match out {
                Some(path) => {
                    std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?
                }
                None => print!("{text}"),
            }
        }
        "prune" => {
            let deleted = store.prune(
                (!all_dirs).then_some(cwd.as_path()),
                now.saturating_sub(older),
            );
            for m in &deleted {
                println!("deleted {}  {}  ({})", m.id, m.title, m.cwd);
            }
            println!(
                "{} session{} deleted",
                deleted.len(),
                if deleted.len() == 1 { "" } else { "s" }
            );
        }
        w => return Err(format!("unknown command '{w}'\n\n{SESSIONS_USAGE}")),
    }
    Ok(())
}

/// Milliseconds of `30d`, `2w`, `12h`
fn duration_ms(s: &str) -> Option<u64> {
    let (n, unit) = s.split_at(s.len().checked_sub(1)?);
    let n: u64 = n.parse().ok()?;
    let h = match unit {
        "h" => 1,
        "d" => 24,
        "w" => 24 * 7,
        _ => return None,
    };
    n.checked_mul(h * 3_600_000)
}

/// `vcode collective` and `vcode serve`
fn subcommand() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(sub @ ("collective" | "serve" | "sessions" | "download")) =
        argv.first().map(String::as_str)
    else {
        return;
    };
    if sub == "download" {
        let result = match &argv[1..] {
            [h] if matches!(h.as_str(), "-h" | "--help" | "help") => {
                println!("{}", download::USAGE);
                Ok(())
            }
            [] if interactive() => match ui::download::offer(false) {
                Ok(ui::download::Outcome::Incomplete) => std::process::exit(1),
                Ok(ui::download::Outcome::Quit) => std::process::exit(130),
                Ok(_) => Ok(()),
                Err(e) => Err(e.to_string()),
            },
            rest => download::cli(rest),
        };
        match result {
            Ok(()) => std::process::exit(0),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1)
            }
        }
    }
    if sub == "sessions" {
        match sessions(&argv[1..]) {
            Ok(()) => std::process::exit(0),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1)
            }
        }
    }
    #[cfg(feature = "collective")]
    let result = match sub {
        "collective" => remote::cli::collective(&argv[1..]).map(|out| {
            let out = out.trim_end();
            if !out.is_empty() {
                println!("{out}");
            }
        }),
        _ => remote::serve::serve(&argv[1..]),
    };
    #[cfg(not(feature = "collective"))]
    let result: Result<(), String> = Err(format!(
        "vcode {sub}: this vcode was built without collectives (the `collective` feature)"
    ));
    match result {
        Ok(()) => std::process::exit(0),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1)
        }
    }
}

/// The servers to use (none yet when not in a collective), whether the model
/// is loaded here, and `/collective` for the interface
type Setup = (conv::Servers, bool, Option<Arc<dyn conv::Collective>>);

#[cfg(feature = "collective")]
fn servers(compute: Compute, model: &str, headless: bool) -> Result<Setup, String> {
    use remote::member::{Dirs, Side, not_in};
    use remote::pool::Pool;
    let dirs = Dirs::new()?;
    let setup = |pool: Option<Arc<Pool>>, local: bool| -> Setup {
        let servers = conv::Servers::new(pool.clone().map(|p| p as Arc<dyn conv::Remote>));
        let attach = compute != Compute::Local;
        let collective = remote::setup::Setup::new(dirs.clone(), servers.clone(), attach, pool);
        (servers, local, Some(Arc::new(collective)))
    };
    if compute == Compute::Local {
        return Ok(setup(None, true));
    }
    if dirs.membership(Side::Client)?.is_none() {
        return match compute {
            // in the interface, /collective can join one
            Compute::Remote if headless => Err(not_in(Side::Client)),
            Compute::Remote => Ok(setup(None, false)),
            _ => Ok(setup(None, true)),
        };
    }
    let pool = match Pool::start(&dirs) {
        Ok(p) => p,
        Err(e) if compute == Compute::Auto => {
            eprintln!("vcode: the collective: {e}; working here only");
            return Ok(setup(None, true));
        }
        Err(e) => return Err(format!("the collective: {e}")),
    };
    let local = match compute {
        Compute::Remote => false,
        _ => fits_here(model),
    };
    if !local && compute == Compute::Auto {
        eprintln!(
            "vcode: {model} isn't here, or is too large for this machine: working on vcode servers"
        );
    }
    Ok(setup(Some(pool), local))
}

#[cfg(not(feature = "collective"))]
fn servers(compute: Compute, _: &str, _: bool) -> Result<Setup, String> {
    match compute {
        Compute::Remote => Err("--compute remote: built without collectives".into()),
        _ => Ok((conv::Servers::default(), true, None)),
    }
}

/// Whether the model is here and leaves a quarter of the memory free
#[cfg(feature = "collective")]
fn fits_here(model: &str) -> bool {
    let Ok(path) = biv_cli::hf::resolve(model) else {
        return false;
    };
    download::fits(std::fs::metadata(&path).map_or(0, |m| m.len()))
}

/// Whether standard input and error are a terminal, to ask the user
fn interactive() -> bool {
    use std::io::IsTerminal;
    std::io::stdin().is_terminal() && std::io::stderr().is_terminal()
}

/// Whether to offer models to download before starting: none was named,
/// none vcode is made for is here, the model is to run here, and the user
/// is there to answer and didn't say not to ask
fn offer_download(a: &Args) -> bool {
    if !a.offer_download
        || a.cfg.headless
        || a.compute == Compute::Remote
        || !interactive()
        || download::declined()
    {
        return false;
    }
    // in a collective, the servers may have it
    #[cfg(feature = "collective")]
    if a.compute == Compute::Auto
        && let Ok(dirs) = remote::member::Dirs::new()
        && let Ok(Some(_)) = dirs.membership(remote::member::Side::Client)
    {
        return false;
    }
    true
}

fn main() {
    subcommand();
    let mut args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    if let Err(e) = settle(&mut args) {
        eprintln!("error: {e}");
        std::process::exit(2);
    }
    if offer_download(&args) {
        use ui::download::Outcome;
        match ui::download::offer(true) {
            Ok(Outcome::Done) => args.cfg.model = download::default_model(),
            Ok(Outcome::Incomplete) => {
                if !download::CHOICES.iter().any(|c| download::here(c.spec)) {
                    eprintln!("vcode: no model yet: `vcode download` goes on with the download");
                    std::process::exit(1);
                }
                args.cfg.model = download::default_model();
            }
            Ok(Outcome::Skipped) => {}
            Ok(Outcome::Declined) => match download::decline() {
                Ok(()) => eprintln!(
                    "vcode: not asking again; `vcode download` downloads models when you want one"
                ),
                Err(e) => eprintln!("vcode: {e}"),
            },
            Ok(Outcome::Quit) => std::process::exit(130),
            Err(e) => eprintln!("vcode: the download dialog: {e}"),
        }
    }
    if let Some(path) = &args.trace
        && let Err(e) = trace::start(path)
    {
        eprintln!("error: --trace {e}");
        std::process::exit(2);
    }
    // before the interface: ssh may ask for a password
    let sandbox = args.sandbox.as_ref().map(|spec| {
        match sandbox::Sandbox::start(spec, &args.cfg.cwd, &mut |s| eprintln!("vcode: {s}")) {
            Ok(s) => Arc::new(s),
            Err(e) => {
                eprintln!("error: sandbox: {e}");
                std::process::exit(1);
            }
        }
    });
    args.cfg.sandbox = sandbox.clone();
    args.cfg.skills = skills::find(&args.cfg.cwd).into();
    let collective = match servers(args.compute, &args.cfg.model, args.prompt.is_some()) {
        Ok((remote, local, collective)) => {
            args.cfg.remote = remote;
            args.cfg.local = local;
            collective
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    // nothing to approve in a VM of its own
    let yolo = args.yolo || sandbox.as_ref().is_some_and(|s| s.vm);
    let stop = Arc::new(AtomicBool::new(false));
    let procs = args.cfg.procs.clone();
    let (cmd_tx, cmd_rx) = channel();
    let (msg_tx, msg_rx) = channel();
    agent::spawn(args.cfg.clone(), cmd_rx, msg_tx.clone(), stop.clone());

    if let Some(mut prompt) = args.prompt {
        let shown = prompt.clone();
        if let Some((skill, rest)) = skills::typed(&args.cfg.skills, &prompt) {
            prompt = match skills::message(&args.cfg.cwd, skill, rest) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            };
        }
        let status = headless(&prompt, &shown, yolo, cmd_tx, msg_rx);
        // what commands left running in the background
        procs.kill_all();
        if let Some(s) = &sandbox
            && args.pull
        {
            match s.pull() {
                Ok(r) => eprintln!("vcode: {}", r.describe("pulled", "from", &s.label)),
                Err(e) => eprintln!("error: sandbox: {e}"),
            }
        }
        close(sandbox.as_deref());
        trace::stop();
        std::process::exit(status);
    }
    let opts = ui::Options {
        cwd: args.cfg.cwd,
        thinking: args.cfg.thinking,
        accept_all: yolo,
        mouse: args.mouse,
        bell: args.bell,
        desktop: args.notify,
        theme: ui::themes::Theme::default(),
        procs: procs.clone(),
        sandbox: sandbox.clone(),
        collective,
        skills: args.cfg.skills.clone(),
        pick_session: (args.resume == Some(None)).then_some(args.all),
    };
    let result = ui::run(opts, cmd_tx, msg_tx, msg_rx, stop);
    // the commands running, and those left in the background
    procs.kill_all();
    close(sandbox.as_deref());
    // the tokens not written yet
    trace::stop();
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
    // the agent thread may be in the middle of an answer: don't wait for it
    std::process::exit(0);
}

/// Stop the sandbox, saying what changed there that wasn't pulled: it is
/// kept there for the next time
fn close(sandbox: Option<&sandbox::Sandbox>) {
    let Some(s) = sandbox else {
        return;
    };
    match s.changes() {
        Ok(c) if !c.is_empty() => eprintln!(
            "vcode: {} file{} changed in {} and not pulled; they are kept there \
             (/sandbox pull, after starting vcode with the same --sandbox)",
            c.len(),
            if c.len() == 1 { "" } else { "s" },
            s.label
        ),
        Ok(_) => {}
        Err(e) => eprintln!("vcode: sandbox {}: {e}", s.label),
    }
    if s.vm {
        eprintln!("vcode: stopping the VM {}…", s.label);
    }
    s.stop();
}

/// One task, its transcript on stdout: for scripts and tests
fn headless(
    prompt: &str,
    shown: &str,
    yolo: bool,
    cmd: std::sync::mpsc::Sender<Cmd>,
    msgs: std::sync::mpsc::Receiver<Msg>,
) -> i32 {
    let mut out = std::io::stdout();
    // the text of each subagent's current turn: subagents working at the
    // same time would mix their streams
    let mut texts: std::collections::HashMap<usize, String> = Default::default();
    let mut tasks = std::collections::HashSet::new();
    let mut sent = false;
    let mut status = 0;
    let mut session = None;
    let mut mid_line = false;
    let nl = |out: &mut std::io::Stdout, mid: &mut bool| {
        if std::mem::take(mid) {
            let _ = writeln!(out);
        }
    };
    for m in msgs {
        // a subagent's messages: its calls indented, its text dimmed
        let (task, m) = match m {
            Msg::Sub { task, msg } => (Some(task), *msg),
            m => (None, m),
        };
        let sub = task.is_some();
        let indent = task.map_or(String::new(), |t| format!("   #{t} | "));
        match m {
            Msg::Thinking(_) | Msg::ThinkingDone if sub => {}
            Msg::Answer(t) if let Some(task) = task => texts.entry(task).or_default().push_str(&t),
            Msg::TurnDone { stats, .. } if let Some(task) = task => {
                nl(&mut out, &mut mid_line);
                let text = texts.remove(&task).unwrap_or_default();
                for line in text.trim().lines() {
                    let _ = writeln!(out, "{indent}\x1b[2m{line}\x1b[0m");
                }
                eprintln!("{indent}[{stats}]");
            }
            Msg::Status(s) if !s.is_empty() => eprintln!("[{s}]"),
            Msg::Ready {
                model,
                backend,
                context,
                sub_context,
            } => eprintln!("[{model} · {backend} · {context} tokens, {sub_context} for subagents]"),
            Msg::Info(s) => {
                nl(&mut out, &mut mid_line);
                eprintln!("{indent}[{s}]");
            }
            Msg::Idle if !sent => {
                sent = true;
                let _ = cmd.send(Cmd::Send {
                    text: prompt.into(),
                    shown: shown.into(),
                });
            }
            Msg::Idle => break,
            // nothing to go on with when nothing is saved
            Msg::Session { id, level, .. } => {
                session = id.filter(|_| level != session::Level::None)
            }
            Msg::Thinking(t) => {
                let _ = write!(out, "\x1b[2m{t}\x1b[0m");
                mid_line = !t.ends_with('\n');
            }
            Msg::ThinkingDone => {
                let _ = writeln!(out, "\n");
                mid_line = false;
            }
            Msg::Answer(t) => {
                let _ = write!(out, "{t}");
                mid_line = !t.ends_with('\n');
            }
            Msg::ToolStart {
                id,
                tool,
                title,
                diff,
            } => {
                nl(&mut out, &mut mid_line);
                let name = tool.map_or("unknown function", tools::Tool::name);
                let tag = if tool == Some(tools::Tool::Task) {
                    tasks.insert(id);
                    format!(" #{id}")
                } else {
                    String::new()
                };
                let _ = writeln!(out, "{indent}-> {name}{tag}: {title}");
                if let Some(d) = diff {
                    let (a, r) = tools::count_changes(&d);
                    let _ = writeln!(out, "{indent}   (+{a} -{r})");
                }
            }
            Msg::Permission { reply, .. } => {
                let _ = reply.send(if yolo {
                    Decision::Allow
                } else {
                    Decision::Deny(Some(
                        "Not allowed in this mode: only read and search.".into(),
                    ))
                });
            }
            Msg::ToolDone { id, ok, summary } => {
                nl(&mut out, &mut mid_line);
                let _ = writeln!(
                    out,
                    "{indent}<- {}{summary}{}",
                    if ok { "" } else { "FAILED " },
                    if tasks.contains(&id) {
                        format!(" (#{id})")
                    } else {
                        String::new()
                    }
                );
            }
            Msg::Plan { overview, tasks } => {
                nl(&mut out, &mut mid_line);
                let _ = writeln!(out, "== plan\n{overview}\n\n{tasks}\n==");
            }
            Msg::TurnDone { stats, .. } => {
                nl(&mut out, &mut mid_line);
                eprintln!("{indent}[{stats}]");
            }
            Msg::Error(e) => {
                nl(&mut out, &mut mid_line);
                eprintln!("{indent}error: {e}");
                status = 1;
            }
            Msg::Fatal(e) => {
                eprintln!("error: {e}");
                return 1;
            }
            _ => {}
        }
        let _ = out.flush();
    }
    let _ = writeln!(out);
    if let Some(id) = session {
        eprintln!("[session {id}: vcode -c -p \"...\" goes on with it]");
    }
    status
}
