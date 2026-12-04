//! vcode: a terminal coding agent, with a Qwen model running locally on biv.

mod agent;
mod conv;
mod procs;
mod prompt;
#[cfg(feature = "collective")]
mod remote;
mod roles;
mod sandbox;
mod skills;
mod tar;
mod tools;
mod trace;
mod ui;

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::channel;

use agent::{Cmd, Config, Decision, Msg};
use biv::chat::ReasoningEffort;

/// The models used without `-m`
const DEFAULT_MODELS: [&str; 3] = [
    "hf.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF:Q8_0",
    "hf.co/unsloth/Qwen3.8-27B-GGUF:Q4_1",
    "hf.co/unsloth/Qwen3.8-27B-GGUF:Q8_0",
];

fn default_model() -> String {
    DEFAULT_MODELS
        .iter()
        .find(|m| biv_cli::hf::resolve(m).is_ok())
        .unwrap_or(&DEFAULT_MODELS[1])
        .to_string()
}

const USAGE: &str = "\
usage: vcode [options] [directory]
       vcode collective [command]   vcode servers in a collective, as /collective
                                    does in vcode (--help)
       vcode serve [options]        a vcode server (--help)

  -m, --model <path|name>  GGUF file, or a model of the Hugging Face cache
                           [default: hf.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF:Q8_0
                           if downloaded, else hf.co/unsloth/Qwen3.8-27B-GGUF:Q4_1]
  -p, --prompt <text>      do one task without the interface, printing the
                           transcript, then exit; \"/SKILL args\" uses one of
                           the project's skills
  -y, --yolo               run commands and edit files without asking
  -P, --pilot              pilot mode: the agent only plans and directs
                           subagents (explore, implement, verify, review,
                           formalize, document), keeping the overall view
      --no-think           answer without reasoning first (faster)
      --effort <level>     reasoning effort: low, medium, high, xhigh [default: medium]
  -c, --ctx <n>            context size in tokens, e.g. 262144 or 256k; /context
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
home directory.";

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
    };
    let mut it = std::env::args().skip(1);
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
            "-y" | "--yolo" => a.yolo = true,
            "-P" | "--pilot" => a.cfg.pilot = true,
            "--no-think" => a.cfg.thinking = false,
            "--effort" => {
                let v = val()?;
                a.cfg.effort = ReasoningEffort::parse(&v)
                    .ok_or_else(|| format!("--effort: unknown level '{v}'"))?
            }
            "-c" | "--ctx" => a.cfg.context = tokens(&flag, val()?)?,
            "--sub-ctx" => a.cfg.sub_context = tokens(&flag, val()?)?,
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
    if a.cfg.model.is_empty() {
        a.cfg.model = default_model();
    }
    if a.pull && (a.sandbox.is_none() || a.prompt.is_none()) {
        return Err("--pull goes with --sandbox and -p".into());
    }
    Ok(a)
}

/// `vcode collective` and `vcode serve`
fn subcommand() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(sub @ ("collective" | "serve")) = argv.first().map(String::as_str) else {
        return;
    };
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
    let size = std::fs::metadata(&path).map_or(0, |m| m.len());
    physical_memory().is_none_or(|mem| size.saturating_mul(4) < mem.saturating_mul(3))
}

/// Bytes of memory of this machine
#[cfg(feature = "collective")]
pub fn physical_memory() -> Option<u64> {
    if cfg!(target_os = "macos") {
        let out = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        return String::from_utf8_lossy(&out.stdout).trim().parse().ok();
    }
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb: u64 = info
        .lines()
        .find_map(|l| l.strip_prefix("MemTotal:"))?
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    Some(kb * 1024)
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
        if let Some((skill, rest)) = skills::typed(&args.cfg.skills, &prompt) {
            prompt = match skills::message(&args.cfg.cwd, skill, rest) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            };
        }
        let status = headless(&prompt, yolo, cmd_tx, msg_rx);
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
                let _ = cmd.send(Cmd::Send(prompt.into()));
            }
            Msg::Idle => break,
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
    status
}
