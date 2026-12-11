//! The agent: the model and the conversation, on a thread of their own.
//!
//! The thread owns everything biv needs (the mapped GGUF, the engine, the
//! chat), takes [`Cmd`]s from the interface and streams [`Msg`]s back. A turn
//! runs the model, then the tools it calls, until it answers without calling
//! any. Calls that change files or run commands ask the interface first.
//!
//! The `task` tool gives a task to a subagent: a chat of its own on the same
//! engine, which runs its own tool loop; its final answer is the result of
//! the call. Its messages reach the interface wrapped in [`Msg::Sub`].
//!
//! Subagents have roles ([`Role`]: explore, implement, verify...), each with
//! its instructions and tools. The system prompt of each role is processed
//! once and saved, and a task's chat starts from its role's.
//!
//! With [`Config::parallel`] above 1 the engine is served by biv's batch
//! scheduler ([`batch::serve`]), and the tasks called together in one turn
//! run at the same time, each on a thread of its own: the scheduler runs
//! their chats' tokens in shared passes, the weights read once for all of
//! them. Only tasks whose roles don't change files run together; the others
//! run alone.
//!
//! In pilot mode the main agent has no tools but `task` and `update_plan`:
//! it directs subagents and keeps the view of the project and of the plan.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use biv::batch::{self, BatchOptions};
use biv::chat::{ChatOptions, Event, Message, ReasoningEffort, ToolCall, TurnStats};
use biv::engine::Engine;
use biv::model::Model;
use biv::sampler::SamplerConfig;
use biv::tokenizer::Tokenizer;
use biv::transcript::Transcript;

use crate::conv::{self, Conversation, Local, Opened, Prefixes, Remote, Servers};
use crate::json::{Value, obj};
use crate::roles::Role;
use crate::session::{self, Level, Log, Source, Titled};
use crate::tools::{self, DiffLine, Env, Kind, Tool};
use crate::trace::{self, Stream, Tag};

/// What the agent is started with
#[derive(Clone)]
pub struct Config {
    /// a GGUF path or a Hugging Face cache name
    pub model: String,
    /// `model` named by the user, not vcode's default: the servers must
    /// have it too
    pub model_given: bool,
    pub cpu: bool,
    pub context: usize,
    /// of a subagent, 0 for no subagents
    pub sub_context: usize,
    /// the main agent only directs subagents
    pub pilot: bool,
    pub max_tokens: usize,
    /// tool calls answered per message, at most
    pub max_steps: usize,
    pub thinking: bool,
    pub effort: ReasoningEffort,
    pub draft: Option<usize>,
    pub lookup: usize,
    pub temperature: Option<f32>,
    pub cwd: PathBuf,
    /// subagents working at the same time at most, their passes batched; 1
    /// for one after the other, on the engine itself
    pub parallel: usize,
    /// the shell commands running, which the interface lists and can kill
    pub procs: crate::procs::Procs,
    /// where the tools run, when not here
    pub sandbox: Option<Arc<crate::sandbox::Sandbox>>,
    /// conversations on vcode servers, when in a collective
    pub remote: Servers,
    /// the model loaded here: false when every conversation is on a server
    pub local: bool,
    /// the workspace's skills
    pub skills: Arc<[crate::skills::Skill]>,
    /// how much of the sessions is kept
    pub record: Level,
    /// the session to go on with at startup: its id
    pub resume: Option<String>,
    /// `-p`: one task, without the interface
    pub headless: bool,
    /// what the command line said, which a session resumed at startup keeps
    pub given: Given,
    /// bytes of the model's state of all sessions, at most
    pub state_budget: u64,
}

/// Settings given on the command line: a session resumed at startup keeps
/// them, rather than its own
#[derive(Debug, Clone, Copy, Default)]
pub struct Given {
    pub context: bool,
    pub sub_context: bool,
    pub thinking: bool,
    pub pilot: bool,
}

/// A `!` command of the user, run
#[derive(Debug, Clone)]
pub struct ShellRun {
    pub cmd: String,
    pub ok: bool,
    pub output: String,
}

/// From the interface to the agent
pub enum Cmd {
    /// a message of the user, as it goes to the model, and as shown (a
    /// skill's `/NAME args` rather than its instructions)
    Send {
        text: String,
        shown: String,
    },
    /// output to give the model with the next message, e.g. of a `!`
    /// command (`shell`)
    Context {
        text: String,
        shell: Option<ShellRun>,
    },
    /// forget the conversation
    Clear,
    /// replace the conversation with a summary of it
    Compact,
    Thinking(bool),
    /// pilot mode on or off, in a new conversation
    Pilot(bool),
    /// tokens of context of the conversation, or of the subagents' if `sub`:
    /// the conversation goes on, processed again
    Resize {
        sub: bool,
        tokens: usize,
    },
    /// go on with the session of this id (or title)
    Resume(String),
    /// say what the session is
    Session,
    /// keep this much of the session from now on
    Record(Level),
    /// name the session
    Rename(String),
    /// go on in a fork of the session, named this or after it
    Fork(Option<String>),
    /// list the messages of the session to rewind to
    Rewinds,
    /// rewind to the message of the user of this `seq`
    Rewind(i64),
}

/// A message of the user to rewind to
#[derive(Debug, Clone)]
pub struct Point {
    /// of its event
    pub seq: i64,
    /// as shown
    pub text: String,
    /// when it was sent, ms
    pub t: u64,
    /// its files can be put back
    pub files: bool,
}

/// The user's answer to a tool call that needs approval
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    Allow,
    Deny(Option<String>),
}

/// From the agent to the interface
pub enum Msg {
    /// loading progress
    Status(String),
    Ready {
        model: String,
        backend: String,
        context: usize,
        /// of a subagent, 0 for no subagents
        sub_context: usize,
    },
    /// the contexts' sizes changed
    Resized {
        context: usize,
        sub_context: usize,
    },
    /// a turn of the model starts: its prompt is being processed
    Generating,
    PromptDone,
    Thinking(String),
    ThinkingDone,
    Answer(String),
    ToolStart {
        id: usize,
        /// None for a function that doesn't exist
        tool: Option<Tool>,
        title: String,
        diff: Option<Vec<DiffLine>>,
    },
    /// a call needs the user's approval, answered on `reply`
    Permission {
        id: usize,
        reply: Sender<Decision>,
    },
    ToolOutput {
        id: usize,
        text: String,
    },
    ToolDone {
        id: usize,
        ok: bool,
        summary: String,
    },
    /// tokens of context in use
    Context(usize),
    /// the model's turn is over
    TurnDone {
        stats: String,
        interrupted: bool,
    },
    /// the user's request is answered, or given up
    Idle,
    Info(String),
    Error(String),
    /// the model could not be loaded
    Fatal(String),
    /// a `!` command of the user is done (sent by the interface to itself)
    Shell {
        entry: usize,
        ok: bool,
        output: String,
    },
    /// a `/sandbox` command is done (sent by the interface to itself): what
    /// it says, and for `/sandbox diff` the files changed there, each with
    /// its title, its summary, and its diff (None for a binary file)
    Sandbox {
        text: String,
        error: bool,
        diffs: Vec<(String, String, Option<Vec<DiffLine>>)>,
    },
    /// a `/collective` command is done (sent by the interface to itself)
    Collective {
        text: String,
        error: bool,
    },
    /// a message of the subagent doing the task of call `task`
    Sub {
        task: usize,
        msg: Box<Msg>,
    },
    /// the pilot's view of the project, and its tasks one per line
    Plan {
        overview: String,
        tasks: String,
    },
    /// pilot mode is on or off
    Pilot(bool),
    /// a message of the user, shown again from a session
    User(String),
    /// the model's reasoning, shown again from a session: done, after `secs`
    Thought {
        text: String,
        secs: f64,
    },
    /// a `!` command, shown again from a session
    ShellRan {
        cmd: String,
        ok: bool,
        output: String,
    },
    /// a session is resumed: the transcript shown is replaced by its own,
    /// in the messages that follow
    Resumed {
        thinking: bool,
    },
    /// the session going on: its id once it has one
    Session {
        id: Option<String>,
        title: String,
        level: Level,
    },
    /// the messages of the session to rewind to, the first first
    Rewinds(Vec<Point>),
    /// rewound to a message: its text, to edit and send again
    Rewound(String),
}

/// Tasks given in one request by the pilot before stopping
const MAX_PILOT_STEPS: usize = 100;
/// Characters of a subagent's report given to the main agent at most
const MAX_REPORT: usize = 20_000;
/// Characters of a call's output kept in the session, for its transcript
const MAX_RECORDED_OUTPUT: usize = 64 * 1024;
/// Context used past which the conversation is compacted before a message,
/// and the model told to wrap up during a turn
const COMPACT_AT: f64 = 0.8;
/// Tokens of the context kept, past the room for a final answer, for the
/// summary of a compaction after it (its prompt and 2048 tokens)
const COMPACT_ROOM: usize = 2560;
/// Tokens of the template around a tool result
const RESULT_OVERHEAD: usize = 8;
/// And of a message written again, its template's around its text
const MESSAGE_OVERHEAD: usize = 16;
/// Characters of a result clipped to fit the context, below which it is
/// left out instead
const MIN_CLIPPED: usize = 400;

/// Added to tool results when the context runs low
const LOW_NOTE: &str = "(Note from the system: your context is {pct}% full. Finish soon: make only the \
calls you really need, then write your final answer. If you can't finish, say so at the start of your \
answer, then give what is done, what is left to do, and what you found that is needed to go on.)";

/// Added to tool results when the context is out of room but for the final answer
const OUT_NOTE: &str = "(Note from the system: your context is full. Don't call any more tools: they \
won't run. Write your final answer now, without calling tools. Start it by saying that you did not \
finish because your context ran out, then give what is done, what is left to do, and everything you \
found that is needed to go on.)";

/// The result of a call left out, or not run, for lack of context
const NO_ROOM: &str = "Not shown: no room left in the context.";
const NOT_RUN_FULL: &str = "Not run: your context is full. Write your final answer now, without \
calling tools.";

const COMPACT_PROMPT: &str = "Stop working on the task for now. Write a summary of our conversation so far, \
to continue from it after the conversation is cleared. Include: what I asked for, the decisions made, the \
files read and changed (with paths and what changed), commands run and their results, what is done and \
what is left to do, and anything else needed to continue. Don't call tools. Be complete but concise.";

pub fn spawn(cfg: Config, rx: Receiver<Cmd>, tx: Sender<Msg>, stop: Arc<AtomicBool>) {
    std::thread::Builder::new()
        .name("agent".into())
        .spawn(move || {
            if let Err(e) = run(cfg, rx, &tx, stop) {
                let _ = tx.send(Msg::Fatal(e));
            }
        })
        .expect("spawn the agent thread");
}

fn make_engine<'m>(model: &'m Model<'m>, cpu: bool) -> Result<Box<dyn Engine + 'm>, String> {
    if cpu {
        return Ok(Box::new(model));
    }
    #[cfg(target_os = "macos")]
    {
        biv::metal::MetalEngine::new(model, 256)
            .map(|e| Box::new(e) as Box<dyn Engine + 'm>)
            .map_err(|e| e.to_string())
    }
    #[cfg(not(target_os = "macos"))]
    {
        Ok(Box::new(model))
    }
}

/// The definitions of `tools`
fn definitions(tools: impl IntoIterator<Item = Tool>) -> Vec<String> {
    tools
        .into_iter()
        .map(|t| t.definition().to_string())
        .collect()
}

/// The options of the main conversation, from those all chats share: in
/// pilot mode or not, with subagents or not, working at the same time or not
fn main_options(
    base: &ChatOptions,
    env: &Env,
    pilot: bool,
    subagents: bool,
    parallel: bool,
) -> ChatOptions {
    let (system, tools): (String, Vec<Tool>) = if pilot {
        (
            crate::prompt::pilot(env, parallel),
            vec![Tool::Task, Tool::UpdatePlan],
        )
    } else {
        let tools = Tool::ALL
            .into_iter()
            .filter(|&t| t != Tool::UpdatePlan && (subagents || t != Tool::Task))
            .filter(|&t| t != Tool::Skill || !env.skills.is_empty())
            .collect();
        (crate::prompt::system(env, subagents, parallel), tools)
    };
    ChatOptions {
        system: Some(system),
        tools: definitions(tools),
        ..base.clone()
    }
}

/// A model loaded, and what is said of it
pub struct Loaded<'m> {
    pub engine: Box<dyn Engine + 'm>,
    /// shared: a server's conversations hold it while the model is loaded
    pub tok: Arc<Tokenizer>,
    /// as its GGUF names it
    pub name: String,
    /// tokens of its context, at most
    pub max_context: usize,
    /// its sampling settings, the temperature asked for, a new seed
    pub sampling: SamplerConfig,
}

/// A seed for a sampler, from the clock
pub fn new_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1)
}

/// The sampling settings of a model: its GGUF's, the temperature asked for,
/// a new seed
pub fn sampling_of(gguf: &biv::gguf::Gguf, temperature: Option<f32>) -> SamplerConfig {
    let sampling = &gguf.metadata.general.sampling;
    let defaults = SamplerConfig::default();
    SamplerConfig {
        temperature: temperature
            .or(sampling.temp)
            .unwrap_or(defaults.temperature),
        top_k: sampling.top_k.map(|v| v as usize).unwrap_or(defaults.top_k),
        top_p: sampling.top_p.unwrap_or(defaults.top_p),
        seed: new_seed(),
        ..defaults
    }
}

/// `f` with the model `spec` loaded, on the CPU or the GPU; the progress
/// goes to `status`
pub fn with_model<R>(
    spec: &str,
    cpu: bool,
    temperature: Option<f32>,
    status: &dyn Fn(String),
    f: impl FnOnce(Loaded<'_>) -> Result<R, String>,
) -> Result<R, String> {
    status(format!("finding {spec}"));
    let path = biv_cli::hf::resolve(spec)?;
    let file = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    status(format!("loading {file}"));
    let gguf = biv_cli::open_gguf(&path).map_err(|e| e.to_string())?;
    let tok = Tokenizer::from_gguf(&gguf).map_err(|e| e.to_string())?;
    let model = Model::load(&gguf).map_err(|e| e.to_string())?;
    let engine = make_engine(&model, cpu)?;
    let name = gguf
        .metadata
        .general
        .name
        .clone()
        .unwrap_or_else(|| "model".into());

    let sampling = sampling_of(&gguf, temperature);
    f(Loaded {
        engine,
        tok: Arc::new(tok),
        name,
        max_context: model.cfg.context_length,
        sampling,
    })
}

/// How long to wait for a vcode server to start without a model here
const SERVER_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

fn run(
    cfg: Config,
    rx: Receiver<Cmd>,
    tx: &Sender<Msg>,
    stop: Arc<AtomicBool>,
) -> Result<(), String> {
    let status = |s: String| {
        let _ = tx.send(Msg::Status(s));
    };
    if cfg.pilot && cfg.sub_context == 0 {
        return Err("pilot mode needs subagents (--sub-ctx > 0)".into());
    }
    if !cfg.local {
        // every conversation on the servers
        let remote = match cfg.remote.get() {
            Some(r) => r,
            None => {
                status(
                    "not in a collective: /collective join INVITE, or /collective found RELAY"
                        .into(),
                );
                cfg.remote.wait()
            }
        };
        status("waiting for a vcode server".into());
        let m = remote.model(&cfg.model, cfg.model_given, SERVER_WAIT)?;
        let setup = Setup {
            name: m.name,
            key: m.key,
            max_context: m.max_context,
            sampling: SamplerConfig {
                temperature: cfg.temperature.unwrap_or(m.sampling.temperature),
                seed: new_seed(),
                ..m.sampling
            },
            backend: format!("on {}", m.server),
        };
        return session(&cfg, None, None, setup, rx, tx, stop);
    }
    with_model(&cfg.model, cfg.cpu, cfg.temperature, &status, |m| {
        let setup = |backend| Setup {
            name: m.name.clone(),
            key: m.name.clone(),
            max_context: m.max_context,
            sampling: m.sampling.clone(),
            backend,
        };
        let tok: &Tokenizer = &m.tok;
        if cfg.sub_context > 0 && cfg.parallel > 1 {
            // the scheduler on this thread, the agent on another, with the handle
            batch::serve(m.engine.as_ref(), &BatchOptions::default(), |h| {
                let setup = setup(h.description());
                let local = Local {
                    engine: &h,
                    tok,
                    prefixes: prefixes(&cfg),
                };
                session(&cfg, Some(local), Some(&h), setup, rx, tx, stop)
            })
            .map_err(|e| e.to_string())?
        } else {
            let setup = setup(m.engine.description());
            let local = Local {
                engine: m.engine.as_ref(),
                tok,
                prefixes: prefixes(&cfg),
            };
            session(&cfg, Some(local), None, setup, rx, tx, stop)
        }
    })
}

/// The system prompts' state, kept on disk too at the level full
fn prefixes(cfg: &Config) -> Prefixes {
    match cfg.record {
        Level::Full => Prefixes::on_disk(crate::state::prefixes_dir()),
        _ => Prefixes::default(),
    }
}

/// What the session needs of the model, wherever it runs
struct Setup {
    /// of the model
    name: String,
    /// the model, as the servers are asked for it
    key: String,
    /// tokens of the model's context, at most
    max_context: usize,
    sampling: SamplerConfig,
    /// where it runs, as shown
    backend: String,
}

/// The agent until the interface is gone, its conversations on the engine
/// here (`local`) or on the servers (`cfg.remote`). `shared` is the engine
/// here when subagents can work on it at the same time.
fn session<'m>(
    cfg: &Config,
    local: Option<Local<'m>>,
    shared: Option<&'m (dyn Engine + Sync)>,
    setup: Setup,
    rx: Receiver<Cmd>,
    tx: &Sender<Msg>,
    stop: Arc<AtomicBool>,
) -> Result<(), String> {
    let subagents = cfg.sub_context > 0;
    // subagents may work at the same time, here or on servers
    let parallel = shared.is_some() || (subagents && cfg.remote.get().is_some());
    let base = ChatOptions {
        system: None,
        thinking: cfg.thinking,
        effort: cfg.effort,
        max_tokens: cfg.max_tokens,
        context: cfg.context.min(setup.max_context),
        draft: cfg.draft,
        lookup: cfg.lookup,
        tools: Vec::new(),
        ..Default::default()
    };
    let sub_base = subagents.then(|| ChatOptions {
        context: cfg.sub_context.min(setup.max_context),
        ..base.clone()
    });
    let env = Env {
        cwd: cfg
            .sandbox
            .as_ref()
            .map_or_else(|| cfg.cwd.clone(), |s| s.root.clone()),
        stop: stop.clone(),
        procs: cfg.procs.clone(),
        owner: "agent".into(),
        sandbox: cfg.sandbox.clone(),
        skills: cfg.skills.clone(),
    };
    let opts = main_options(&base, &env, cfg.pilot, subagents, parallel);
    let context = opts.context;
    let sub_context = sub_base.as_ref().map_or(0, |o| o.context);
    let _ = tx.send(Msg::Ready {
        model: setup.name.clone(),
        backend: setup.backend.clone(),
        context,
        sub_context,
    });

    // the system prompt and the tools, processed once for every conversation
    let _ = tx.send(Msg::Status("reading the system prompt".into()));
    let t = Instant::now();
    let servers = cfg.remote.get();
    let (chat, opened) = open(
        local.as_ref(),
        servers.as_deref(),
        &setup.key,
        opts,
        setup.sampling.clone(),
    )?;
    let _ = tx.send(Msg::Context(chat.n_past()));
    let _ = tx.send(Msg::Status(String::new()));
    let _ = tx.send(Msg::Info(match opened.read {
        Some(r) => format!(
            "system prompt: {} tokens, read back in {:.2}s",
            chat.n_system(),
            r.as_secs_f64()
        ),
        None => format!(
            "system prompt: {} tokens in {:.1}s",
            chat.n_system(),
            t.elapsed().as_secs_f64()
        ),
    }));
    if shared.is_some() {
        let _ = tx.send(Msg::Info(format!(
            "subagents: up to {} at a time here, in batched passes",
            cfg.parallel
        )));
    }
    let _ = tx.send(Msg::Pilot(cfg.pilot));

    let source = if cfg.headless {
        Source::Headless
    } else {
        Source::Interactive
    };
    let log = Log::new(Default::default(), cfg.cwd.clone(), source, cfg.record);
    // the forks of rewinds left at the last exit
    log.lock().store().sweep(&cfg.cwd);
    let _ = tx.send(Msg::Session {
        id: None,
        title: String::new(),
        level: cfg.record,
    });
    let vocab = local.as_ref().map(|l| vocab_id(l.tok));
    let mut agent = Agent {
        chat,
        pilot: cfg.pilot,
        base,
        subagents,
        max_context: setup.max_context,
        max_steps: cfg.max_steps,
        carry: Vec::new(),
        model_spec: cfg.model.clone(),
        model_name: setup.name.clone(),
        backend: setup.backend.clone(),
        vocab,
        state: None,
        state_budget: cfg.state_budget,
        state_failed: false,
        segment: 0,
        shadow: Some(match &cfg.sandbox {
            Some(s) => crate::shadow::Shadow::there(s.clone()),
            None => crate::shadow::Shadow::here(
                session::Store::default().shadow(&cfg.cwd),
                cfg.cwd.clone(),
            ),
        }),
        worker: Worker {
            local,
            remote: cfg.remote.clone(),
            model: setup.key,
            shared,
            parallel: cfg.parallel.max(1),
            sampling: setup.sampling,
            tx: tx.clone(),
            env,
            stop,
            ids: Arc::new(AtomicUsize::new(0)),
            sub_base,
            task: None,
            plan: None,
            pilot: cfg.pilot,
            plan_fresh: false,
            seen: Vec::new(),
            trace: Tag::new(0),
            log,
        },
    };
    if let Some(id) = &cfg.resume {
        agent.resume(id, cfg.given);
    }
    let _ = tx.send(Msg::Idle);
    for cmd in rx {
        match cmd {
            Cmd::Send { text, shown } => {
                agent.worker.stop.store(false, Ordering::SeqCst);
                if agent.room() > Room::Plenty {
                    agent
                        .worker
                        .info("context almost full, compacting the conversation".into());
                    agent.compact();
                }
                agent.request(text, shown);
                let _ = tx.send(Msg::Idle);
                if !cfg.headless {
                    agent.name_session();
                }
            }
            Cmd::Context { text, shell } => agent.add_carry(text, shell, false),
            Cmd::Clear => {
                agent.leave_server();
                agent.clear();
                agent.carry.clear();
                agent.new_session();
                let _ = tx.send(Msg::Idle);
            }
            Cmd::Compact => {
                agent.worker.stop.store(false, Ordering::SeqCst);
                agent.compact();
                let _ = tx.send(Msg::Idle);
            }
            Cmd::Thinking(on) => {
                agent.think(on);
                agent.setting("thinking", on.into());
            }
            Cmd::Pilot(on) => {
                agent.worker.stop.store(false, Ordering::SeqCst);
                agent.leave_server();
                agent.switch(on);
                agent.new_session();
                let _ = tx.send(Msg::Pilot(agent.pilot));
                let _ = tx.send(Msg::Idle);
            }
            Cmd::Resize { sub, tokens } => {
                // it may compact the conversation first
                agent.worker.stop.store(false, Ordering::SeqCst);
                agent.resize(sub, tokens);
                let _ = tx.send(Msg::Idle);
            }
            Cmd::Resume(id) => {
                agent.worker.stop.store(false, Ordering::SeqCst);
                agent.resume(&id, Given::default());
                let _ = tx.send(Msg::Idle);
            }
            Cmd::Session => {
                let log = agent.worker.log.lock();
                let mut s = log.describe();
                let root = log.store().root.clone();
                drop(log);
                s.push_str(&format!(
                    "\nthe model's state of all sessions: {} of {} at most (--state-budget)",
                    session::bytes(crate::state::total(&root, &crate::state::prefixes_dir())),
                    session::bytes(agent.state_budget)
                ));
                agent.worker.send(Msg::Info(s));
            }
            Cmd::Record(level) => agent.record_level(level),
            Cmd::Rename(title) => agent.rename(&title),
            Cmd::Fork(title) => agent.fork(title),
            Cmd::Rewinds => agent.rewinds(),
            Cmd::Rewind(seq) => {
                agent.worker.stop.store(false, Ordering::SeqCst);
                agent.rewind(seq);
                let _ = tx.send(Msg::Idle);
            }
        }
    }
    Ok(())
}

/// A conversation with `opts`: here if there is a model here, on a server
/// running `model` otherwise
fn open<'m>(
    local: Option<&Local<'m>>,
    remote: Option<&dyn Remote>,
    model: &str,
    opts: ChatOptions,
    sampling: SamplerConfig,
) -> Result<(Box<dyn Conversation + 'm>, Opened), String> {
    match (local, remote) {
        (Some(l), _) => l
            .open(opts, sampling)
            .map(|(c, o)| (Box::new(c) as Box<dyn Conversation + 'm>, o))
            .map_err(|e| e.to_string()),
        (None, Some(r)) => r
            .open(model, opts, sampling, None)
            .map(|(c, o)| (c as Box<dyn Conversation + 'm>, o)),
        (None, None) => Err("no model here, and no vcode server".into()),
    }
}

/// Where a task's subagent works
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    Here,
    /// on a server, or here if none can take it
    Server,
}

/// The main conversation
struct Agent<'m> {
    chat: Box<dyn Conversation + 'm>,
    pilot: bool,
    /// the options all chats share
    base: ChatOptions,
    subagents: bool,
    /// tokens of the model's context, at most
    max_context: usize,
    /// tool calls answered per message, at most
    max_steps: usize,
    /// text to put before the next message: a summary, command outputs
    carry: Vec<String>,
    /// the model, as `-m` names it, and as its GGUF does
    model_spec: String,
    model_name: String,
    /// where it runs, as shown
    backend: String,
    /// its vocabulary, when it runs here: the sessions whose tokens it reads
    vocab: Option<String>,
    /// the model's state of the conversation, as written to its session
    state: Option<crate::state::Written>,
    /// bytes of the state of all sessions, at most
    state_budget: u64,
    /// writing the state failed: not tried again in this session
    state_failed: bool,
    /// the conversation's segment: compactions so far in the session
    segment: usize,
    /// the files' snapshots, None once they can't be taken
    shadow: Option<crate::shadow::Shadow>,
    worker: Worker<'m>,
}

/// What runs turns and tools, for the main conversation and the subagents
struct Worker<'m> {
    /// where the conversations are made here, None without a model here
    local: Option<Local<'m>>,
    /// and on servers
    remote: Servers,
    /// the model's name: the servers must run the same
    model: String,
    /// the same engine, for subagents working at the same time on threads of
    /// their own; None when they work one after the other
    shared: Option<&'m (dyn Engine + Sync)>,
    /// subagents working at the same time at most
    parallel: usize,
    /// what the conversation's sampler was made with, for the subagents'
    sampling: SamplerConfig,
    tx: Sender<Msg>,
    env: Env,
    stop: Arc<AtomicBool>,
    /// ids of the tool calls, the subagents' included
    ids: Arc<AtomicUsize>,
    /// the subagents' options but their system prompt and tools, None
    /// without subagents, and in a subagent
    sub_base: Option<ChatOptions>,
    /// in a subagent, the call of its task: its messages are tagged with it
    task: Option<usize>,
    /// the pilot's overview and tasks
    plan: Option<(String, String)>,
    /// the main agent is the pilot: its task results get reminders
    pilot: bool,
    /// update_plan was called since the last task ended
    plan_fresh: bool,
    /// the read calls of the current conversation since its last edit or
    /// command, to catch the model repeating itself
    seen: Vec<String>,
    /// the agent's number and its prompts so far, in the trace
    trace: Tag,
    /// the session, which the subagents' calls are recorded in too
    log: Log,
}

/// What a subagent's [`Worker`] is made of, but the engine and the
/// tokenizer: sent to the thread of its task
struct Seed {
    remote: Servers,
    model: String,
    tx: Sender<Msg>,
    env: Env,
    ids: Arc<AtomicUsize>,
    sampling: SamplerConfig,
    task: usize,
    /// the subagent's number in the trace
    agent: usize,
    log: Log,
}

/// A task given, and shown: what the subagent works on
struct Started {
    /// of the call
    id: usize,
    role: Role,
    prompt: String,
    start: Instant,
    /// the subagent's number in the trace
    agent: usize,
}

/// The result of a call not run because the user interrupted
const NOT_RUN: &str = "Not run: interrupted by the user.";

/// The result of a read call made again with nothing changed since
const REPEATED: &str = "You already made this exact call, and nothing changed since: its result is \
the same as before. Don't repeat calls. Use what you have; if it is enough, write your answer.";

enum Input {
    User(String),
    Tools(Vec<String>),
}

/// How a conversation's tool loop ended
enum End {
    /// with this answer, without tool calls
    Answered(String),
    /// by the user, with the results of the calls of the last turn if any
    Stopped(Option<Vec<String>>),
    Failed(String),
    /// after too many calls, with the text of the last turn
    TooManySteps(String),
    /// with this answer, without tool calls, but the work may not be done:
    /// the context ran low or out first, or the answer was cut short
    Unfinished(String, Cut),
}

/// Why an answer may not be the end of the work
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cut {
    /// the model was told its context was running low, and wrapped up
    Low,
    /// the context ran out: the model was told to stop and answer, or it
    /// couldn't go on at all
    Out,
    /// the answer stopped at the length limit, or at the end of the context
    Truncated,
}

/// How much of a conversation's context is left
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Room {
    Plenty,
    /// time to wrap up
    Low,
    /// only enough for a final answer
    Out,
}

/// Tokens of a chat's context kept for a final answer, and a compaction
/// after it: an answer at its longest, unless that is more than an eighth
/// of the context
fn reserve(opts: &ChatOptions) -> usize {
    opts.max_tokens.min(opts.context / 8) + COMPACT_ROOM
}

/// The room left in a context of `context` tokens, `n_past` of them used,
/// once `incoming` more are given: out with less than the `reserve` left;
/// low past [`COMPACT_AT`], or with less than an eighth of the context left
/// past the reserve, a few calls' worth
fn room(n_past: usize, incoming: usize, context: usize, reserve: usize) -> Room {
    let after = n_past + incoming;
    let left = context.saturating_sub(after);
    if left < reserve {
        Room::Out
    } else if after as f64 > COMPACT_AT * context as f64 || left < reserve + context / 8 {
        Room::Low
    } else {
        Room::Plenty
    }
}

/// `results` cut to about `budget` tokens of `tokens` in all, each in
/// proportion to its size, its middle left out; a long result that would
/// keep too little is left out entirely
fn squeeze(results: &mut [String], tokens: usize, budget: usize) {
    if tokens <= budget {
        return;
    }
    for r in results.iter_mut() {
        let keep = r.len() * budget / tokens;
        // a short result is kept whole: it takes next to nothing
        if r.len() > keep.max(MIN_CLIPPED) {
            *r = if keep < MIN_CLIPPED {
                NO_ROOM.to_string()
            } else {
                tools::middle_out(r, keep)
            };
        }
    }
}

impl<'m> Worker<'m> {
    /// `m`, tagged as the subagent's while it works
    fn tagged(task: Option<usize>, m: Msg) -> Msg {
        match task {
            Some(task) => Msg::Sub {
                task,
                msg: Box::new(m),
            },
            None => m,
        }
    }

    fn send(&self, m: Msg) {
        // what the main agent says goes into the session
        if self.task.is_none() {
            match &m {
                Msg::Info(s) => self.record(obj([("type", "info".into()), ("text", s.into())])),
                Msg::Error(s) => self.record(obj([("type", "error".into()), ("text", s.into())])),
                _ => {}
            }
        }
        let _ = self.tx.send(Self::tagged(self.task, m));
    }

    /// Record `ev` in the session: a subagent's under its task
    fn record(&self, ev: Value) {
        self.log.record(match self.task {
            Some(task) => obj([
                ("type", "task".into()),
                ("call", task.into()),
                ("event", ev),
            ]),
            None => ev,
        });
    }

    /// A call starts: shown, and recorded
    fn tool_start(
        &self,
        id: usize,
        tool: Option<Tool>,
        title: String,
        diff: Option<Vec<DiffLine>>,
    ) {
        self.record(
            obj([
                ("type", "call".into()),
                ("id", id.into()),
                ("tool", tool.map(Tool::name).into()),
                ("title", title.as_str().into()),
            ])
            .with("diff", diff.as_deref().map(session::diff_json)),
        );
        self.send(Msg::ToolStart {
            id,
            tool,
            title,
            diff,
        });
    }

    /// A call is done: shown, and recorded with what it showed of its output
    fn tool_done(&self, id: usize, ok: bool, summary: String, output: &str) {
        self.record(
            obj([
                ("type", "done".into()),
                ("id", id.into()),
                ("ok", ok.into()),
                ("summary", summary.as_str().into()),
            ])
            .with(
                "output",
                (!output.is_empty()).then(|| tools::clip(output, MAX_RECORDED_OUTPUT)),
            ),
        );
        self.send(Msg::ToolDone { id, ok, summary });
    }

    fn info(&self, s: String) {
        self.send(Msg::Info(s));
    }

    fn stopped(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }

    /// One turn of the model in `chat`, streamed to the interface: its stats
    /// and the text of its answer
    fn generate(
        &mut self,
        chat: &mut dyn Conversation,
        input: Input,
    ) -> Result<(TurnStats, String), conv::Error> {
        self.send(Msg::Generating);
        self.trace.prompt += 1;
        let tag = self.trace;
        match &input {
            Input::User(text) => trace::event(tag, "prompt", text),
            Input::Tools(results) => trace::event(
                tag,
                &format!("prompt: the results of {} call(s)", results.len()),
                "",
            ),
        }
        if self.task.is_none()
            && let Input::Tools(results) = &input
        {
            let texts: Vec<Value> = results.iter().map(|r| r.as_str().into()).collect();
            self.record(obj([("type", "results".into()), ("texts", texts.into())]));
        }
        let tx = self.tx.clone();
        let task = self.task;
        let stop = self.stop.clone();
        let t0 = Instant::now();
        let mut t1 = None;
        let mut answer = String::new();
        // the reasoning, and how long it took, for the session
        let mut thinking = String::new();
        let mut thought: Option<(Instant, Option<Instant>)> = None;
        let mut on_event = |ev: Event<'_>| {
            let m = match ev {
                Event::PromptDone => {
                    t1 = Some(Instant::now());
                    Msg::PromptDone
                }
                Event::Thinking(t) => {
                    trace::token(tag, Stream::Thinking, t);
                    if task.is_none() {
                        thinking.push_str(t);
                        thought.get_or_insert((Instant::now(), None));
                    }
                    Msg::Thinking(t.to_string())
                }
                Event::ThinkingDone => {
                    if let Some((_, end)) = &mut thought {
                        *end = Some(Instant::now());
                    }
                    Msg::ThinkingDone
                }
                Event::Answer(t) => {
                    trace::token(tag, Stream::Answer, t);
                    answer.push_str(t);
                    Msg::Answer(t.to_string())
                }
                // handled once the turn is over
                Event::ToolCall(_) => return,
            };
            let _ = tx.send(Self::tagged(task, m));
        };
        let should_stop = || stop.load(Ordering::SeqCst);
        let given = match &input {
            Input::User(text) => conv::Input::User(text),
            Input::Tools(results) => conv::Input::Tools(results),
        };
        let result = chat.turn(given, &mut on_event, &should_stop);
        if self.task.is_none() {
            self.send(Msg::Context(chat.n_past()));
        }
        let stats = result.inspect_err(|e| trace::event(tag, "turn failed", &e.to_string()))?;
        let t1 = t1.unwrap_or(t0);
        let rate = |n: usize, s: f64| n as f64 / s.max(1e-6);
        let prompt_s = (t1 - t0).as_secs_f64();
        let gen_s = t1.elapsed().as_secs_f64();
        let summary = format!(
            "prompt {} tok {:.0} tok/s · answer {} tok {:.1} tok/s{}",
            stats.prompt_tokens,
            rate(stats.prompt_tokens, prompt_s),
            stats.gen_tokens,
            rate(stats.gen_tokens, gen_s),
            if stats.truncated && !self.stopped() {
                " · truncated"
            } else {
                ""
            }
        );
        if trace::enabled() {
            let what = format!(
                "turn done{}: {} call(s)",
                if self.stopped() { ", interrupted" } else { "" },
                stats.tool_calls.len()
            );
            trace::event(tag, &what, &summary);
            for c in &stats.tool_calls {
                trace::event(
                    tag,
                    &format!("call {}", c.name),
                    &trace::arguments(&c.arguments),
                );
            }
        }
        if self.task.is_none() {
            let calls: Vec<Value> = stats
                .tool_calls
                .iter()
                .map(|c| {
                    let args = c
                        .arguments
                        .iter()
                        .map(|(k, v)| (k.clone(), v.as_str().into()))
                        .collect();
                    obj([("name", c.name.as_str().into()), ("args", Value::Obj(args))])
                })
                .collect();
            let thought_ms = thought
                .map(|(a, b)| b.unwrap_or_else(Instant::now).duration_since(a).as_millis() as u64);
            self.record(
                obj([("type", "answer".into())])
                    .with("thinking", (!thinking.is_empty()).then_some(thinking))
                    .with("thought_ms", thought_ms)
                    .with("text", (!answer.is_empty()).then_some(answer.as_str()))
                    .with("calls", (!calls.is_empty()).then_some(calls))
                    .with("stats", Some(summary.as_str()))
                    .with("interrupted", Some(self.stopped())),
            );
        }
        self.send(Msg::TurnDone {
            stats: summary,
            interrupted: self.stopped(),
        });
        Ok((stats, answer))
    }

    /// A message to the model of `chat`, then as many tool calls as it takes,
    /// `max_steps` at most: how it ended, and the number of calls. As the
    /// context fills up the model is told to wrap up, then to stop and
    /// answer; an answer given then says the work may not be done.
    fn converse(
        &mut self,
        chat: &mut dyn Conversation,
        text: String,
        max_steps: usize,
    ) -> (End, usize) {
        let mut input = Input::User(text);
        let mut steps = 0;
        // the least room the model was told of
        let mut told = Room::Plenty;
        // calls refused for lack of room, once; results left out, once
        let (mut refused, mut left_out) = (false, false);
        // the text of the last turn
        let mut last = String::new();
        loop {
            let results = match &input {
                Input::Tools(r) => Some(r.len()),
                Input::User(_) => None,
            };
            let (stats, answer) = match self.generate(chat, input) {
                Ok(s) => s,
                // the results didn't fit after all: the model is told so instead
                Err(conv::Error::ContextFull) if results.is_some() && !left_out => {
                    let n = results.unwrap_or(1).max(1);
                    trace::event(self.trace, "context full: results left out", "");
                    left_out = true;
                    told = Room::Out;
                    let mut r = vec![NO_ROOM.to_string(); n];
                    r[n - 1] = format!("{NO_ROOM}\n\n{OUT_NOTE}");
                    input = Input::Tools(r);
                    continue;
                }
                // not even room to say so
                Err(conv::Error::ContextFull) if results.is_some() => {
                    return (End::Unfinished(last, Cut::Out), steps);
                }
                Err(e) => return (End::Failed(e.to_string()), steps),
            };
            if self.stopped() {
                return (End::Stopped(None), steps);
            }
            if stats.tool_calls.is_empty() {
                let end = match (told, stats.truncated) {
                    (Room::Out, _) => End::Unfinished(answer, Cut::Out),
                    (_, true) => End::Unfinished(answer, Cut::Truncated),
                    (Room::Low, false) => End::Unfinished(answer, Cut::Low),
                    (Room::Plenty, false) => End::Answered(answer),
                };
                return (end, steps);
            }
            if told == Room::Out {
                // told not to call tools: refused once, then stopped
                if refused || left_out {
                    return (End::Unfinished(answer, Cut::Out), steps);
                }
                refused = true;
                trace::event(self.trace, "context full: calls refused", "");
                input = Input::Tools(vec![NOT_RUN_FULL.to_string(); stats.tool_calls.len()]);
                last = answer;
                continue;
            }
            if steps >= max_steps {
                return (End::TooManySteps(answer), steps);
            }
            steps += stats.tool_calls.len();
            let results = self.answer(&stats.tool_calls);
            if self.stopped() {
                return (End::Stopped(Some(results)), steps);
            }
            let (results, room) = self.fit(chat, results);
            if room > told {
                self.info(match room {
                    Room::Out => "context full: told to stop and answer".into(),
                    _ => "context almost full: told to wrap up".into(),
                });
                told = room;
            }
            input = Input::Tools(results);
            last = answer;
        }
    }

    /// The results of the last calls as given to the model of `chat`, and
    /// the room left once they are: a note added when the context runs low;
    /// when it runs out, the results cut to leave room for a final answer,
    /// and the model told to give it
    fn fit(&self, chat: &mut dyn Conversation, mut results: Vec<String>) -> (Vec<String>, Room) {
        let (n_past, context) = (chat.n_past(), chat.opts().context);
        let reserve = reserve(chat.opts());
        let texts: Vec<&str> = results.iter().map(String::as_str).collect();
        let tokens: usize = chat
            .count(&texts)
            .into_iter()
            .map(|n| n + RESULT_OVERHEAD)
            .sum();
        let room = room(n_past, tokens, context, reserve);
        let note = match room {
            Room::Plenty => return (results, room),
            Room::Low => {
                let pct = ((n_past + tokens) * 100 / context.max(1)).min(99);
                LOW_NOTE.replace("{pct}", &pct.to_string())
            }
            Room::Out => {
                let note = chat.count(&[OUT_NOTE])[0] + RESULT_OVERHEAD;
                let budget = context.saturating_sub(n_past + reserve + note);
                squeeze(&mut results, tokens, budget);
                OUT_NOTE.to_string()
            }
        };
        trace::event(
            self.trace,
            &format!("context {room:?}: {n_past} + {tokens} of {context} tokens, {reserve} kept"),
            "",
        );
        if let Some(r) = results.last_mut() {
            r.push_str("\n\n");
            r.push_str(&note);
        }
        (results, room)
    }

    /// The results of a turn's calls, in their order. Tasks called one after
    /// the other whose roles don't change files are given together, and their
    /// subagents work at the same time.
    fn answer(&mut self, calls: &[ToolCall]) -> Vec<String> {
        let mut results = Vec::with_capacity(calls.len());
        let mut rest = calls;
        while !rest.is_empty() {
            if self.stopped() {
                results.extend(rest.iter().map(|_| NOT_RUN.to_string()));
                break;
            }
            let n = self.together(rest);
            if n > 0 {
                results.extend(self.delegate(&rest[..n]));
            } else {
                results.push(self.call(&rest[0]));
            }
            rest = &rest[n.max(1)..];
        }
        results
    }

    /// How many of the first `calls` are tasks to give together: 0 if the
    /// first isn't a task for a subagent, 1 if it is one to give alone
    fn together(&self, calls: &[ToolCall]) -> usize {
        let is_task = |c: &ToolCall| Tool::from_name(&c.name) == Some(Tool::Task);
        if self.sub_base.is_none() || !is_task(&calls[0]) {
            return 0;
        }
        // here, and on the servers that have room
        let servers = self.remote.get().map_or(0, |r| r.free(&self.model));
        let room = self.here() + servers;
        if room <= 1 {
            return 1;
        }
        let reads_only = |c: &ToolCall| {
            is_task(c) && tools::task_request(c).is_ok_and(|(role, ..)| !role.changes_files())
        };
        calls
            .iter()
            .take(room)
            .take_while(|c| reads_only(c))
            .count()
            .max(1)
    }

    /// Subagents that can work here at the same time
    fn here(&self) -> usize {
        match (&self.local, self.shared) {
            (None, _) => 0,
            (Some(_), Some(_)) => self.parallel,
            (Some(_), None) => 1,
        }
    }

    fn next_id(&self) -> usize {
        self.ids.fetch_add(1, Ordering::Relaxed)
    }

    /// Run a call, after asking the user if it needs to: the result for the model
    fn call(&mut self, call: &ToolCall) -> String {
        let tool = Tool::from_name(&call.name);
        if tool == Some(Tool::UpdatePlan) && self.task.is_none() {
            trace::event(self.trace, "run update_plan", "");
            return match tools::plan_request(call) {
                Ok((overview, tasks)) => {
                    self.plan_fresh = true;
                    self.record(obj([
                        ("type", "plan".into()),
                        ("overview", overview.as_str().into()),
                        ("tasks", tasks.as_str().into()),
                    ]));
                    self.send(Msg::Plan {
                        overview: overview.clone(),
                        tasks: tasks.clone(),
                    });
                    self.plan = Some((overview, tasks));
                    "Plan recorded.".into()
                }
                Err(e) => format!("Error: {e}"),
            };
        }
        // the same read again, with no edit nor command since, is the model looping
        let key = format!("{}{:?}", call.name, call.arguments);
        match tool.map(Tool::kind) {
            Some(Kind::Read) if self.seen.contains(&key) => {
                trace::event(self.trace, &format!("repeated {}: not run", call.name), "");
                return REPEATED.into();
            }
            Some(Kind::Read) => self.seen.push(key),
            Some(Kind::Edit | Kind::Exec) => self.seen.clear(),
            _ => {}
        }
        let id = self.next_id();
        let plan = match self.env.plan(call) {
            Ok(p) => p,
            Err(e) => {
                trace::event(
                    self.trace,
                    &format!("result #{id} {}: error", call.name),
                    &e,
                );
                self.tool_start(id, tool, describe(call), None);
                self.tool_done(id, false, tools::clip(&e, 200), "");
                return format!("Error: {e}");
            }
        };
        trace::event(
            self.trace,
            &format!("run #{id} {}: {}", plan.tool.name(), plan.title),
            "",
        );
        self.tool_start(id, Some(plan.tool), plan.title.clone(), plan.diff.clone());
        if matches!(plan.tool.kind(), Kind::Edit | Kind::Exec) {
            let (reply, answer) = channel();
            self.send(Msg::Permission { id, reply });
            let decision = answer.recv().unwrap_or(Decision::Deny(None));
            trace::event(self.trace, &format!("permission #{id}: {decision:?}"), "");
            match decision {
                Decision::Allow => {}
                Decision::Deny(why) => {
                    self.tool_done(id, false, "denied".into(), "");
                    return match why {
                        Some(w) => format!("The user denied this call and said: {w}"),
                        None => "The user denied this call. Don't retry it; ask the user how to proceed if you need to.".into(),
                    };
                }
            }
        }
        let tx = self.tx.clone();
        let task = self.task;
        // what it shows, for the session
        let mut shown = String::new();
        let out = self.env.run(plan, &mut |text| {
            if shown.len() < MAX_RECORDED_OUTPUT {
                shown.push_str(text);
            }
            let m = Msg::ToolOutput {
                id,
                text: text.to_string(),
            };
            let _ = tx.send(Self::tagged(task, m));
        });
        trace::event(
            self.trace,
            &format!(
                "result #{id} {}: {}",
                if out.ok { "ok" } else { "failed" },
                out.summary
            ),
            &out.text,
        );
        self.tool_done(id, out.ok, out.summary, &shown);
        out.text
    }

    /// Calls of `task`, each done by a subagent of its role, at the same time
    /// when there are several: their reports are the results
    fn delegate(&mut self, calls: &[ToolCall]) -> Vec<String> {
        let mut results: Vec<Option<String>> = vec![None; calls.len()];
        let mut ready = Vec::new();
        let mut any = false;
        for (i, call) in calls.iter().enumerate() {
            let task = match self.start_task(call) {
                Ok(t) => t,
                Err(result) => {
                    results[i] = Some(result);
                    continue;
                }
            };
            any = true;
            ready.push((i, task));
        }
        let ends = self.run_tasks(&ready);
        let mut implemented = false;
        for ((i, task), (end, steps)) in ready.iter().zip(ends) {
            let (ok, text) = self.finish_task(task, end, steps);
            implemented |= ok && task.role == Role::Implement;
            results[*i] = Some(text);
        }
        // the subagents may have changed what the agent read
        if any {
            self.seen.clear();
        }
        let mut results: Vec<String> = results.into_iter().map(Option::unwrap_or_default).collect();
        if self.pilot
            && any
            && let Some(last) = results.last_mut()
        {
            *last = self.remind(std::mem::take(last), implemented);
        }
        results
    }

    /// A call of `task` shown, and read: the task, or the result of the call
    /// when it is not one
    fn start_task(&mut self, call: &ToolCall) -> Result<Started, String> {
        let id = self.next_id();
        let (role, description, prompt) = match tools::task_request(call) {
            Ok(r) => r,
            Err(e) => {
                trace::event(self.trace, &format!("task #{id}: error"), &e);
                self.tool_start(id, Some(Tool::Task), describe(call), None);
                self.tool_done(id, false, e.clone(), "");
                return Err(format!("Error: {e}"));
            }
        };
        let agent = trace::next_agent();
        trace::event(
            self.trace,
            &format!(
                "task #{id} to agent {agent} ({}): {description}",
                role.name()
            ),
            &prompt,
        );
        self.tool_start(
            id,
            Some(Tool::Task),
            format!("{} {description}", role.label()),
            None,
        );
        Ok(Started {
            id,
            role,
            prompt,
            start: Instant::now(),
            agent,
        })
    }

    /// The options of a chat of `role`'s subagents
    fn task_options(&self, role: Role) -> Result<ChatOptions, String> {
        let base = self.sub_base.clone().ok_or("no subagents")?;
        Ok(ChatOptions {
            system: Some(crate::prompt::subagent(&self.env, role)),
            tools: definitions(
                role.tools()
                    .into_iter()
                    .chain((!self.env.skills.is_empty()).then_some(Tool::Skill)),
            ),
            ..base
        })
    }

    /// What the worker of the subagent doing `task` is made of
    fn seed(&self, task: &Started) -> Seed {
        let (agent, task, role) = (task.agent, task.id, task.role);
        Seed {
            remote: self.remote.clone(),
            model: self.model.clone(),
            tx: self.tx.clone(),
            env: Env {
                cwd: self.env.cwd.clone(),
                stop: self.stop.clone(),
                procs: self.env.procs.clone(),
                owner: format!("{} #{task}", role.name()),
                sandbox: self.env.sandbox.clone(),
                skills: self.env.skills.clone(),
            },
            ids: self.ids.clone(),
            sampling: SamplerConfig {
                // each subagent samples on its own
                seed: self.sampling.seed ^ (task as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15),
                ..self.sampling.clone()
            },
            task,
            agent,
            log: self.log.clone(),
        }
    }

    /// The tasks done, each on a chat of its own from its role's prefix: on
    /// threads of their own when there are several and the engine is shared,
    /// one after the other otherwise
    fn run_tasks(&self, tasks: &[(usize, Started)]) -> Vec<(End, usize)> {
        // here as long as there is room, on the servers after that
        let here = self.here();
        let mut jobs: Vec<_> = tasks
            .iter()
            .enumerate()
            .map(|(i, (_, t))| {
                let opts = self
                    .task_options(t.role)
                    .expect("tasks only with subagents");
                let place = if i < here { Place::Here } else { Place::Server };
                (self.seed(t), opts, t, place)
            })
            .collect();
        if jobs.len() == 1 {
            let (seed, opts, t, place) = jobs.pop().expect("one job");
            return vec![Worker::of_task(self.local.clone(), seed).work(place, opts, t)];
        }
        let n = jobs.len();
        let shared = self.shared;
        let tok = self.local.as_ref().map(|l| l.tok);
        let prefixes = self.local.as_ref().map(|l| l.prefixes.clone());
        std::thread::scope(|s| {
            let mut inline = Vec::new();
            let mut threads = Vec::new();
            for (k, (seed, opts, t, place)) in jobs.into_iter().enumerate() {
                // the engine here can't be shared: on this thread
                if place == Place::Here && shared.is_none() {
                    inline.push((k, seed, opts, t));
                    continue;
                }
                let prefixes = prefixes.clone();
                let thread = std::thread::Builder::new()
                    .name(format!("task {}", t.id))
                    .spawn_scoped(s, move || {
                        let local = match (shared, tok, prefixes) {
                            (Some(engine), Some(tok), Some(prefixes)) => Some(Local {
                                engine,
                                tok,
                                prefixes,
                            }),
                            _ => None,
                        };
                        Worker::of_task(local, seed).work(place, opts, t)
                    });
                threads.push((k, thread));
            }
            let mut ends: Vec<Option<(End, usize)>> = (0..n).map(|_| None).collect();
            for (k, seed, opts, t) in inline {
                ends[k] =
                    Some(Worker::of_task(self.local.clone(), seed).work(Place::Here, opts, t));
            }
            for (k, t) in threads {
                ends[k] = Some(match t.map(|t| t.join()) {
                    Ok(Ok(r)) => r,
                    Ok(Err(_)) => (End::Failed("the subagent crashed".into()), 0),
                    Err(e) => (End::Failed(format!("no thread for the subagent: {e}")), 0),
                });
            }
            ends.into_iter()
                .map(|e| e.unwrap_or((End::Failed("not run".into()), 0)))
                .collect()
        })
    }

    /// The task's end shown, and its report: whether it succeeded, and the
    /// result of its call
    fn finish_task(&self, task: &Started, end: End, steps: usize) -> (bool, String) {
        let took = format!(
            "{steps} tool call{} · {:.0}s",
            if steps == 1 { "" } else { "s" },
            task.start.elapsed().as_secs_f64()
        );
        let (ok, summary, text) = match end {
            End::Answered(a) if !a.trim().is_empty() => {
                (true, took, tools::clip(a.trim(), MAX_REPORT))
            }
            End::Answered(_) => (
                false,
                format!("no report · {took}"),
                "The subagent finished without a report.".into(),
            ),
            End::Stopped(_) => (
                false,
                format!("interrupted · {took}"),
                "The subagent was interrupted by the user.".into(),
            ),
            End::Failed(e) => (
                false,
                format!("failed: {e}"),
                format!("The subagent failed: {e}"),
            ),
            End::TooManySteps(a) => (
                false,
                format!("stopped · {took}"),
                format!(
                    "The subagent stopped after {steps} tool calls without finishing. Its last message:\n{}",
                    tools::clip(a.trim(), MAX_REPORT)
                ),
            ),
            End::Unfinished(a, cut) => {
                let (ok, what, why) = match cut {
                    // it may have finished: its report says
                    Cut::Low => (
                        true,
                        "context low",
                        "The subagent's context ran low and it was told to wrap up: it may not have \
                         finished everything, check its report for what is left.",
                    ),
                    Cut::Out => (
                        false,
                        "context full",
                        "The subagent ran out of context and was stopped before finishing: the task \
                         is NOT complete.",
                    ),
                    Cut::Truncated => (
                        false,
                        "report cut short",
                        "The subagent's report was cut short at the length limit: the task may not \
                         be complete.",
                    ),
                };
                let a = a.trim();
                let text = if a.is_empty() {
                    format!("{why} It gave no report.")
                } else {
                    format!("{why} Its report:\n{}", tools::clip(a, MAX_REPORT))
                };
                (ok, format!("{what} · {took}"), text)
            }
        };
        trace::event(
            self.trace,
            &format!(
                "report #{} of agent {}{}: {summary}",
                task.id,
                task.agent,
                if ok { "" } else { ", failed" }
            ),
            &text,
        );
        self.tool_done(task.id, ok, summary, "");
        (ok, text)
    }

    /// The pilot's instructions after tasks' reports, where it decides what to
    /// do next
    fn remind(&mut self, text: String, implemented: bool) -> String {
        let mut reminders = Vec::new();
        if implemented {
            reminders.push(
                "a change is done only once a verify task has passed: give it one, saying what to check",
            );
        }
        if !std::mem::take(&mut self.plan_fresh) {
            reminders.push("record the state of the tasks with update_plan");
        }
        if reminders.is_empty() {
            text
        } else {
            format!("{text}\n\n(Reminder: {}.)", reminders.join("; "))
        }
    }

    /// The worker of a subagent, which gives no tasks
    fn of_task(local: Option<Local<'m>>, seed: Seed) -> Worker<'m> {
        Worker {
            local,
            remote: seed.remote,
            model: seed.model,
            shared: None,
            parallel: 1,
            sampling: seed.sampling,
            tx: seed.tx,
            stop: seed.env.stop.clone(),
            env: seed.env,
            ids: seed.ids,
            sub_base: None,
            task: Some(seed.task),
            plan: None,
            pilot: false,
            plan_fresh: false,
            seen: Vec::new(),
            trace: Tag::new(seed.agent),
            log: seed.log,
        }
    }

    /// The subagent's work on `task`, in a chat started from its role's prefix
    fn work(mut self, place: Place, opts: ChatOptions, task: &Started) -> (End, usize) {
        let (mut chat, opened) = match self.open_task(place, opts) {
            Ok(c) => c,
            Err(e) => return (End::Failed(e), 0),
        };
        // the first task of its role processed its system prompt
        if let Some(t) = opened.processed {
            self.info(format!(
                "{} subagent ready: system prompt {} tokens in {:.1}s, session {:.1} GB",
                task.role.name(),
                opened.system,
                t.as_secs_f64(),
                opened.memory as f64 / 1e9
            ));
        }
        trace::event(
            self.trace,
            &format!(
                "agent {} starts: task #{} ({})",
                self.trace.agent,
                task.id,
                task.role.name()
            ),
            "",
        );
        self.converse(chat.as_mut(), task.prompt.clone(), task.role.max_steps())
    }

    /// The conversation of a task, at `place`: on a server, or here when none
    /// can take it (and the other way round)
    fn open_task(
        &self,
        place: Place,
        opts: ChatOptions,
    ) -> Result<(Box<dyn Conversation + 'm>, Opened), String> {
        let sampling = self.sampling.clone();
        let remote = self.remote.get();
        let remote = remote.as_deref();
        if place == Place::Server
            && let Some(r) = remote
        {
            match r.open(&self.model, opts.clone(), sampling.clone(), None) {
                Ok((c, o)) => {
                    self.info(format!("working on {}", o.place));
                    return Ok((c, o));
                }
                Err(e) if self.local.is_some() => {
                    self.info(format!("no server for this task ({e}): working here"))
                }
                Err(e) => return Err(e),
            }
        }
        let (c, o) = open(self.local.as_ref(), remote, &self.model, opts, sampling)?;
        if self.local.is_none() {
            self.info(format!("working on {}", o.place));
        }
        Ok((c, o))
    }
}

impl Agent<'_> {
    /// A new size of the context of the conversation, or of the subagents'
    /// if `sub`, capped by the model's
    fn resize(&mut self, sub: bool, tokens: usize) {
        let n = tokens.min(self.max_context);
        if n < tokens {
            self.worker
                .info(format!("the model's context is {n} tokens at most"));
        }
        if sub {
            self.resize_sub(n);
        } else {
            self.resize_main(n);
        }
        self.worker.send(Msg::Resized {
            context: self.chat.opts().context,
            sub_context: self.worker.sub_base.as_ref().map_or(0, |o| o.context),
        });
    }

    /// The conversation in a new session of `n` tokens, its state moved
    /// there (or its tokens processed again); compacted first when it
    /// doesn't fit, and unchanged when even that doesn't
    fn resize_main(&mut self, n: usize) {
        if n == self.chat.opts().context {
            self.worker.info(format!("context: already {n} tokens"));
            return;
        }
        let tokens = self.chat.n_tokens();
        if tokens as f64 > COMPACT_AT * n as f64 {
            self.worker.info(format!(
                "the conversation ({tokens} tokens) doesn't fit in {n}: compacting it first"
            ));
            self.compact();
            let tokens = self.chat.n_tokens();
            if self.worker.stopped() || tokens as f64 > COMPACT_AT * n as f64 {
                self.worker.send(Msg::Error(format!(
                    "the conversation ({tokens} tokens) still doesn't fit in {n}: the context is unchanged"
                )));
                return;
            }
        }
        if tokens > self.chat.n_system() && self.chat.state_id().is_none() {
            self.worker.info(format!(
                "processing the conversation again ({tokens} tokens)"
            ));
        }
        match self.chat.resize(n) {
            Ok(()) => {
                self.base.context = n;
                self.worker.info(format!("context: {n} tokens"));
                self.setting("context", n.into());
            }
            Err(e) => self.worker.send(Msg::Error(e.to_string())),
        }
        self.worker.send(Msg::Context(self.chat.n_past()));
    }

    /// The subagents' context, for the tasks that start from now on
    fn resize_sub(&mut self, n: usize) {
        // the system prompts of the roles used so far, kept
        let system = Role::ALL
            .into_iter()
            .filter_map(|r| self.worker.task_options(r).ok())
            .filter_map(|o| self.worker.local.as_ref()?.prefixes.n_system(&o))
            .max();
        let Some(opts) = &mut self.worker.sub_base else {
            self.worker.send(Msg::Error(
                "no subagents: start vcode with --sub-ctx above 0".into(),
            ));
            return;
        };
        if let Some(system) = system
            && system as f64 > COMPACT_AT * n as f64
        {
            self.worker.send(Msg::Error(format!(
                "{n} tokens is too small for a subagent's system prompt ({system} tokens)"
            )));
            return;
        }
        opts.context = n;
        self.worker.info(format!("subagents' context: {n} tokens"));
        self.setting("sub_context", n.into());
    }

    /// The room left in the conversation's context: when low, the model
    /// would be told to wrap up as soon as it calls tools
    fn room(&self) -> Room {
        room(
            self.chat.n_past(),
            0,
            self.chat.opts().context,
            reserve(self.chat.opts()),
        )
    }

    fn clear(&mut self) {
        trace::event(self.worker.trace, "conversation cleared", "");
        self.worker.plan = None;
        if let Err(e) = self.chat.clear() {
            self.worker
                .send(Msg::Error(format!("clearing the conversation: {e}")));
        }
        self.worker.send(Msg::Context(self.chat.n_past()));
    }

    /// Pilot mode on or off: a new conversation, with that mode's system prompt
    fn switch(&mut self, pilot: bool) {
        if pilot && !self.subagents {
            self.worker.send(Msg::Error(
                "pilot mode needs subagents (--sub-ctx > 0)".into(),
            ));
            return;
        }
        let parallel = self.worker.shared.is_some();
        self.carry.clear();
        if pilot != self.pilot {
            let opts = main_options(
                &self.base,
                &self.worker.env,
                pilot,
                self.subagents,
                parallel,
            );
            match self.chat.reconfigure(opts) {
                Ok(o) => {
                    if let Some(t) = o.processed {
                        self.worker.info(format!(
                            "system prompt: {} tokens in {:.1}s",
                            o.system,
                            t.as_secs_f64()
                        ));
                    }
                }
                Err(e) => {
                    self.worker.send(Msg::Error(format!("switching mode: {e}")));
                    self.clear();
                    return;
                }
            }
            self.pilot = pilot;
            self.worker.pilot = pilot;
        }
        self.clear();
        self.worker.info(if self.pilot {
            "pilot mode: the agent plans and directs subagents".into()
        } else {
            "pilot mode off".into()
        });
    }

    /// A message of the user, answered with as many tool calls as it takes;
    /// `shown` as the user sees it
    fn request(&mut self, text: String, shown: String) {
        let began = {
            let mut log = self.worker.log.lock();
            if !log.began() {
                let header = self.header();
                log.begin(header, &shown, &self.model_spec);
            }
            log.level() != Level::None
        };
        if began {
            self.tell_server();
            self.snapshot(None);
        }
        // where it goes in the conversation: a rewind goes back there
        let t = self.chat.transcript();
        let at = t.as_ref().map(|t| {
            obj([
                ("pos", t.tokens.len().into()),
                ("pending", t.pending.into()),
                ("generated", t.generated.len().into()),
                ("segment", self.segment.into()),
            ])
        });
        let mut ev = obj([("type", "user".into()), ("text", text.as_str().into())])
            .with("shown", (shown != text).then_some(shown));
        if let Some(Value::Obj(fields)) = at {
            for (k, v) in fields {
                ev.set(&k, v);
            }
        }
        self.worker.log.lock().record(ev);
        self.session_shown();
        let mut text = text;
        if !self.carry.is_empty() {
            let carry = std::mem::take(&mut self.carry).join("\n\n");
            text = format!("{carry}\n\n{text}");
        }
        let max = if self.pilot {
            self.max_steps.max(MAX_PILOT_STEPS)
        } else {
            self.max_steps
        };
        let (end, steps) = self.worker.converse(self.chat.as_mut(), text, max);
        match end {
            End::Answered(_) | End::Stopped(None) => {}
            // the results go with the next message, with the user's say
            End::Stopped(Some(results)) => self.add_carry(
                format!(
                    "(I interrupted you. Results of your last tool calls:)\n{}",
                    results.join("\n\n")
                ),
                None,
                false,
            ),
            End::Failed(e) => self
                .worker
                .send(Msg::Error(format!("{e}; /compact or /clear to go on"))),
            End::TooManySteps(_) => self.worker.info(format!(
                "stopped after {steps} tool calls; send a message to continue"
            )),
            // the stats already say the answer was truncated
            End::Unfinished(_, Cut::Truncated) => {}
            End::Unfinished(_, Cut::Low | Cut::Out) => self.worker.info(
                "the context is almost full: the conversation is compacted before your next message"
                    .into(),
            ),
        }
        self.save_tokens();
    }

    /// Replace the conversation by a summary of it, given with the next
    /// message, with the pilot's plan
    fn compact(&mut self) {
        if self.chat.n_past() <= self.chat.n_system() {
            self.worker.info("nothing to compact".into());
            return;
        }
        let before = self.chat.n_past();
        let thinking = self.chat.opts().thinking;
        let max_tokens = self.chat.opts().max_tokens;
        self.chat.set_reply(false, 2048);
        self.worker.info("summarizing the conversation".into());
        self.worker.trace.prompt += 1;
        let tag = self.worker.trace;
        trace::event(tag, "prompt: compact", COMPACT_PROMPT);
        let mut summary = String::new();
        let tx = self.worker.tx.clone();
        let stop = self.worker.stop.clone();
        let result = self.chat.turn(
            conv::Input::User(COMPACT_PROMPT),
            &mut |ev| {
                if let Event::Answer(t) = ev {
                    trace::token(tag, Stream::Answer, t);
                    summary.push_str(t);
                    let _ = tx.send(Msg::Answer(t.to_string()));
                }
            },
            &|| stop.load(Ordering::SeqCst),
        );
        self.chat.set_reply(thinking, max_tokens);
        let stopped = self.worker.stopped();
        trace::event(
            tag,
            &format!("compact done{}", if stopped { ", interrupted" } else { "" }),
            "",
        );
        self.worker.send(Msg::TurnDone {
            stats: String::new(),
            interrupted: stopped,
        });
        match result {
            Ok(_) if !stopped && !summary.trim().is_empty() => {
                self.worker.record(obj([
                    ("type", "compact".into()),
                    ("summary", summary.trim().into()),
                    ("tokens", before.into()),
                ]));
                self.end_segment();
                let plan = self.worker.plan.take();
                self.clear();
                self.next_segment();
                let mut carry = format!(
                    "(Our earlier conversation was cleared to free context. Your summary of it:)\n\n{}",
                    summary.trim()
                );
                if let Some((overview, tasks)) = &plan {
                    carry.push_str(&format!(
                        "\n\n(Your plan, as last recorded with update_plan:)\n{overview}\n\n{tasks}"
                    ));
                }
                carry.push_str("\n\n(Continue from there.)");
                self.add_carry(carry, None, true);
                self.worker.plan = plan;
                self.worker.info(format!(
                    "compacted: {before} tokens of conversation replaced by a summary"
                ));
                self.save_tokens();
            }
            Ok(_) => self
                .worker
                .info("compaction interrupted; the conversation is unchanged".into()),
            Err(e) => {
                // no room even for the summary: start over
                self.worker
                    .record(obj([("type", "compact".into()), ("tokens", before.into())]));
                self.end_segment();
                self.clear();
                self.next_segment();
                self.worker.send(Msg::Error(format!(
                    "could not summarize ({e}); the conversation was cleared"
                )));
                self.save_tokens();
            }
        }
    }
}

/// Asked of the model, to name a session
const TITLE_PROMPT: &str = "You name conversations between a user and a coding assistant. Given the \
user's first message and the assistant's answer, write a title for the conversation: a few words (8 at \
most) saying what the user wants, like the subject of a commit message. Write only the title, on one \
line, without quotes.";

/// Tokens of the context of the chat naming a session
const TITLE_CONTEXT: usize = 8192;

/// The model's vocabulary, as sessions record it: a session's tokens read
/// the same with any model of the same
pub fn vocab_id(tok: &Tokenizer) -> String {
    let n = tok.n_vocab();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for id in 0..n {
        for &b in tok.token_bytes(id as _).iter().chain([0xffu8].iter()) {
            h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    format!("{n}-{h:016x}")
}

/// A hash of a conversation's system prompt and tools
fn system_hash(opts: &ChatOptions) -> String {
    let mut system = opts.system.clone().unwrap_or_default();
    for t in &opts.tools {
        system.push('\n');
        system.push_str(t);
    }
    format!("{:016x}", crate::sandbox::fnv(&system))
}

/// A title the model wrote, cleaned up: its first line, without quotes or
/// markup
fn clean_title(s: &str) -> String {
    let line = s
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    let line = ["Title:", "title:", "TITLE:"]
        .iter()
        .find_map(|p| line.strip_prefix(p))
        .unwrap_or(line);
    let line = line
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\'' | '*' | '#' | '`' | ' '))
        .trim_end_matches('.');
    session::one_line(line, 80)
}

impl Agent<'_> {
    /// The session's first event: what its conversation is made with
    fn header(&self) -> Value {
        let opts = self.chat.opts();
        obj([
            ("type", "session".into()),
            ("v", session::VERSION.into()),
            ("vcode", env!("CARGO_PKG_VERSION").into()),
            (
                "model",
                obj([
                    ("spec", self.model_spec.as_str().into()),
                    ("name", self.model_name.as_str().into()),
                    ("vocab", self.vocab.clone().into()),
                ]),
            ),
            ("backend", self.backend.as_str().into()),
            ("context", opts.context.into()),
            (
                "sub_context",
                self.worker
                    .sub_base
                    .as_ref()
                    .map_or(0, |o| o.context)
                    .into(),
            ),
            ("pilot", self.pilot.into()),
            ("thinking", self.base.thinking.into()),
            (
                "effort",
                format!("{:?}", self.base.effort).to_lowercase().into(),
            ),
            ("system", system_hash(opts).into()),
        ])
    }

    /// A setting changed, recorded
    fn setting(&self, key: &str, v: Value) {
        self.worker
            .record(obj([("type", "settings".into()), (key, v)]));
    }

    /// Reasoning before answering, or not
    fn think(&mut self, on: bool) {
        self.base.thinking = on;
        let max_tokens = self.chat.opts().max_tokens;
        self.chat.set_reply(on, max_tokens);
        if let Some(o) = &mut self.worker.sub_base {
            o.thinking = on;
        }
    }

    /// Text to give the model with the next message (before the rest if
    /// `first`), recorded; `shell` the `!` command it is the output of
    fn add_carry(&mut self, text: String, shell: Option<ShellRun>, first: bool) {
        let shell = shell.map(|s| {
            obj([
                ("cmd", s.cmd.into()),
                ("ok", s.ok.into()),
                ("output", tools::clip(&s.output, MAX_RECORDED_OUTPUT).into()),
            ])
        });
        self.worker.record(
            obj([("type", "carry".into()), ("text", text.as_str().into())])
                .with("first", first.then_some(true))
                .with("shell", shell),
        );
        if first {
            self.carry.insert(0, text);
        } else {
            self.carry.push(text);
        }
    }

    /// The conversation's tokens saved with the session, and its state at
    /// the level full: a turn is over
    fn save_tokens(&mut self) {
        let t = self.chat.transcript();
        let mut log = self.worker.log.lock();
        log.turn(t.as_ref(), self.chat.n_tokens());
        let error = log.take_error();
        drop(log);
        if let Some(e) = error {
            self.worker.send(Msg::Error(e));
        }
        self.save_state();
    }

    /// What the model's state of the conversation gained written to its
    /// session, at the level full; the state of all sessions then kept
    /// under the budget
    fn save_state(&mut self) {
        let (dir, root) = {
            let log = self.worker.log.lock();
            if log.level() != Level::Full || !log.began() {
                return;
            }
            (log.meta().map(|m| m.dir.clone()), log.store().root.clone())
        };
        let Some(dir) = dir.filter(|d| !d.as_os_str().is_empty()) else {
            return;
        };
        if self.state_failed || self.chat.state_id().is_none() {
            return;
        }
        let t = Instant::now();
        let prefixes = crate::state::prefixes_dir();
        match crate::state::save(&*self.chat, &mut self.state, &dir, &prefixes) {
            Ok(bytes) => {
                trace::event(
                    self.worker.trace,
                    &format!(
                        "state: {} written in {:.2}s",
                        session::bytes(bytes),
                        t.elapsed().as_secs_f64()
                    ),
                    "",
                );
                crate::state::trim(&root, &prefixes, self.state_budget, self.state.as_ref());
            }
            Err(e) => {
                self.state_failed = true;
                self.state = None;
                crate::state::drop_state(&dir);
                self.worker.send(Msg::Error(format!(
                    "saving the model's state: {e}; the session is saved without it from now on"
                )));
            }
        }
    }

    /// The conversation's segment ends, before a compaction replaces it:
    /// its tokens kept, for rewinds there
    fn end_segment(&mut self) {
        let t = self.chat.transcript();
        self.worker.log.lock().keep_tokens(self.segment, t.as_ref());
        self.segment += 1;
    }

    /// The files snapshotted, recorded in the session (`why`, but before a
    /// message of the user): the tree's id. Said when they can't be, and not
    /// tried again.
    fn snapshot(&mut self, why: Option<&str>) -> Option<String> {
        let id = self.worker.log.lock().id()?.to_string();
        let sh = self.shadow.as_ref()?;
        let t = Instant::now();
        match sh.snapshot(&id) {
            Ok(tree) => {
                trace::event(
                    self.worker.trace,
                    &format!("files snapshotted in {:.2}s", t.elapsed().as_secs_f64()),
                    &tree,
                );
                self.worker.record(
                    obj([
                        ("type", "snapshot".into()),
                        ("tree", tree.as_str().into()),
                        ("place", sh.place().into()),
                    ])
                    .with("why", why),
                );
                Some(tree)
            }
            Err(e) => {
                self.shadow = None;
                self.worker.info(format!(
                    "the files aren't snapshotted ({e}): a rewind puts back the conversation only"
                ));
                None
            }
        }
    }

    /// The session going on, its directory and what is needed to fork it,
    /// or why it can't be
    fn forkable(&self) -> Result<(session::Meta, Vec<Value>, i64, Source, session::Store), String> {
        let log = self.worker.log.lock();
        let meta = match (log.meta(), log.level()) {
            (_, Level::None) => {
                return Err("this session isn't saved: /session record tokens first".into());
            }
            (Some(m), _) if !m.dir.as_os_str().is_empty() => m.clone(),
            (Some(_), _) => return Err("this session couldn't be saved".into()),
            (None, _) => {
                return Err("nothing yet: the session begins with your first message".into());
            }
        };
        Ok((
            meta,
            log.events(),
            log.seq(),
            log.source(),
            log.store().clone(),
        ))
    }

    /// `/fork [TITLE]`: the conversation goes on in a fork of the session,
    /// the session kept as it is
    fn fork(&mut self, title: Option<String>) {
        let (meta, events, seq, source, store) = match self.forkable() {
            Ok(x) => x,
            Err(e) => return self.worker.send(Msg::Error(e)),
        };
        let Some(header) = events.into_iter().next() else {
            return self
                .worker
                .send(Msg::Error("the session has no header".into()));
        };
        let t = self.chat.transcript();
        let at = session::Parent {
            id: meta.id.clone(),
            seq,
            pos: self.chat.n_tokens(),
        };
        let title = title.unwrap_or_else(|| format!("{} (fork)", meta.title));
        let fork = match store.fork(
            &meta,
            header,
            at,
            &title,
            Titled::User,
            meta.turns,
            source,
            t.as_ref(),
            self.segment,
        ) {
            Ok(f) => f,
            Err(e) => return self.worker.send(Msg::Error(e)),
        };
        // its state starts from this session's checkpoint
        let n = self.chat.n_past();
        let base = self
            .state
            .as_ref()
            .filter(|w| w.end() == n)
            .and_then(|w| w.base_at(n));
        let (dir, id) = (fork.dir.clone(), fork.id.clone());
        if let Err(e) = self.worker.log.lock().go_on_in(fork) {
            let _ = std::fs::remove_dir_all(&dir);
            return self.worker.send(Msg::Error(format!("forking: {e}")));
        }
        self.state = None;
        self.state_failed = false;
        if meta.level == Level::Full {
            match base.map(|b| crate::state::start_fork(&dir, b)) {
                Some(Ok(w)) => self.state = Some(w),
                _ => self.save_state(),
            }
        }
        self.tell_server();
        self.worker.info(format!(
            "forked: the conversation goes on in session {id}, \"{title}\"; session {} is kept as it was (/resume {})",
            meta.id, meta.id
        ));
        self.session_shown();
    }

    /// The messages of the session to rewind to, sent to the interface
    fn rewinds(&self) {
        let events = match self.forkable() {
            Ok((_, events, ..)) => events,
            Err(e) => return self.worker.send(Msg::Error(format!("no rewinds: {e}"))),
        };
        let here = self.shadow.as_ref().map(|s| s.place());
        let mut points = Vec::new();
        // the place of the snapshot before the next message
        let mut snap: Option<String> = None;
        for e in &events {
            match e.str("type") {
                Some("snapshot") if e.get("why").is_none() => {
                    snap = e.str("place").map(str::to_string)
                }
                // without its place in the tokens (before rewinds were), the
                // conversation is written again from the events
                Some("user") => {
                    if let Some(seq) = e.int("seq") {
                        points.push(Point {
                            seq,
                            text: e.str("shown").or(e.str("text")).unwrap_or("").to_string(),
                            t: e.int("t").unwrap_or(0).max(0) as u64,
                            files: snap.is_some() && snap == here,
                        });
                    }
                    snap = None;
                }
                _ => {}
            }
        }
        if points.is_empty() {
            return self
                .worker
                .info("no message to rewind to in this session".into());
        }
        self.worker.send(Msg::Rewinds(points));
    }

    /// Rewind to the message of the user `seq`: the conversation goes on in
    /// a fork from before it, the session kept as it is, and the files are
    /// put back as they were then (as they are now snapshotted first)
    fn rewind(&mut self, seq: i64) {
        let fail = |w: &Worker, e: String| w.send(Msg::Error(format!("rewinding: {e}")));
        let (meta, events, _, source, store) = match self.forkable() {
            Ok(x) => x,
            Err(e) => return fail(&self.worker, e),
        };
        let Some(i) = events
            .iter()
            .position(|e| e.str("type") == Some("user") && e.int("seq") == Some(seq))
        else {
            return fail(&self.worker, "no such message".into());
        };
        let ev = events[i].clone();
        // the conversation then, its tokens if they are this model's and
        // saved: else the fork's conversation is written again from its
        // events, once resumed
        let same = session::model_of(&events[..i]).1 == self.vocab.as_deref();
        let at = ev.usize("pos").zip(ev.usize("segment")).filter(|_| same);
        let then = at.and_then(|(pos, segment)| {
            let pending = ev.usize("pending").unwrap_or(0);
            let generated = ev.usize("generated").unwrap_or(0);
            let whole = if segment == self.segment {
                self.chat.transcript()
            } else {
                session::segment_tokens(&meta.dir, segment)
            }
            .filter(|t| {
                pos <= t.tokens.len() && generated <= t.generated.len() && pending <= pos
            })?;
            Some(Transcript {
                tokens: whole.tokens[..pos].to_vec(),
                pending,
                generated: whole.generated[..generated].to_vec(),
            })
        });
        let (pos, segment) = match (&then, at) {
            (Some(_), Some(a)) => a,
            _ => (0, self.segment),
        };
        // its model's state, from this session's
        let base = match &then {
            Some(t) if segment == self.segment && meta.level == Level::Full => {
                self.state.as_ref().and_then(|w| w.base_at(pos - t.pending))
            }
            _ => None,
        };
        let turns = events[..i]
            .iter()
            .filter(|e| e.str("type") == Some("user"))
            .count();
        let at = session::Parent {
            id: meta.id.clone(),
            seq,
            pos,
        };
        let fork = match store.fork(
            &meta,
            events[0].clone(),
            at,
            &meta.title,
            meta.titled,
            turns,
            source,
            then.as_ref(),
            segment,
        ) {
            Ok(f) => f,
            Err(e) => return fail(&self.worker, e),
        };
        if let Some(b) = base {
            let _ = crate::state::start_fork(&fork.dir, b);
        }

        // the files, as they were before the message
        let snap = events[..i]
            .iter()
            .rev()
            .take_while(|e| e.str("type") != Some("user"))
            .find(|e| e.str("type") == Some("snapshot") && e.get("why").is_none())
            .and_then(|e| {
                Some((
                    e.str("tree")?.to_string(),
                    e.str("place").unwrap_or("here").to_string(),
                ))
            });
        let here = self.shadow.as_ref().map(|s| s.place());
        let files = match (snap, here) {
            (None, _) => {
                "the files weren't put back: they have no snapshot from before that message".into()
            }
            (Some(_), None) => "the files weren't put back: they can't be snapshotted".into(),
            (Some((_, place)), Some(here)) if place != here => {
                format!("the files weren't put back: they were snapshotted in {place}")
            }
            (Some((tree, _)), Some(_)) => match self.snapshot(Some("rewind")) {
                None => "the files weren't put back: they can't be snapshotted".into(),
                Some(now) => match self.shadow.as_ref().map(|s| s.restore(&now, &tree)) {
                    Some(Ok(0)) => "the files are as they were then".to_string(),
                    Some(Ok(n)) => format!(
                        "{n} file{} put back as before that message; as they were until now, they are kept in session {}'s snapshots",
                        if n == 1 { "" } else { "s" },
                        meta.id
                    ),
                    Some(Err(e)) => format!("the files weren't put back: {e}"),
                    None => "the files weren't put back".into(),
                },
            },
        };
        // what the commands since did elsewhere stays
        let ran = events[i..].iter().any(|e| {
            let e = match e.str("type") {
                Some("task") => e.get("event"),
                _ => Some(e),
            };
            e.is_some_and(|e| {
                (e.str("type") == Some("call") && e.str("tool") == Some(Tool::Bash.name()))
                    || (e.str("type") == Some("carry") && e.get("shell").is_some())
            })
        });

        // the conversation then
        let text = ev.str("shown").or(ev.str("text")).unwrap_or("").to_string();
        self.resume(&fork.id, Given::default());
        if self.worker.log.lock().id() != Some(fork.id.as_str()) {
            return;
        }
        self.worker.info(format!(
            "rewound: the conversation goes on in session {} from before that message; session {} is kept as it was (/resume {})",
            fork.id, meta.id, meta.id
        ));
        self.worker.info(files);
        if ran {
            self.worker.info(
                "commands ran since: what they did besides this directory's files (packages, databases, commits, pushes) isn't undone"
                    .into(),
            );
        }
        self.worker.send(Msg::Rewound(text));
    }

    /// The conversation replaced by a summary: its state starts again, in
    /// the next segment
    fn next_segment(&mut self) {
        let start = self.chat.n_system();
        if let Some(w) = &mut self.state {
            w.next_segment(start);
        }
    }

    /// The interface told of the session going on
    fn session_shown(&self) {
        let log = self.worker.log.lock();
        let msg = Msg::Session {
            id: log.id().map(str::to_string),
            title: log.meta().map_or(String::new(), |m| m.title.clone()),
            level: log.level(),
        };
        drop(log);
        let _ = self.worker.tx.send(msg);
    }

    /// A new session: the one going on is closed, as saved
    fn new_session(&mut self) {
        self.worker.log.lock().restart();
        self.state = None;
        self.state_failed = false;
        self.segment = 0;
        self.tell_server();
        self.session_shown();
    }

    /// The vcode server the conversation is on told it is no session's
    /// anymore: what it keeps of the session going on stays as it is, when
    /// the conversation is cleared to leave it
    fn leave_server(&mut self) {
        self.chat.keep(None, Level::None);
    }

    /// The session going on told to the vcode server the conversation is
    /// on, which keeps it from then on, and that server recorded with it
    fn tell_server(&mut self) {
        let (id, level) = {
            let log = self.worker.log.lock();
            (log.id().map(str::to_string), log.level())
        };
        self.chat.keep(id.as_deref(), level);
        let server = self.chat.server().map(str::to_string);
        if server.is_some() {
            self.worker.log.lock().set_server(server.as_deref());
        }
    }

    /// `/session record LEVEL`: how much of the session is kept from now on
    fn record_level(&mut self, level: Level) {
        let t = self.chat.transcript();
        let mut log = self.worker.log.lock();
        let old = log.level();
        let id = log.id().map(str::to_string);
        log.set_level(level, t.as_ref());
        let began = log.began();
        let error = log.take_error();
        drop(log);
        // the model's state: deleted, or written at once
        let dir = self.worker.log.lock().meta().map(|m| m.dir.clone());
        if old == Level::Full && level != Level::Full {
            if let Some(dir) = &dir
                && !dir.as_os_str().is_empty()
            {
                crate::state::drop_state(dir);
            }
            self.state = None;
        }
        if old != Level::Full && level == Level::Full {
            self.state = None;
            self.state_failed = false;
            self.save_state();
        }
        let what = match (old == level, level, began) {
            (true, ..) => format!("the session's level is already {}", level.name()),
            (_, Level::Full, true) => {
                "the session is saved, at level full: the model's state too".into()
            }
            (_, Level::None, true) => {
                "the session isn't saved anymore: its files are deleted".into()
            }
            (_, Level::None, false) => "this session won't be saved".into(),
            (_, l, true) => format!("the session is saved, at level {}", l.name()),
            (_, l, false) => format!(
                "the session will be saved once you send a message, at level {}",
                l.name()
            ),
        };
        self.worker.send(Msg::Info(what));
        if let Some(e) = error {
            self.worker.send(Msg::Error(e));
        }
        // what a vcode server keeps of it goes too, at the level none
        if level == Level::None {
            self.chat.keep(id.as_deref(), Level::None);
        }
        self.tell_server();
        self.session_shown();
    }

    /// `/rename TITLE`: nothing else names the session then
    fn rename(&mut self, title: &str) {
        let mut log = self.worker.log.lock();
        if !log.began() {
            drop(log);
            self.worker.send(Msg::Error(
                "nothing to name yet: the session begins with your first message".into(),
            ));
            return;
        }
        log.set_title(title, Titled::User);
        drop(log);
        self.session_shown();
    }

    /// The session named by the model, once it answered first, unless the
    /// user named it: a chat of its own, a few tokens
    fn name_session(&mut self) {
        let Some((first, answer)) = self.worker.log.lock().wants_title() else {
            return;
        };
        let max_tokens = 48;
        let opts = ChatOptions {
            system: Some(TITLE_PROMPT.into()),
            tools: Vec::new(),
            context: TITLE_CONTEXT.min(self.max_context),
            thinking: false,
            max_tokens,
            ..self.base.clone()
        };
        let remote = self.worker.remote.get();
        let opened = open(
            self.worker.local.as_ref(),
            remote.as_deref(),
            &self.worker.model,
            opts,
            self.worker.sampling.clone(),
        );
        let Ok((mut chat, _)) = opened else {
            return;
        };
        chat.set_reply(false, max_tokens);
        let prompt = format!(
            "The user's first message:\n{}\n\nThe assistant's answer:\n{}",
            tools::clip(&first, 3000),
            tools::clip(&answer, 2000)
        );
        let mut title = String::new();
        let stop = self.worker.stop.clone();
        let done = chat.turn(
            conv::Input::User(&prompt),
            &mut |ev| {
                if let Event::Answer(t) = ev {
                    title.push_str(t);
                }
            },
            &|| stop.load(Ordering::SeqCst),
        );
        trace::event(self.worker.trace, "session title", &title);
        let title = clean_title(&title);
        if done.is_err() || self.worker.stopped() || title.is_empty() {
            return;
        }
        self.worker.log.lock().set_title(&title, Titled::Model);
        self.session_shown();
    }

    /// The conversation of session `id` written for this model from its
    /// `messages` and processed (`why`: what it was made with, as said):
    /// what it is saved as from now on. Cleared if that fails.
    fn rewrite(&mut self, id: &str, why: &str, messages: &[Message], dir: &std::path::Path) {
        let tx = self.worker.tx.clone();
        let _ = tx.send(Msg::Info(format!(
            "session {id}{why}: its {} messages written again for this model",
            messages.len()
        )));
        let _ = tx.send(Msg::Status(format!(
            "writing the conversation of session {id} for this model"
        )));
        let t = Instant::now();
        let written = self.chat.write(messages);
        let _ = tx.send(Msg::Status(String::new()));
        match written {
            Ok(n) => {
                let _ = tx.send(Msg::Info(format!(
                    "session {id} resumed in {:.1}s, its conversation written again ({n} tokens)",
                    t.elapsed().as_secs_f64()
                )));
                // rewinds before here write the conversation again too
                self.worker.record(obj([
                    ("type", "model".into()),
                    ("spec", self.model_spec.as_str().into()),
                    ("name", self.model_name.as_str().into()),
                    ("vocab", self.vocab.clone().into()),
                    ("system", system_hash(self.chat.opts()).into()),
                ]));
                crate::state::drop_state(dir);
                self.save_tokens();
            }
            Err(e) => {
                self.clear();
                self.worker.send(Msg::Error(format!(
                    "session {id}: its conversation can't be written for this model ({e}); it starts over"
                )));
            }
        }
    }

    /// Go on with the session `query` names: its transcript shown again,
    /// its settings back (but those `given` on the command line), its
    /// conversation read back (here, or on the vcode server that keeps
    /// it), processed again, or written again. The session going on is
    /// kept, as saved.
    fn resume(&mut self, query: &str, given: Given) {
        let fail = |w: &Worker, e: String| w.send(Msg::Error(e));
        let (store, cwd, headless) = {
            let log = self.worker.log.lock();
            (
                log.store().clone(),
                log.cwd().to_path_buf(),
                log.source() == Source::Headless,
            )
        };
        let saved = match store.load(&cwd, query) {
            Ok(s) => s,
            Err(e) => return fail(&self.worker, e),
        };
        let id = saved.meta.id.clone();
        if self.worker.log.lock().id() == Some(id.as_str()) {
            return self
                .worker
                .send(Msg::Info(format!("session {id} is the one going on")));
        }
        let Some(header) = saved.header() else {
            return fail(&self.worker, format!("session {id}: no header"));
        };
        let (spec, vocab_then) = session::model_of(&saved.events);
        let spec = spec.unwrap_or(&saved.meta.model).to_string();
        // on a vcode server: as the server keeps it, else written again there
        let remote = self.vocab.is_none();
        let other = match &self.vocab {
            Some(v) => vocab_then != Some(v.as_str()),
            None => spec != self.model_spec,
        };
        // another model's tokens, or none (its model ran on a vcode server):
        // its conversation written again for this one, from its events
        let tokens = saved.tokens.as_ref().filter(|_| !other && !remote);
        let messages = match tokens {
            Some(_) => Vec::new(),
            None => session::messages(&saved.events),
        };
        let n = match tokens {
            Some(t) => t.len(),
            None => {
                let texts = session::message_texts(&messages);
                let written = self.chat.n_system()
                    + self.chat.count(&texts).into_iter().sum::<usize>()
                    + messages.len() * MESSAGE_OVERHEAD;
                // as kept on the server
                written.max(if remote { saved.meta.tokens } else { 0 })
            }
        };
        let s = session::last_settings(&saved.events);
        let pilot = match s.bool("pilot") {
            Some(p) if !given.pilot => p,
            _ => self.pilot,
        };
        if pilot && !self.subagents {
            return fail(
                &self.worker,
                format!("session {id} is in pilot mode, which needs subagents (--sub-ctx > 0)"),
            );
        }
        let thinking = match s.bool("thinking") {
            Some(t) if !given.thinking => t,
            _ => self.base.thinking,
        };
        let mut context = match s.usize("context") {
            Some(c) if !given.context => c,
            _ => self.chat.opts().context,
        }
        .min(self.max_context);
        // room for the conversation, and an answer: a --ctx too small
        // compacts it, once resumed in one large enough
        let needed = n + reserve(self.chat.opts());
        let shrink = (given.context && context < needed).then_some(context);
        if context < needed {
            if needed > self.max_context {
                return fail(
                    &self.worker,
                    format!("session {id} ({n} tokens) doesn't fit in the model's context"),
                );
            }
            context = needed.next_multiple_of(1024).min(self.max_context);
        }
        let sub_context = s.usize("sub_context").filter(|_| !given.sub_context);
        if let Err(e) = self.worker.log.lock().attach(&saved) {
            return fail(&self.worker, format!("session {id}: {e}"));
        }

        // the conversation going on set aside, this one's settings
        let tx = self.worker.tx.clone();
        self.leave_server();
        self.clear();
        self.carry.clear();
        self.worker.seen.clear();
        // on the server that keeps it, if this one isn't
        if remote
            && let Some(s) = saved.meta.server.as_deref()
            && self.chat.server() != Some(s)
            && let Some(r) = self.worker.remote.get()
        {
            let _ = tx.send(Msg::Status(format!("opening a conversation on {s}")));
            let opened = r.open(
                &self.worker.model,
                self.chat.opts().clone(),
                self.worker.sampling.clone(),
                Some(s),
            );
            if let Ok((c, _)) = opened
                && c.server() == Some(s)
            {
                self.chat = c;
            }
            let _ = tx.send(Msg::Status(String::new()));
        }
        if pilot != self.pilot {
            let opts = main_options(
                &self.base,
                &self.worker.env,
                pilot,
                self.subagents,
                self.worker.shared.is_some(),
            );
            if let Err(e) = self.chat.reconfigure(opts) {
                self.new_session();
                return fail(&self.worker, format!("session {id}: {e}"));
            }
            self.pilot = pilot;
            self.worker.pilot = pilot;
        }
        self.think(thinking);
        if context != self.chat.opts().context {
            if let Err(e) = self.chat.resize(context) {
                self.new_session();
                return fail(&self.worker, format!("session {id}: {e}"));
            }
            self.base.context = context;
        }
        if let (Some(n), Some(o)) = (sub_context, &mut self.worker.sub_base) {
            o.context = n.min(self.max_context);
        }

        // shown again
        let _ = tx.send(Msg::Resumed { thinking });
        let _ = tx.send(Msg::Pilot(pilot));
        let _ = tx.send(Msg::Resized {
            context: self.chat.opts().context,
            sub_context: self.worker.sub_base.as_ref().map_or(0, |o| o.context),
        });
        if !headless {
            for m in session::replay(&saved.events) {
                let _ = tx.send(m);
            }
        }
        self.session_shown();

        // read back, processed again, or written again
        let t = Instant::now();
        self.state = None;
        self.state_failed = false;
        let dir = saved.meta.dir.clone();
        let mut read = false;
        if remote && !other && saved.meta.level != Level::None {
            let server = self.chat.server().unwrap_or("the server").to_string();
            let _ = tx.send(Msg::Status(format!("asking {server} for session {id}")));
            match self
                .chat
                .resume_kept(&id, saved.meta.level, saved.meta.tokens)
            {
                Ok(()) => {
                    let _ = tx.send(Msg::Info(format!(
                        "session {id} resumed on {server} in {:.1}s ({} tokens)",
                        t.elapsed().as_secs_f64(),
                        self.chat.n_tokens()
                    )));
                    read = true;
                }
                Err(e) => {
                    let _ = tx.send(Msg::Info(format!("session {id} on {server}: {e}")));
                }
            }
            let _ = tx.send(Msg::Status(String::new()));
        }
        let rewritten = tokens.is_none() && !read;
        if rewritten {
            // what it was made with goes
            read = true;
            let why = if spec != self.model_spec {
                format!(" was made with {spec}")
            } else if remote {
                // the server said why
                String::new()
            } else if vocab_then.is_none() {
                " ran on a vcode server".into()
            } else {
                " has no tokens".into()
            };
            self.rewrite(&id, &why, &messages, &dir);
        }
        if let Some(tokens) = tokens
            && saved.meta.level == Level::Full
            && crate::state::has_state(&dir)
        {
            let _ = tx.send(Msg::Status(format!(
                "reading back the state of session {id}"
            )));
            match crate::state::restore(
                &mut *self.chat,
                &dir,
                &crate::state::prefixes_dir(),
                tokens,
            ) {
                Ok(w) => {
                    let _ = tx.send(Msg::Info(format!(
                        "session {id} resumed in {:.1}s, its state read back ({n} tokens)",
                        t.elapsed().as_secs_f64()
                    )));
                    self.state = Some(w);
                    read = true;
                }
                Err(e) => {
                    let _ = tx.send(Msg::Info(format!(
                        "session {id}: its state can't be read back ({e})"
                    )));
                }
            }
            let _ = tx.send(Msg::Status(String::new()));
        }
        if let Some(tokens) = tokens.filter(|_| !read) {
            let _ = tx.send(Msg::Info(format!(
                "session {id}: processing its {n} tokens again"
            )));
            let t = Instant::now();
            // its system prompt's state read back, if it is this one's
            let restored = if crate::state::restore_from_prefix(
                &mut *self.chat,
                &crate::state::prefixes_dir(),
                tokens,
            ) {
                Ok(())
            } else {
                self.chat.restore(tokens)
            };
            match restored {
                Ok(()) => {
                    let _ = tx.send(Msg::Info(format!(
                        "session {id} resumed in {:.1}s",
                        t.elapsed().as_secs_f64()
                    )));
                    // its state written again, for the next time
                    crate::state::drop_state(&dir);
                    self.save_state();
                }
                Err(e) => {
                    self.clear();
                    self.worker.send(Msg::Error(format!(
                        "session {id}: {e}; its conversation starts over"
                    )));
                }
            }
        }
        let _ = tx.send(Msg::Context(self.chat.n_past()));

        // what was to go with the next message, the plan, the calls' ids,
        // the conversation's segment
        self.carry = session::pending_carry(&saved.events);
        self.segment = saved
            .events
            .iter()
            .filter(|e| e.str("type") == Some("compact"))
            .count();
        self.worker.plan = saved
            .events
            .iter()
            .rev()
            .find(|e| e.str("type") == Some("plan"))
            .map(|e| {
                let s = |k| e.str(k).unwrap_or("").to_string();
                (s("overview"), s("tasks"))
            });
        let last_id = saved
            .events
            .iter()
            .flat_map(|e| {
                [
                    e.usize("id"),
                    e.usize("call"),
                    e.get("event").and_then(|i| i.usize("id")),
                ]
            })
            .flatten()
            .max();
        if let Some(n) = last_id {
            self.worker.ids.fetch_max(n + 1, Ordering::Relaxed);
        }
        // the system prompt is the session's, as it was then, or the
        // conversation was written again with this one
        let then = header
            .int("t")
            .map_or_else(|| "an earlier day".into(), |t| session::date(t as u64));
        let now = session::date(session::now_ms());
        if rewritten {
            self.add_carry(
                format!(
                    "(Note from the system: this conversation started on {then} UTC{}, and goes on now, \
                     on {now} UTC, with you. The project may have changed since, such as its files, \
                     its git branch or its instructions.)",
                    if spec != self.model_spec {
                        ", with another model"
                    } else {
                        ""
                    }
                ),
                None,
                false,
            );
        } else if session::system_of(&saved.events) != Some(system_hash(self.chat.opts()).as_str())
        {
            self.add_carry(
                format!(
                    "(Note from the system: this conversation started on {then} UTC, and goes on now, \
                     on {now} UTC. The system prompt is as it was then: the project may have changed \
                     since, such as its files, its git branch or its instructions.)"
                ),
                None,
                false,
            );
        }
        if let Some(n) = shrink {
            self.resize(false, n);
        }
        self.tell_server();
    }
}

/// A number of tokens: `131072`, or with a suffix, `128k` or `1m` (powers of
/// 1024)
pub fn parse_tokens(s: &str) -> Option<usize> {
    let s = s.trim().to_ascii_lowercase();
    let (digits, unit) = match s.strip_suffix('k') {
        Some(d) => (d, 1 << 10),
        None => match s.strip_suffix('m') {
            Some(d) => (d, 1 << 20),
            None => (s.as_str(), 1),
        },
    };
    digits.parse::<usize>().ok()?.checked_mul(unit)
}

/// A call that could not be planned, as shown
fn describe(call: &ToolCall) -> String {
    let args: Vec<String> = call
        .arguments
        .iter()
        .map(|(k, v)| format!("{k}={}", tools::clip(v.lines().next().unwrap_or(""), 40)))
        .collect();
    format!("{}({})", call.name, args.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_sizes() {
        assert_eq!(parse_tokens("131072"), Some(131072));
        assert_eq!(parse_tokens("128k"), Some(131072));
        assert_eq!(parse_tokens("256K"), Some(262144));
        assert_eq!(parse_tokens("1m"), Some(1 << 20));
        for bad in ["", "k", "12kb", "-1", "1.5k", "99999999999999999999m"] {
            assert_eq!(parse_tokens(bad), None, "{bad}");
        }
    }

    fn opts(context: usize, max_tokens: usize) -> ChatOptions {
        ChatOptions {
            context,
            max_tokens,
            ..ChatOptions::default()
        }
    }

    #[test]
    fn room_for_an_answer() {
        // the defaults: 16k answers, in a subagent's 128k and the main 256k
        assert_eq!(reserve(&opts(128 << 10, 16384)), 16384 + COMPACT_ROOM);
        assert_eq!(reserve(&opts(256 << 10, 16384)), 16384 + COMPACT_ROOM);
        // a small context keeps an eighth of it for the answer
        assert_eq!(reserve(&opts(16 << 10, 16384)), 2048 + COMPACT_ROOM);
    }

    #[test]
    fn room_levels() {
        let ctx = 128 << 10;
        let r = reserve(&opts(ctx, 16384));
        assert_eq!(room(10_000, 6_000, ctx, r), Room::Plenty);
        // low a few calls before the end: about 73% of a subagent's context
        assert_eq!(room(90_000, 6_000, ctx, r), Room::Low);
        assert_eq!(room(ctx - r - 1, 0, ctx, r), Room::Low);
        // out with less than the reserve left, or past the end
        assert_eq!(room(ctx - r, 1, ctx, r), Room::Out);
        assert_eq!(room(120_000, 40_000, ctx, r), Room::Out);
        // a large context is low past COMPACT_AT
        let ctx = 256 << 10;
        let r = reserve(&opts(ctx, 16384));
        assert_eq!(room(200_000, 0, ctx, r), Room::Plenty);
        assert_eq!(room(200_000, 10_000, ctx, r), Room::Low);
        // a small one isn't low as soon as it starts
        let ctx = 32 << 10;
        let r = reserve(&opts(ctx, 16384));
        assert_eq!(room(8_000, 6_000, ctx, r), Room::Plenty);
    }

    #[test]
    fn squeezed_results() {
        let big = "line\n".repeat(2000);
        let mut results = vec![big.clone(), "ok".to_string(), big.clone()];
        // all fits: unchanged
        squeeze(&mut results, 1000, 1000);
        assert_eq!(results[0], big);
        // cut in proportion, the middle left out; the short one kept
        squeeze(&mut results, 1000, 250);
        assert!(results[0].len() < big.len() / 2, "{}", results[0].len());
        assert!(results[0].contains("lines omitted"));
        assert_eq!(results[1], "ok");
        // too little left: the long ones left out
        let mut results = vec![big.clone(), "ok".to_string()];
        squeeze(&mut results, 1000, 10);
        assert_eq!(results, [NO_ROOM, "ok"]);
    }
}
