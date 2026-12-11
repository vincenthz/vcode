//! The messages between vcode and a vcode server, on a stream of the
//! collective.
//!
//! Each message is a frame: its length (4 bytes, big endian), then a
//! MessagePack map tagged by its `t` field (collective's subset of it: no
//! floats, which go as their bits). A stream starts with [`Request::Hello`]
//! and the server's [`Reply::Hello`]; on a `chat` stream, an
//! [`Request::Open`] then makes the conversation (the server loading its
//! model first if it must, saying so with [`Reply::Loading`]), and the
//! requests that
//! follow are answered one after the other: a turn by its events then
//! [`Reply::Done`], the others by one reply. [`Request::Stop`] may come at
//! any time, and stops the turn being generated.
//!
//! What the server keeps of the conversation's size comes back with every
//! reply that ends a request ([`State`]), so the client always knows it.
//!
//! Version 3 has the server keep the client's sessions: a conversation is
//! told which session it is ([`Request::Session`]), and the server saves
//! its tokens and state after each change, as vcode does here; a
//! [`Request::Resume`] reads them back, and [`Request::Write`] writes a
//! conversation from its messages when the server hasn't it. Servers take
//! clients of version 2 too, which don't ask for any of it.

use std::io::{self, Read, Write};
use std::time::Duration;

use biv::chat::{Answer, ChatOptions, Message, ReasoningEffort, ToolCall, TurnStats};
use biv::sampler::SamplerConfig;
use collective::msgpack::{self, Bad, Fields, Map, R, Reader, Writer};

use super::models::Available;
use crate::conv::Opened;

/// Of the protocol
pub const VERSION: u64 = 3;
/// The oldest a server takes
pub const OLDEST: u64 = 2;

/// The service's stream names
pub const CHAT: &str = "chat";
pub const STATUS: &str = "status";

/// A frame's length at most: a transcript of a long conversation, or a
/// big tool result, fit with room to spare
pub const MAX_FRAME: usize = 64 << 20;

/// A frame of `msg` on `w`
pub fn write_frame(w: &mut (impl Write + ?Sized), msg: &[u8]) -> io::Result<()> {
    if msg.len() > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "message too large",
        ));
    }
    let mut buf = Vec::with_capacity(4 + msg.len());
    buf.extend_from_slice(&(msg.len() as u32).to_be_bytes());
    buf.extend_from_slice(msg);
    w.write_all(&buf)?;
    w.flush()
}

/// The next frame of `r`, None at the end of the stream
pub fn read_frame(r: &mut (impl Read + ?Sized)) -> io::Result<Option<Vec<u8>>> {
    let mut len = [0u8; 4];
    let mut got = 0;
    while got < 4 {
        match r.read(&mut len[got..]) {
            Ok(0) if got == 0 => return Ok(None),
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    let len = u32::from_be_bytes(len) as usize;
    if len > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "frame too large",
        ));
    }
    let mut buf = vec![0; len];
    r.read_exact(&mut buf)?;
    Ok(Some(buf))
}

/// What a server has, and how busy it is
#[derive(Debug, Clone, Default)]
pub struct Info {
    pub version: u64,
    /// the engine, as it describes itself
    pub place: String,
    pub load: Load,
    /// the models it has, loaded or loaded when a conversation asks
    pub models: Vec<Available>,
}

/// How busy a server is
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Load {
    /// conversations it takes at most
    pub slots: usize,
    /// those open
    pub busy: usize,
    /// those generating now
    pub running: usize,
    /// tokens per second of a conversation, lately: of a prompt, and of an
    /// answer; 0 when not measured yet
    pub prompt_tps: usize,
    pub gen_tps: usize,
}

/// The size of the conversation on the server
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct State {
    pub n_past: usize,
    pub n_tokens: usize,
    /// of the system prompt
    pub system: usize,
    /// tokens of its context
    pub context: usize,
}

/// From the client
#[derive(Debug, Clone)]
pub enum Request {
    /// first on every stream
    Hello {
        version: u64,
    },
    /// a conversation of a model (as [`super::models::pick`] finds it),
    /// with these options, from their system prompt
    Open(Box<(String, ChatOptions, SamplerConfig)>),
    User(String),
    Tools(Vec<String>),
    /// the turn being generated stops
    Stop,
    Count(Vec<String>),
    Reply {
        thinking: bool,
        max_tokens: usize,
    },
    Clear,
    Resize(usize),
    Reconfigure(Box<ChatOptions>),
    Status,
    /// the conversation is the session `id` of the client, kept at `level`
    /// (`full`, `tokens`, `none`) from now on; none: not kept. No reply.
    Session {
        id: Option<String>,
        level: String,
    },
    /// the conversation replaced by the session `id`'s, as kept, if it has
    /// `tokens` tokens; then kept at `level`
    Resume {
        id: String,
        level: String,
        tokens: usize,
    },
    /// messages written after the conversation, without generating
    Write(Vec<Message>),
}

/// From the server
#[derive(Debug, Clone)]
pub enum Reply {
    Hello(Info),
    /// the model of the conversation is being loaded: its `-m` name
    Loading(String),
    Opened(Opened, State),
    PromptDone,
    Thinking(String),
    ThinkingDone,
    Answer(String),
    /// the turn is over
    Done(TurnStats, State),
    Counts(Vec<usize>),
    /// a clear, resize or reconfigure done, with its news if it opened
    /// something
    Ok(Option<Opened>, State),
    Error {
        context_full: bool,
        message: String,
        state: State,
    },
    /// no room for another conversation
    Busy(String),
    Status(Load),
}

fn u(v: usize) -> u64 {
    v as u64
}

fn us(r: R<u64>) -> R<usize> {
    r.and_then(|v| usize::try_from(v).map_err(|_| Bad))
}

fn f(v: f32) -> u64 {
    v.to_bits() as u64
}

fn fs(r: R<u64>) -> R<f32> {
    r.and_then(|v| u32::try_from(v).map(f32::from_bits).map_err(|_| Bad))
}

fn effort_name(e: ReasoningEffort) -> &'static str {
    match e {
        ReasoningEffort::Low => "low",
        ReasoningEffort::Medium => "medium",
        ReasoningEffort::High => "high",
        ReasoningEffort::XHigh => "xhigh",
    }
}

/// A value written as a nested map
struct Nested<'a, T>(&'a T);

impl msgpack::Write for Nested<'_, ChatOptions> {
    fn write(&self, w: &mut Writer) {
        let o = self.0;
        let mut m = Fields::new(w);
        m.opt("system", &o.system)
            .field("tools", &o.tools)
            .field("thinking", &o.thinking)
            .field("effort", effort_name(o.effort))
            .field("max_tokens", &u(o.max_tokens))
            .field("context", &u(o.context))
            .opt("batch", &o.batch.map(u))
            .opt("draft", &o.draft.map(u))
            .field("lookup", &u(o.lookup))
            // left out when false, as vcode before it sent it
            .opt("builtin_format", &o.builtin_format.then_some(true));
    }
}

fn read_options(m: &Map<'_>) -> R<ChatOptions> {
    let effort: String = m.req("effort")?;
    Ok(ChatOptions {
        system: m.opt("system")?,
        tools: m.or_default("tools")?,
        thinking: m.req("thinking")?,
        effort: ReasoningEffort::parse(&effort).ok_or(Bad)?,
        max_tokens: us(m.req("max_tokens"))?,
        context: us(m.req("context"))?,
        batch: m.opt::<u64>("batch")?.map(|v| us(Ok(v))).transpose()?,
        draft: m.opt::<u64>("draft")?.map(|v| us(Ok(v))).transpose()?,
        lookup: us(m.req("lookup"))?,
        builtin_format: m.or_default("builtin_format")?,
    })
}

impl msgpack::Write for Nested<'_, SamplerConfig> {
    fn write(&self, w: &mut Writer) {
        let s = self.0;
        Fields::new(w)
            .field("temperature", &f(s.temperature))
            .field("top_k", &u(s.top_k))
            .field("top_p", &f(s.top_p))
            .field("min_p", &f(s.min_p))
            .field("presence_penalty", &f(s.presence_penalty))
            .field("repeat_penalty", &f(s.repeat_penalty))
            .field("repeat_last_n", &u(s.repeat_last_n))
            .field("seed", &s.seed);
    }
}

fn read_sampling(m: &Map<'_>) -> R<SamplerConfig> {
    Ok(SamplerConfig {
        temperature: fs(m.req("temperature"))?,
        top_k: us(m.req("top_k"))?,
        top_p: fs(m.req("top_p"))?,
        min_p: fs(m.req("min_p"))?,
        presence_penalty: fs(m.req("presence_penalty"))?,
        repeat_penalty: fs(m.req("repeat_penalty"))?,
        repeat_last_n: us(m.req("repeat_last_n"))?,
        seed: m.req("seed")?,
    })
}

impl msgpack::Write for Nested<'_, ToolCall> {
    fn write(&self, w: &mut Writer) {
        let c = self.0;
        let args: Vec<Vec<String>> = c
            .arguments
            .iter()
            .map(|(k, v)| vec![k.clone(), v.clone()])
            .collect();
        Fields::new(w).field("name", &c.name).field("args", &args);
    }
}

fn read_call(m: &Map<'_>) -> R<ToolCall> {
    let args: Vec<Vec<String>> = m.or_default("args")?;
    let arguments = args
        .into_iter()
        .map(|kv| match <[String; 2]>::try_from(kv) {
            Ok([k, v]) => Ok((k, v)),
            Err(_) => Err(Bad),
        })
        .collect::<R<_>>()?;
    Ok(ToolCall {
        name: m.req("name")?,
        arguments,
    })
}

impl msgpack::Write for Nested<'_, Message> {
    fn write(&self, w: &mut Writer) {
        match self.0 {
            Message::User(text) => {
                Fields::new(w).field("k", "user").field("text", text);
            }
            Message::Results(texts) => {
                Fields::new(w).field("k", "results").field("texts", texts);
            }
            Message::Answer(a) => {
                let calls: Vec<Nested<'_, ToolCall>> = a.calls.iter().map(Nested).collect();
                Fields::new(w)
                    .field("k", "answer")
                    .field("reasoning", &a.reasoning)
                    .field("text", &a.text)
                    .field("calls", &calls);
            }
        }
    }
}

fn read_message(m: &Map<'_>) -> R<Message> {
    let k: String = m.req("k")?;
    Ok(match k.as_str() {
        "user" => Message::User(m.req("text")?),
        "results" => Message::Results(m.or_default("texts")?),
        "answer" => {
            let calls: Vec<Map<'_>> = m.or_default("calls")?;
            Message::Answer(Answer {
                reasoning: m.or_default("reasoning")?,
                text: m.or_default("text")?,
                calls: calls.iter().map(read_call).collect::<R<_>>()?,
            })
        }
        _ => return Err(Bad),
    })
}

impl msgpack::Write for Nested<'_, TurnStats> {
    fn write(&self, w: &mut Writer) {
        let s = self.0;
        let calls: Vec<Nested<'_, ToolCall>> = s.tool_calls.iter().map(Nested).collect();
        Fields::new(w)
            .field("prompt", &u(s.prompt_tokens))
            .field("gen", &u(s.gen_tokens))
            .field("truncated", &s.truncated)
            .field("drafted", &u(s.drafted))
            .field("accepted", &u(s.accepted))
            .field("looked_up", &u(s.looked_up))
            .field("looked_up_accepted", &u(s.looked_up_accepted))
            .field("calls", &calls);
    }
}

fn read_stats(m: &Map<'_>) -> R<TurnStats> {
    let calls: Vec<Map<'_>> = m.or_default("calls")?;
    Ok(TurnStats {
        prompt_tokens: us(m.req("prompt"))?,
        gen_tokens: us(m.req("gen"))?,
        truncated: m.req("truncated")?,
        drafted: us(m.req("drafted"))?,
        accepted: us(m.req("accepted"))?,
        looked_up: us(m.req("looked_up"))?,
        looked_up_accepted: us(m.req("looked_up_accepted"))?,
        tool_calls: calls.iter().map(read_call).collect::<R<_>>()?,
    })
}

impl msgpack::Write for Nested<'_, State> {
    fn write(&self, w: &mut Writer) {
        let s = self.0;
        Fields::new(w)
            .field("n_past", &u(s.n_past))
            .field("n_tokens", &u(s.n_tokens))
            .field("system", &u(s.system))
            .field("context", &u(s.context));
    }
}

fn read_state(m: &Map<'_>) -> R<State> {
    let m: Map<'_> = m.req("state")?;
    Ok(State {
        n_past: us(m.req("n_past"))?,
        n_tokens: us(m.req("n_tokens"))?,
        system: us(m.req("system"))?,
        context: us(m.req("context"))?,
    })
}

impl msgpack::Write for Nested<'_, Opened> {
    fn write(&self, w: &mut Writer) {
        let o = self.0;
        Fields::new(w)
            .field("system", &u(o.system))
            .opt("processed_ms", &o.processed.map(|d| d.as_millis() as u64))
            .field("memory", &u(o.memory))
            .field("place", &o.place);
    }
}

fn read_opened(m: &Map<'_>) -> R<Opened> {
    Ok(Opened {
        system: us(m.req("system"))?,
        processed: m.opt::<u64>("processed_ms")?.map(Duration::from_millis),
        read: None,
        memory: us(m.req("memory"))?,
        place: m.or_default("place")?,
    })
}

impl msgpack::Write for Nested<'_, Load> {
    fn write(&self, w: &mut Writer) {
        let l = self.0;
        Fields::new(w)
            .field("slots", &u(l.slots))
            .field("busy", &u(l.busy))
            .field("running", &u(l.running))
            .field("prompt_tps", &u(l.prompt_tps))
            .field("gen_tps", &u(l.gen_tps));
    }
}

fn read_load(m: &Map<'_>) -> R<Load> {
    Ok(Load {
        slots: us(m.req("slots"))?,
        busy: us(m.req("busy"))?,
        running: us(m.req("running"))?,
        prompt_tps: us(m.or_default("prompt_tps"))?,
        gen_tps: us(m.or_default("gen_tps"))?,
    })
}

/// The message `t`, with its fields
impl msgpack::Write for Nested<'_, Available> {
    fn write(&self, w: &mut Writer) {
        let a = self.0;
        Fields::new(w)
            .field("spec", &a.spec)
            .field("name", &a.name)
            .field("file", &a.file)
            .field("bytes", &a.bytes)
            .field("max_context", &u(a.max_context))
            .field("sampling", &Nested(&a.sampling))
            .field("loaded", &a.loaded)
            .field("busy", &u(a.busy));
    }
}

fn read_model(m: &Map<'_>) -> R<Available> {
    Ok(Available {
        spec: m.req("spec")?,
        name: m.or_default("name")?,
        file: m.or_default("file")?,
        bytes: m.or_default("bytes")?,
        max_context: us(m.or_default("max_context"))?,
        sampling: match m.opt::<Map<'_>>("sampling")? {
            Some(s) => read_sampling(&s)?,
            None => SamplerConfig::default(),
        },
        loaded: m.or_default("loaded")?,
        busy: us(m.or_default("busy"))?,
    })
}

fn message(t: &str, fields: impl FnOnce(&mut Fields<'_>)) -> Vec<u8> {
    let mut w = Writer::default();
    fields(&mut Fields::tagged(&mut w, "t", t));
    w.buf
}

fn decode<'a>(buf: &'a [u8]) -> R<(&'a str, Map<'a>)> {
    let m: Map<'a> = Reader::whole(buf)?;
    Ok((m.tag("t")?, m))
}

impl Request {
    pub fn encode(&self) -> Vec<u8> {
        match self {
            Request::Hello { version } => message("hello", |m| {
                m.field("version", version);
            }),
            Request::Open(o) => message("open", |m| {
                m.field("model", &o.0)
                    .field("opts", &Nested(&o.1))
                    .field("sampling", &Nested(&o.2));
            }),
            Request::User(text) => message("user", |m| {
                m.field("text", text);
            }),
            Request::Tools(results) => message("tools", |m| {
                m.field("results", results);
            }),
            Request::Stop => message("stop", |_| {}),
            Request::Count(texts) => message("count", |m| {
                m.field("texts", texts);
            }),
            Request::Reply {
                thinking,
                max_tokens,
            } => message("reply", |m| {
                m.field("thinking", thinking)
                    .field("max_tokens", &u(*max_tokens));
            }),
            Request::Clear => message("clear", |_| {}),
            Request::Resize(n) => message("resize", |m| {
                m.field("context", &u(*n));
            }),
            Request::Reconfigure(o) => message("reconfigure", |m| {
                m.field("opts", &Nested(o.as_ref()));
            }),
            Request::Status => message("status", |_| {}),
            Request::Session { id, level } => message("session", |m| {
                m.opt("id", id).field("level", level);
            }),
            Request::Resume { id, level, tokens } => message("resume", |m| {
                m.field("id", id)
                    .field("level", level)
                    .field("tokens", &u(*tokens));
            }),
            Request::Write(messages) => message("write", |m| {
                m.field("messages", &messages.iter().map(Nested).collect::<Vec<_>>());
            }),
        }
    }

    pub fn decode(buf: &[u8]) -> R<Request> {
        let (t, m) = decode(buf)?;
        Ok(match t {
            "hello" => Request::Hello {
                version: m.req("version")?,
            },
            "open" => Request::Open(Box::new((
                m.or_default("model")?,
                read_options(&m.req("opts")?)?,
                read_sampling(&m.req("sampling")?)?,
            ))),
            "user" => Request::User(m.req("text")?),
            "tools" => Request::Tools(m.or_default("results")?),
            "stop" => Request::Stop,
            "count" => Request::Count(m.or_default("texts")?),
            "reply" => Request::Reply {
                thinking: m.req("thinking")?,
                max_tokens: us(m.req("max_tokens"))?,
            },
            "clear" => Request::Clear,
            "resize" => Request::Resize(us(m.req("context"))?),
            "reconfigure" => Request::Reconfigure(Box::new(read_options(&m.req("opts")?)?)),
            "status" => Request::Status,
            "session" => Request::Session {
                id: m.opt("id")?,
                level: m.req("level")?,
            },
            "resume" => Request::Resume {
                id: m.req("id")?,
                level: m.req("level")?,
                tokens: us(m.req("tokens"))?,
            },
            "write" => Request::Write(
                m.or_default::<Vec<Map<'_>>>("messages")?
                    .iter()
                    .map(read_message)
                    .collect::<R<_>>()?,
            ),
            _ => return Err(Bad),
        })
    }
}

impl Reply {
    pub fn encode(&self) -> Vec<u8> {
        match self {
            Reply::Hello(i) => message("hello", |m| {
                m.field("version", &i.version)
                    .field("place", &i.place)
                    .field("load", &Nested(&i.load))
                    .field("models", &i.models.iter().map(Nested).collect::<Vec<_>>());
            }),
            Reply::Loading(spec) => message("loading", |m| {
                m.field("model", spec);
            }),
            Reply::Opened(o, s) => message("opened", |m| {
                m.field("opened", &Nested(o)).field("state", &Nested(s));
            }),
            Reply::PromptDone => message("prompt_done", |_| {}),
            Reply::Thinking(t) => message("thinking", |m| {
                m.field("text", t);
            }),
            Reply::ThinkingDone => message("thinking_done", |_| {}),
            Reply::Answer(t) => message("answer", |m| {
                m.field("text", t);
            }),
            Reply::Done(stats, s) => message("done", |m| {
                m.field("stats", &Nested(stats)).field("state", &Nested(s));
            }),
            Reply::Counts(n) => message("counts", |m| {
                m.field("n", &n.iter().map(|&n| u(n)).collect::<Vec<_>>());
            }),
            Reply::Ok(o, s) => message("ok", |m| {
                m.opt("opened", &o.as_ref().map(Nested))
                    .field("state", &Nested(s));
            }),
            Reply::Error {
                context_full,
                message: text,
                state,
            } => message("error", |m| {
                m.field("context_full", context_full)
                    .field("message", text)
                    .field("state", &Nested(state));
            }),
            Reply::Busy(why) => message("busy", |m| {
                m.field("why", why);
            }),
            Reply::Status(l) => message("status", |m| {
                m.field("load", &Nested(l));
            }),
        }
    }

    pub fn decode(buf: &[u8]) -> R<Reply> {
        let (t, m) = decode(buf)?;
        Ok(match t {
            "hello" => Reply::Hello(Info {
                version: m.req("version")?,
                place: m.or_default("place")?,
                load: read_load(&m.req("load")?)?,
                models: m
                    .opt::<Vec<Map<'_>>>("models")?
                    .unwrap_or_default()
                    .iter()
                    .map(read_model)
                    .collect::<R<_>>()?,
            }),
            "loading" => Reply::Loading(m.or_default("model")?),
            "opened" => Reply::Opened(read_opened(&m.req("opened")?)?, read_state(&m)?),
            "prompt_done" => Reply::PromptDone,
            "thinking" => Reply::Thinking(m.req("text")?),
            "thinking_done" => Reply::ThinkingDone,
            "answer" => Reply::Answer(m.req("text")?),
            "done" => Reply::Done(read_stats(&m.req("stats")?)?, read_state(&m)?),
            "counts" => Reply::Counts(
                m.or_default::<Vec<u64>>("n")?
                    .into_iter()
                    .map(|n| us(Ok(n)))
                    .collect::<R<_>>()?,
            ),
            "ok" => Reply::Ok(
                m.opt::<Map<'_>>("opened")?
                    .map(|o| read_opened(&o))
                    .transpose()?,
                read_state(&m)?,
            ),
            "error" => Reply::Error {
                context_full: m.or_default("context_full")?,
                message: m.or_default("message")?,
                state: read_state(&m)?,
            },
            "busy" => Reply::Busy(m.or_default("why")?),
            "status" => Reply::Status(read_load(&m.req("load")?)?),
            _ => return Err(Bad),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts() -> ChatOptions {
        ChatOptions {
            system: Some("you are a coding agent".into()),
            thinking: false,
            effort: ReasoningEffort::Low,
            max_tokens: 1234,
            context: 65536,
            batch: None,
            draft: Some(3),
            lookup: 7,
            tools: vec!["{\"type\": \"function\"}".into()],
            builtin_format: true,
        }
    }

    #[test]
    fn requests_round_trip() {
        let sampling = SamplerConfig {
            temperature: 0.6,
            seed: u64::MAX,
            ..SamplerConfig::default()
        };
        let all = [
            Request::Hello { version: VERSION },
            Request::Open(Box::new(("Qwen3.5-4B".into(), opts(), sampling))),
            Request::User("héllo\n".into()),
            Request::Tools(vec!["a".into(), String::new()]),
            Request::Stop,
            Request::Count(vec!["x".into()]),
            Request::Reply {
                thinking: true,
                max_tokens: 2048,
            },
            Request::Clear,
            Request::Resize(1 << 20),
            Request::Reconfigure(Box::new(opts())),
            Request::Status,
            Request::Session {
                id: Some("20261210-143012-k3f9".into()),
                level: "full".into(),
            },
            Request::Session {
                id: None,
                level: "none".into(),
            },
            Request::Resume {
                id: "20261210-143012-k3f9".into(),
                level: "tokens".into(),
                tokens: 77_000,
            },
            Request::Write(vec![
                Message::User("hi".into()),
                Message::Answer(Answer {
                    reasoning: "hm".into(),
                    text: String::new(),
                    calls: vec![ToolCall {
                        name: "read_file".into(),
                        arguments: vec![("path".into(), "a.rs".into())],
                    }],
                }),
                Message::Results(vec!["fn main() {}".into()]),
                Message::Answer(Answer::default()),
            ]),
        ];
        for r in all {
            let back = Request::decode(&r.encode()).expect("decodes");
            assert_eq!(format!("{r:?}"), format!("{back:?}"));
        }
    }

    #[test]
    fn replies_round_trip() {
        let state = State {
            n_past: 10,
            n_tokens: 12,
            system: 5,
            context: 4096,
        };
        let stats = TurnStats {
            prompt_tokens: 3,
            gen_tokens: 4,
            truncated: true,
            tool_calls: vec![ToolCall {
                name: "read_file".into(),
                arguments: vec![("path".into(), "src/main.rs".into())],
            }],
            ..Default::default()
        };
        let opened = Opened {
            system: 5,
            processed: Some(Duration::from_millis(1500)),
            read: None,
            memory: 1 << 30,
            place: "metal".into(),
        };
        let all = [
            Reply::Hello(Info {
                version: VERSION,
                place: "metal".into(),
                load: Load {
                    slots: 4,
                    busy: 1,
                    running: 1,
                    prompt_tps: 700,
                    gen_tps: 90,
                },
                models: vec![Available {
                    spec: "hf.co/unsloth/Qwen3.5-4B-GGUF:Q8_0".into(),
                    name: "Qwen3.5-4B".into(),
                    file: "Qwen3.5-4B-Q8_0.gguf".into(),
                    bytes: 4_500_000_000,
                    max_context: 262144,
                    sampling: SamplerConfig::default(),
                    loaded: true,
                    busy: 1,
                }],
            }),
            Reply::Loading("hf.co/unsloth/Qwen3.5-4B-GGUF:Q8_0".into()),
            Reply::Opened(opened.clone(), state),
            Reply::PromptDone,
            Reply::Thinking("hmm".into()),
            Reply::ThinkingDone,
            Reply::Answer("yes".into()),
            Reply::Done(stats, state),
            Reply::Counts(vec![1, 2, 3]),
            Reply::Ok(Some(opened), state),
            Reply::Ok(None, state),
            Reply::Error {
                context_full: true,
                message: "full".into(),
                state,
            },
            Reply::Busy("4 of 4".into()),
            Reply::Status(Load::default()),
        ];
        for r in all {
            let back = Reply::decode(&r.encode()).expect("decodes");
            assert_eq!(format!("{r:?}"), format!("{back:?}"));
        }
    }

    #[test]
    fn frames() {
        let mut buf = Vec::new();
        write_frame(&mut buf, b"abc").unwrap();
        write_frame(&mut buf, b"").unwrap();
        let mut r = &buf[..];
        assert_eq!(read_frame(&mut r).unwrap().as_deref(), Some(&b"abc"[..]));
        assert_eq!(read_frame(&mut r).unwrap().as_deref(), Some(&b""[..]));
        assert!(read_frame(&mut r).unwrap().is_none());
        // cut in the length
        let mut r = &buf[..2];
        assert!(read_frame(&mut r).is_err());
        // too large
        let mut r = &[0xff, 0xff, 0xff, 0xff][..];
        assert!(read_frame(&mut r).is_err());
    }

    #[test]
    fn garbage_refused() {
        assert!(Request::decode(b"\x81\xa1t\xa4nope").is_err());
        assert!(Reply::decode(&[0xc1]).is_err());
        assert!(Request::decode(&message("resize", |_| {})).is_err());
    }
}
