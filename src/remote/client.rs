//! A conversation on a vcode server: the tool loop stays here, the chat is
//! there. Each request waits for its reply; during a turn, the events are
//! given as they come, and a thread watches for the user stopping it.

use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use biv::chat::{ChatOptions, Event, Message, TurnStats};
use biv::sampler::SamplerConfig;

use super::wire::{self, Info, Reply, Request, State};
use crate::conv::{self, Conversation, Opened};
use crate::session::Level;

/// How often a turn checks whether it was stopped
const STOP_POLL: Duration = Duration::from_millis(30);

type Writer = Arc<Mutex<Box<dyn Write + Send>>>;

pub struct RemoteChat {
    /// the server's name, as shown
    pub server: String,
    reader: Box<dyn Read + Send>,
    writer: Writer,
    opts: ChatOptions,
    state: State,
    /// the reply settings to send before the next turn
    reply: Option<(bool, usize)>,
    /// the stream failed: everything fails from then on
    lost: Option<String>,
    /// the session the server keeps it as, as last told
    kept: Option<(String, Level)>,
    /// the server's protocol version
    version: u64,
}

fn send(w: &Writer, r: &Request) -> io::Result<()> {
    let mut w = w.lock().unwrap_or_else(|e| e.into_inner());
    wire::write_frame(&mut *w, &r.encode())
}

/// A stream's first exchange: the server's info
pub fn hello(reader: &mut dyn Read, writer: &mut dyn Write) -> Result<Info, conv::Error> {
    let io = |e: io::Error| conv::Error::Other(e.to_string());
    wire::write_frame(
        writer,
        &Request::Hello {
            version: wire::VERSION,
        }
        .encode(),
    )
    .map_err(io)?;
    match read(reader)? {
        Reply::Hello(info) => Ok(info),
        Reply::Busy(why) => Err(conv::Error::Other(why)),
        _ => Err(conv::Error::Other("unexpected answer to hello".into())),
    }
}

fn read(reader: &mut dyn Read) -> Result<Reply, conv::Error> {
    match wire::read_frame(reader) {
        Ok(Some(f)) => Reply::decode(&f).map_err(|_| conv::Error::Other("malformed reply".into())),
        Ok(None) => Err(conv::Error::Other("the server closed the stream".into())),
        Err(e) => Err(conv::Error::Other(e.to_string())),
    }
}

/// Why opening failed: the server is busy, or something else
#[derive(Debug)]
pub enum OpenError {
    Busy(String),
    Failed(conv::Error),
}

impl std::fmt::Display for OpenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OpenError::Busy(why) => write!(f, "busy: {why}"),
            OpenError::Failed(e) => e.fmt(f),
        }
    }
}

impl RemoteChat {
    /// A conversation with `opts` on the server at the other end of a stream
    /// whose hello is done
    pub fn open(
        server: String,
        version: u64,
        mut reader: Box<dyn Read + Send>,
        writer: Box<dyn Write + Send>,
        model: &str,
        opts: ChatOptions,
        sampling: SamplerConfig,
    ) -> Result<(RemoteChat, Opened), OpenError> {
        let writer: Writer = Arc::new(Mutex::new(writer));
        let open = Request::Open(Box::new((model.to_string(), opts.clone(), sampling)));
        send(&writer, &open).map_err(|e| OpenError::Failed(conv::Error::Other(e.to_string())))?;
        // the model may be loaded first
        let mut reply = read(&mut *reader).map_err(OpenError::Failed)?;
        while let Reply::Loading(_) = reply {
            reply = read(&mut *reader).map_err(OpenError::Failed)?;
        }
        match reply {
            Reply::Opened(mut opened, state) => {
                opened.place = format!("{server}: {}", opened.place);
                let mut chat = RemoteChat {
                    server,
                    reader,
                    writer,
                    opts,
                    state,
                    reply: None,
                    lost: None,
                    kept: None,
                    version,
                };
                chat.sync();
                Ok((chat, opened))
            }
            Reply::Busy(why) => Err(OpenError::Busy(why)),
            Reply::Error { message, .. } => Err(OpenError::Failed(conv::Error::Other(message))),
            _ => Err(OpenError::Failed(conv::Error::Other(
                "unexpected answer to open".into(),
            ))),
        }
    }

    /// The context as the server has it: it may cap what was asked
    fn sync(&mut self) {
        if self.state.context > 0 {
            self.opts.context = self.state.context;
        }
    }

    fn set_state(&mut self, state: State) {
        self.state = state;
        self.sync();
    }

    fn lost(&mut self, e: impl std::fmt::Display) -> conv::Error {
        let why = format!("lost the server {}: {e}", self.server);
        self.lost = Some(why.clone());
        conv::Error::Other(why)
    }

    fn check(&self) -> Result<(), conv::Error> {
        match &self.lost {
            Some(why) => Err(conv::Error::Other(why.clone())),
            None => Ok(()),
        }
    }

    /// A request answered by one reply
    fn call(&mut self, r: &Request) -> Result<Reply, conv::Error> {
        self.check()?;
        if let Err(e) = send(&self.writer, r) {
            return Err(self.lost(e));
        }
        match read(&mut *self.reader) {
            Ok(Reply::Error {
                context_full,
                message,
                state,
            }) => {
                self.set_state(state);
                Err(if context_full {
                    conv::Error::ContextFull
                } else {
                    conv::Error::Other(message)
                })
            }
            Ok(r) => Ok(r),
            Err(e) => Err(self.lost(e)),
        }
    }

    /// Whether the server keeps sessions and writes conversations: from
    /// version 3
    fn sessions(&self) -> Result<(), conv::Error> {
        if self.version < 3 {
            return Err(conv::Error::Other(
                "an older vcode serves there, which keeps no sessions".into(),
            ));
        }
        Ok(())
    }

    /// A request answered by `ok`
    fn done(&mut self, r: &Request) -> Result<Option<Opened>, conv::Error> {
        match self.call(r)? {
            Reply::Ok(opened, state) => {
                self.set_state(state);
                Ok(opened)
            }
            _ => Err(self.lost("unexpected reply")),
        }
    }
}

impl Conversation for RemoteChat {
    fn opts(&self) -> &ChatOptions {
        &self.opts
    }

    fn turn(
        &mut self,
        input: conv::Input<'_>,
        on_event: &mut dyn FnMut(Event<'_>),
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<TurnStats, conv::Error> {
        self.check()?;
        let req = match input {
            conv::Input::User(t) => Request::User(t.to_string()),
            conv::Input::Tools(r) => Request::Tools(r.to_vec()),
        };
        let sent = (|| {
            if let Some((thinking, max_tokens)) = self.reply.take() {
                send(
                    &self.writer,
                    &Request::Reply {
                        thinking,
                        max_tokens,
                    },
                )?;
            }
            send(&self.writer, &req)
        })();
        if let Err(e) = sent {
            return Err(self.lost(e));
        }
        let over = AtomicBool::new(false);
        let writer = self.writer.clone();
        let reader = &mut self.reader;
        let result = std::thread::scope(|s| {
            // the user's stop, passed on
            s.spawn(|| {
                while !over.load(Ordering::SeqCst) {
                    if stop() {
                        let _ = send(&writer, &Request::Stop);
                        return;
                    }
                    std::thread::sleep(STOP_POLL);
                }
            });
            let r = loop {
                match read(&mut **reader) {
                    Ok(Reply::PromptDone) => on_event(Event::PromptDone),
                    Ok(Reply::Thinking(t)) => on_event(Event::Thinking(&t)),
                    Ok(Reply::ThinkingDone) => on_event(Event::ThinkingDone),
                    Ok(Reply::Answer(t)) => on_event(Event::Answer(&t)),
                    Ok(r) => break Ok(r),
                    Err(e) => break Err(e),
                }
            };
            over.store(true, Ordering::SeqCst);
            r
        });
        match result {
            Ok(Reply::Done(stats, state)) => {
                self.set_state(state);
                Ok(stats)
            }
            Ok(Reply::Error {
                context_full,
                message,
                state,
            }) => {
                self.set_state(state);
                Err(if context_full {
                    conv::Error::ContextFull
                } else {
                    conv::Error::Other(message)
                })
            }
            Ok(_) => Err(self.lost("unexpected reply")),
            Err(e) => Err(self.lost(e)),
        }
    }

    fn n_past(&self) -> usize {
        self.state.n_past
    }

    fn n_tokens(&self) -> usize {
        self.state.n_tokens
    }

    fn n_system(&self) -> usize {
        self.state.system
    }

    fn count(&mut self, texts: &[&str]) -> Vec<usize> {
        let req = Request::Count(texts.iter().map(|t| t.to_string()).collect());
        match self.call(&req) {
            Ok(Reply::Counts(n)) if n.len() == texts.len() => n,
            // a guess, as the turn that follows will fail anyway
            _ => texts.iter().map(|t| t.len() / 3).collect(),
        }
    }

    fn set_reply(&mut self, thinking: bool, max_tokens: usize) {
        self.opts.thinking = thinking;
        self.opts.max_tokens = max_tokens;
        self.reply = Some((thinking, max_tokens));
    }

    fn clear(&mut self) -> Result<(), conv::Error> {
        self.done(&Request::Clear).map(|_| ())
    }

    fn resize(&mut self, context: usize) -> Result<(), conv::Error> {
        self.done(&Request::Resize(context)).map(|_| ())
    }

    fn write(&mut self, messages: &[Message]) -> Result<usize, conv::Error> {
        self.sessions()?;
        let before = self.state.n_tokens;
        self.done(&Request::Write(messages.to_vec()))?;
        Ok(self.state.n_tokens.saturating_sub(before))
    }

    fn keep(&mut self, id: Option<&str>, level: Level) {
        let now = id.map(|id| (id.to_string(), level));
        if self.version < 3 || now == self.kept || self.check().is_err() {
            return;
        }
        let req = Request::Session {
            id: id.map(str::to_string),
            level: level.name().into(),
        };
        if let Err(e) = send(&self.writer, &req) {
            self.lost(e);
            return;
        }
        self.kept = now;
    }

    fn resume_kept(&mut self, id: &str, level: Level, tokens: usize) -> Result<(), conv::Error> {
        self.sessions()?;
        self.done(&Request::Resume {
            id: id.to_string(),
            level: level.name().into(),
            tokens,
        })?;
        self.kept = Some((id.to_string(), level));
        Ok(())
    }

    fn server(&self) -> Option<&str> {
        Some(&self.server)
    }

    fn reconfigure(&mut self, opts: ChatOptions) -> Result<Opened, conv::Error> {
        let opened = self.done(&Request::Reconfigure(Box::new(opts.clone())))?;
        self.opts = ChatOptions {
            context: self.opts.context,
            ..opts
        };
        Ok(opened.unwrap_or_default())
    }
}
