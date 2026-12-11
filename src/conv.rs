//! Conversations with the model, wherever it runs.
//!
//! The agent's tool loop only needs a conversation that takes a message (or
//! the results of the last calls) and streams an answer back, with the calls
//! it makes as data. [`Conversation`] is that: [`LocalChat`] is a chat on the
//! engine of this process; a conversation on a vcode server is another.
//! The tools always run here (or in the sandbox): only text goes to the
//! model, and its calls come back.
//!
//! The system prompt of each kind of conversation (the main agent's, the
//! pilot's, each role's) is processed once and saved: [`Prefixes`] keeps
//! them, by their system prompt and tools, and every conversation that
//! starts with the same ones starts from the saved prefix. With a directory
//! for them ([`Prefixes::on_disk`]), they are kept there too: the next
//! vcode starts from them (see [`crate::state`]).

use std::path::PathBuf;

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use biv::chat::{Chat, ChatOptions, Event, Message, Prefix, TurnStats};
use biv::engine::Engine;
use biv::sampler::{Sampler, SamplerConfig};
use biv::state::{Checkpoint, Rows};
use biv::tokenizer::{TokenId, Tokenizer};
use biv::transcript::Transcript;

use crate::session::Level;

use crate::state;

/// What is given to the model
#[derive(Clone, Copy)]
pub enum Input<'a> {
    User(&'a str),
    /// the results of the calls of the last answer, in their order
    Tools(&'a [String]),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// the message doesn't fit in what is left of the context
    ContextFull,
    Other(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::ContextFull => f.write_str("the context is full"),
            Error::Other(s) => f.write_str(s),
        }
    }
}

impl From<biv::Error> for Error {
    fn from(e: biv::Error) -> Error {
        match e {
            biv::Error::ContextFull { .. } => Error::ContextFull,
            e => Error::Other(e.to_string()),
        }
    }
}

impl From<String> for Error {
    fn from(s: String) -> Error {
        Error::Other(s)
    }
}

impl From<&str> for Error {
    fn from(s: &str) -> Error {
        Error::Other(s.into())
    }
}

/// How a conversation started, or its system prompt changed
#[derive(Debug, Clone, Default)]
pub struct Opened {
    /// tokens of the system prompt (and tools)
    pub system: usize,
    /// the time it took to process them, None if they were saved already
    pub processed: Option<Duration>,
    /// the time it took to read their state back from the disk instead
    pub read: Option<Duration>,
    /// bytes of the session
    pub memory: usize,
    /// where it runs, as shown: the engine's description, or a server's name
    pub place: String,
}

/// A conversation with the model: its context, and the system prompt it
/// goes back to when cleared
pub trait Conversation {
    /// The options it runs with
    fn opts(&self) -> &ChatOptions;

    /// One turn of the model: the prompt processed, the answer streamed
    /// through `on_event` (calls included), `stop` polled between tokens (or
    /// watched from another thread)
    fn turn(
        &mut self,
        input: Input<'_>,
        on_event: &mut dyn FnMut(Event<'_>),
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<TurnStats, Error>;

    /// Tokens processed
    fn n_past(&self) -> usize;

    /// Tokens of the conversation, those to process with the next message
    /// included
    fn n_tokens(&self) -> usize;

    /// Tokens of the system prompt, where the conversation starts
    fn n_system(&self) -> usize;

    /// The tokens each of `texts` takes
    fn count(&mut self, texts: &[&str]) -> Vec<usize>;

    /// Whether the model reasons, and the tokens of an answer at most, for
    /// the next turns
    fn set_reply(&mut self, thinking: bool, max_tokens: usize);

    /// Back to the system prompt alone
    fn clear(&mut self) -> Result<(), Error>;

    /// The conversation in a context of `context` tokens, processed again;
    /// unchanged when that fails, if it can be
    fn resize(&mut self, context: usize) -> Result<(), Error>;

    /// Another system prompt and tools (`opts`), in a new conversation; the
    /// old one, cleared, when that fails
    fn reconfigure(&mut self, opts: ChatOptions) -> Result<Opened, Error>;

    /// The conversation as the model's tokens, to [`Conversation::restore`]
    /// it later: None when they are on a server
    fn transcript(&self) -> Option<Transcript> {
        None
    }

    /// Replace the conversation with `transcript`'s, its tokens processed
    /// again: unchanged when that fails
    fn restore(&mut self, _transcript: &Transcript) -> Result<(), Error> {
        Err(Error::Other(
            "a conversation on a vcode server can't be restored yet".into(),
        ))
    }

    /// `messages` written after the conversation as this model's template
    /// writes them, and processed, without generating (see biv's
    /// `Chat::write`): the tokens processed
    fn write(&mut self, _messages: &[Message]) -> Result<usize, Error> {
        Err(Error::Other("this conversation can't be written".into()))
    }

    /// The session it is kept as on its vcode server, from now on: `id` at
    /// `level`, or none. Nothing here, where vcode keeps it.
    fn keep(&mut self, _id: Option<&str>, _level: Level) {}

    /// The conversation replaced by the session `id`'s, as its vcode server
    /// keeps it, if it has `tokens` tokens there; kept at `level` from then
    fn resume_kept(&mut self, _id: &str, _level: Level, _tokens: usize) -> Result<(), Error> {
        Err(Error::Other("not on a vcode server".into()))
    }

    /// The vcode server it is on, as shown: None here
    fn server(&self) -> Option<&str> {
        None
    }

    /// What its state in parts depends on (see biv's `Engine::state_id`):
    /// None when it can't be copied out, as on a server
    fn state_id(&self) -> Option<String> {
        None
    }

    /// The tokens a new conversation starts with: its system prompt and tools
    fn opening_tokens(&self) -> Result<Vec<TokenId>, Error> {
        Err(NO_STATE.into())
    }

    /// The rows of the tokens `from..to` of its state
    fn state_rows(&self, _from: usize, _to: usize) -> Result<Rows, Error> {
        Err(NO_STATE.into())
    }

    /// The rest of its state, after the tokens processed
    fn checkpoint(&self) -> Result<Checkpoint, Error> {
        Err(NO_STATE.into())
    }

    /// Replace the conversation with `transcript`'s, its state read back
    /// from `rows` and `checkpoint` (see biv's `Chat::restore_state`)
    fn restore_state(
        &mut self,
        _transcript: &Transcript,
        _rows: &mut dyn Iterator<Item = Result<Rows, biv::Error>>,
        _checkpoint: Checkpoint,
    ) -> Result<(), Error> {
        Err(NO_STATE.into())
    }
}

const NO_STATE: &str = "this conversation's state can't be copied out";

/// The system prompts processed, by system prompt and tools
type Key = (Option<String>, Vec<String>);

/// The saved system prompts of an engine's conversations, shared by its
/// threads, and the directory where they are kept for the next vcode
#[derive(Clone, Default)]
pub struct Prefixes(Arc<Mutex<HashMap<Key, Arc<Prefix>>>>, Option<PathBuf>);

/// How a conversation's system prompt came to be: processed, read back
/// from the disk, or neither (saved in memory)
#[derive(Debug, Clone, Copy, Default)]
struct Started {
    processed: Option<Duration>,
    read: Option<Duration>,
}

impl Prefixes {
    /// Kept in `dir` too, and read from there first
    pub fn on_disk(dir: PathBuf) -> Prefixes {
        Prefixes(Arc::default(), Some(dir))
    }

    /// Tokens of the system prompt of conversations with `opts`, if one was
    /// processed
    pub fn n_system(&self, opts: &ChatOptions) -> Option<usize> {
        let map = self.0.lock().unwrap_or_else(|e| e.into_inner());
        map.get(&(opts.system.clone(), opts.tools.clone()))
            .map(|p| p.n_past())
    }

    /// The prefix of `chat`'s system prompt and tools, processed on it if
    /// it is the first (or read back from the disk), then restored
    fn start(&self, chat: &mut Chat<'_>) -> Result<(Arc<Prefix>, Started), Error> {
        let key = (chat.opts.system.clone(), chat.opts.tools.clone());
        // held while processing: tasks of the same role starting together
        // wait for the first, rather than processing it each
        let mut map = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = map.get(&key) {
            let p = p.clone();
            drop(map);
            chat.restore(&p)?;
            return Ok((p, Started::default()));
        }
        let t = Instant::now();
        let mut started = Started::default();
        let read = self
            .1
            .as_ref()
            .is_some_and(|dir| state::load_prefix(&mut ChatRef(chat), dir));
        if read {
            started.read = Some(t.elapsed());
        } else {
            chat.reset()?;
        }
        // nothing processed when it was read back
        let p = Arc::new(chat.save()?);
        if !read {
            started.processed = Some(t.elapsed());
            if let Some(dir) = &self.1 {
                // a cache: a failure only costs the next start the time
                let _ = state::save_prefix(&ChatRef(chat), dir);
            }
        }
        map.insert(key, p.clone());
        Ok((p, started))
    }
}

/// A chat as a [`Conversation`], for the state's functions
struct ChatRef<'a, 'm>(&'a mut Chat<'m>);

impl Conversation for ChatRef<'_, '_> {
    fn opts(&self) -> &ChatOptions {
        &self.0.opts
    }

    fn turn(
        &mut self,
        _: Input<'_>,
        _: &mut dyn FnMut(Event<'_>),
        _: &(dyn Fn() -> bool + Sync),
    ) -> Result<TurnStats, Error> {
        unreachable!("only the state")
    }

    fn n_past(&self) -> usize {
        self.0.n_past()
    }

    fn n_tokens(&self) -> usize {
        self.0.n_tokens()
    }

    fn n_system(&self) -> usize {
        self.0.n_past()
    }

    fn count(&mut self, _: &[&str]) -> Vec<usize> {
        Vec::new()
    }

    fn set_reply(&mut self, _: bool, _: usize) {}

    fn clear(&mut self) -> Result<(), Error> {
        Ok(self.0.reset()?)
    }

    fn resize(&mut self, _: usize) -> Result<(), Error> {
        unreachable!("only the state")
    }

    fn reconfigure(&mut self, _: ChatOptions) -> Result<Opened, Error> {
        unreachable!("only the state")
    }

    fn transcript(&self) -> Option<Transcript> {
        Some(self.0.transcript())
    }

    fn state_id(&self) -> Option<String> {
        self.0.state_id()
    }

    fn opening_tokens(&self) -> Result<Vec<TokenId>, Error> {
        Ok(self.0.opening_tokens()?)
    }

    fn state_rows(&self, from: usize, to: usize) -> Result<Rows, Error> {
        Ok(self.0.state_rows(from, to)?)
    }

    fn checkpoint(&self) -> Result<Checkpoint, Error> {
        Ok(self.0.checkpoint()?)
    }

    fn restore_state(
        &mut self,
        transcript: &Transcript,
        rows: &mut dyn Iterator<Item = Result<Rows, biv::Error>>,
        checkpoint: Checkpoint,
    ) -> Result<(), Error> {
        Ok(self.0.restore_state(transcript, rows, checkpoint)?)
    }
}

/// Where local conversations are made: an engine of this process
#[derive(Clone)]
pub struct Local<'m> {
    pub engine: &'m dyn Engine,
    pub tok: &'m Tokenizer,
    pub prefixes: Prefixes,
}

impl<'m> Local<'m> {
    /// A conversation with `opts`, from its saved system prompt
    pub fn open(
        &self,
        opts: ChatOptions,
        sampling: SamplerConfig,
    ) -> Result<(LocalChat<'m>, Opened), Error> {
        let mut chat = Chat::new(self.engine, self.tok, opts)?;
        let (prefix, started) = self.prefixes.start(&mut chat)?;
        let opened = Opened {
            system: prefix.n_past(),
            processed: started.processed,
            read: started.read,
            memory: chat.memory().allocated(),
            place: self.engine.description(),
        };
        let chat = LocalChat {
            chat,
            sampler: Sampler::new(sampling),
            prefix,
            tok: self.tok,
            prefixes: self.prefixes.clone(),
        };
        Ok((chat, opened))
    }
}

/// A conversation on an engine of this process
pub struct LocalChat<'m> {
    chat: Chat<'m>,
    sampler: Sampler,
    /// the system prompt
    prefix: Arc<Prefix>,
    tok: &'m Tokenizer,
    prefixes: Prefixes,
}

impl Conversation for LocalChat<'_> {
    fn opts(&self) -> &ChatOptions {
        &self.chat.opts
    }

    fn turn(
        &mut self,
        input: Input<'_>,
        on_event: &mut dyn FnMut(Event<'_>),
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<TurnStats, Error> {
        let r = match input {
            Input::User(text) => self.chat.send(text, &mut self.sampler, on_event, stop),
            Input::Tools(results) => {
                self.chat
                    .send_tool_responses(results, &mut self.sampler, on_event, stop)
            }
        };
        Ok(r?)
    }

    fn n_past(&self) -> usize {
        self.chat.n_past()
    }

    fn n_tokens(&self) -> usize {
        self.chat.n_tokens()
    }

    fn n_system(&self) -> usize {
        self.prefix.n_past()
    }

    fn count(&mut self, texts: &[&str]) -> Vec<usize> {
        texts.iter().map(|t| self.tok.encode(t).len()).collect()
    }

    fn set_reply(&mut self, thinking: bool, max_tokens: usize) {
        self.chat.opts.thinking = thinking;
        self.chat.opts.max_tokens = max_tokens;
    }

    fn clear(&mut self) -> Result<(), Error> {
        Ok(self.chat.restore(&self.prefix)?)
    }

    fn resize(&mut self, context: usize) -> Result<(), Error> {
        let old = self.chat.opts.context;
        // only the system prompt: restored, rather than processed again
        let fresh = self.chat.n_tokens() <= self.prefix.n_past();
        let transcript = self.chat.transcript();
        // the state copied out, to be put back rather than processed again
        let mut parts = if fresh { None } else { self.state_parts().ok() };
        let prefix = &self.prefix;
        let mut renew = |chat: &mut Chat, context: usize| -> Result<(), Error> {
            chat.opts.context = context;
            chat.reset()?;
            if fresh {
                chat.restore(prefix)?;
            } else if let Some((rows, cp)) = parts.take()
                && chat
                    .restore_state(&transcript, rows.into_iter().map(Ok), cp)
                    .is_ok()
            {
            } else {
                chat.restore_transcript(&transcript)?;
            }
            Ok(())
        };
        let Err(e) = renew(&mut self.chat, context) else {
            return Ok(());
        };
        match renew(&mut self.chat, old) {
            Ok(()) => Err(Error::Other(format!("context of {context} tokens: {e}"))),
            Err(e2) => Err(Error::Other(format!(
                "context of {context} tokens: {e}; restoring the conversation: {e2}; /clear to go on"
            ))),
        }
    }

    fn reconfigure(&mut self, opts: ChatOptions) -> Result<Opened, Error> {
        let old = std::mem::replace(&mut self.chat.opts, opts);
        match self.prefixes.start(&mut self.chat) {
            Ok((prefix, started)) => {
                self.prefix = prefix;
                Ok(Opened {
                    system: self.prefix.n_past(),
                    processed: started.processed,
                    read: started.read,
                    memory: self.chat.memory().allocated(),
                    place: String::new(),
                })
            }
            Err(e) => {
                self.chat.opts = old;
                let _ = self.chat.restore(&self.prefix);
                Err(e)
            }
        }
    }

    fn transcript(&self) -> Option<Transcript> {
        Some(self.chat.transcript())
    }

    fn restore(&mut self, transcript: &Transcript) -> Result<(), Error> {
        Ok(self.chat.restore_transcript(transcript)?)
    }

    fn write(&mut self, messages: &[Message]) -> Result<usize, Error> {
        Ok(self.chat.write(messages)?)
    }

    fn state_id(&self) -> Option<String> {
        self.chat.state_id()
    }

    fn opening_tokens(&self) -> Result<Vec<TokenId>, Error> {
        Ok(self.chat.opening_tokens()?)
    }

    fn state_rows(&self, from: usize, to: usize) -> Result<Rows, Error> {
        Ok(self.chat.state_rows(from, to)?)
    }

    fn checkpoint(&self) -> Result<Checkpoint, Error> {
        Ok(self.chat.checkpoint()?)
    }

    fn restore_state(
        &mut self,
        transcript: &Transcript,
        rows: &mut dyn Iterator<Item = Result<Rows, biv::Error>>,
        checkpoint: Checkpoint,
    ) -> Result<(), Error> {
        Ok(self.chat.restore_state(transcript, rows, checkpoint)?)
    }
}

impl LocalChat<'_> {
    /// The conversation's whole state, copied out
    fn state_parts(&self) -> Result<(Vec<Rows>, Checkpoint), Error> {
        let n = self.chat.n_past();
        let rows = (0..n)
            .step_by(RESIZE_CHUNK)
            .map(|a| self.chat.state_rows(a, (a + RESIZE_CHUNK).min(n)))
            .collect::<Result<_, _>>()?;
        Ok((rows, self.chat.checkpoint()?))
    }
}

/// Tokens of the rows copied at once to move a conversation to another
/// context
const RESIZE_CHUNK: usize = 8192;

/// The model the vcode servers run, as one of them says
#[derive(Debug, Clone)]
pub struct RemoteModel {
    /// as its GGUF names it
    pub name: String,
    /// as servers are asked for it: its `-m` name on the server
    pub key: String,
    /// tokens of a conversation's context, at most
    pub max_context: usize,
    /// the model's sampling settings
    pub sampling: SamplerConfig,
    /// the server, as shown
    pub server: String,
}

/// Where conversations are made on other machines: the vcode servers of a
/// collective
pub trait Remote: Send + Sync {
    /// The model to use on the servers, once one is online (waiting `wait`
    /// at most): `wanted` if one has it; if `strict`, only that one, else
    /// one a server has loaded, or any it has
    fn model(&self, wanted: &str, strict: bool, wait: Duration) -> Result<RemoteModel, String>;

    /// A conversation with `opts` on the server best placed to take it,
    /// running `model` (its `-m` name, its file's or its GGUF's name):
    /// `prefer` first, if it can
    fn open(
        &self,
        model: &str,
        opts: ChatOptions,
        sampling: SamplerConfig,
        prefer: Option<&str>,
    ) -> Result<(Box<dyn Conversation + Send>, Opened), String>;

    /// Conversations the servers of `model` could take now, as last seen
    fn free(&self, model: &str) -> usize;
}

/// The servers conversations may go to: none until this vcode is in a
/// collective, and changed while it runs when `/collective` joins or
/// leaves one
#[derive(Clone, Default)]
pub struct Servers(Arc<Slot>);

#[derive(Default)]
pub struct Slot {
    remote: Mutex<Option<Arc<dyn Remote>>>,
    changed: Condvar,
}

#[cfg_attr(not(feature = "collective"), allow(dead_code))]
impl Servers {
    pub fn new(remote: Option<Arc<dyn Remote>>) -> Servers {
        let s = Servers::default();
        s.set(remote);
        s
    }

    /// The servers now, if any
    pub fn get(&self) -> Option<Arc<dyn Remote>> {
        self.0
            .remote
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn set(&self, remote: Option<Arc<dyn Remote>>) {
        *self.0.remote.lock().unwrap_or_else(|e| e.into_inner()) = remote;
        self.0.changed.notify_all();
    }

    /// The servers, once there are some
    pub fn wait(&self) -> Arc<dyn Remote> {
        let mut r = self.0.remote.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(r) = &*r {
                return r.clone();
            }
            r = self.0.changed.wait(r).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// `/collective`: this machine in a collective (founding one, joining it,
/// its relay), and an admin's commands
pub trait Collective: Send + Sync {
    /// `/collective ARGS`: what it says; `say` tells sooner what it waits
    /// for (an admin's approval of a join)
    fn command(&self, args: &[&str], say: &dyn Fn(String)) -> Result<String, String>;

    /// The join requests waiting for an admin of this machine, as last seen:
    /// their names
    fn waiting(&self) -> Vec<String>;
}
