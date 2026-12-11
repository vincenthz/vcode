//! vcode servers: conversations whose model runs on another machine, in a
//! collective.
//!
//! A vcode server (`vcode serve`) is a service of a collective that runs
//! the model; vcode, a client of the collective, opens conversations on
//! it. Only text goes there (the messages, the tools' definitions and
//! their results) and the model's answers and calls come back: the tools
//! run where vcode runs, or in its sandbox.

pub mod cli;
pub mod client;
pub mod keep;
pub mod member;
pub mod models;
pub mod pool;
pub mod serve;
pub mod server;
pub mod setup;
pub mod wire;

#[cfg(test)]
mod tests {
    //! A server and a client over TCP on this machine, with a real model:
    //! `VCODE_TEST_MODEL` (a small one by default), loaded when the first
    //! conversation asks for it.
    //! `cargo test --release -- --ignored remote`

    use std::net::{TcpListener, TcpStream};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    use biv::chat::{ChatOptions, Event, ReasoningEffort};
    use biv::sampler::SamplerConfig;

    use super::client::{self, OpenError, RemoteChat};
    use super::server::{Options, Server};
    use crate::conv::{Conversation, Input};
    use crate::tools::Tool;

    fn opts() -> ChatOptions {
        ChatOptions {
            system: Some("You are a coding agent. Use the tools to answer.".into()),
            thinking: false,
            effort: ReasoningEffort::Medium,
            max_tokens: 256,
            context: 8192,
            tools: vec![Tool::ReadFile.definition().to_string()],
            ..Default::default()
        }
    }

    fn model() -> String {
        std::env::var("VCODE_TEST_MODEL")
            .unwrap_or_else(|_| "hf.co/unsloth/Qwen3.5-4B-GGUF:Q8_0".into())
    }

    fn server_options(memory: u64) -> Options {
        Options {
            slots: 2,
            max_context: 16384,
            cpu: !cfg!(target_os = "macos"),
            temperature: None,
            idle: Duration::from_secs(2),
            memory,
            keep: None,
        }
    }

    /// A server on a port of this machine, serving each connection on a
    /// thread
    fn listen(server: &Arc<Server>) -> std::net::SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = server.clone();
        std::thread::spawn(move || {
            for (i, conn) in listener.incoming().enumerate() {
                let conn = conn.unwrap();
                let r = conn.try_clone().unwrap();
                let server = server.clone();
                std::thread::spawn(move || {
                    let _ = server.serve(&format!("client {i}"), "me", r, conn);
                });
            }
        });
        addr
    }

    fn try_connect(
        addr: std::net::SocketAddr,
        model: &str,
    ) -> Result<(RemoteChat, crate::conv::Opened), OpenError> {
        let s = TcpStream::connect(addr).unwrap();
        let mut r: Box<dyn std::io::Read + Send> = Box::new(s.try_clone().unwrap());
        let mut w: Box<dyn std::io::Write + Send> = Box::new(s);
        let info = client::hello(&mut *r, &mut *w).expect("hello");
        assert_eq!(info.version, super::wire::VERSION);
        RemoteChat::open(
            "test".into(),
            info.version,
            r,
            w,
            model,
            opts(),
            SamplerConfig::default(),
        )
    }

    fn connect(addr: std::net::SocketAddr, model: &str) -> (RemoteChat, crate::conv::Opened) {
        try_connect(addr, model)
            .map_err(|e| e.to_string())
            .expect("open")
    }

    fn loaded(server: &Server, spec: &str) -> Option<(bool, usize)> {
        server
            .models(Duration::from_secs(3600))
            .into_iter()
            .find(|a| a.spec == spec)
            .map(|a| (a.loaded, a.busy))
    }

    #[test]
    #[ignore = "needs a model"]
    fn remote_conversation() {
        let spec = model();
        let server = Server::start(server_options(u64::MAX), None);
        let addr = listen(&server);
        assert_eq!(
            loaded(&server, &spec),
            Some((false, 0)),
            "listed, not loaded"
        );

        // no such model
        match try_connect(addr, "no-such-model") {
            Err(OpenError::Failed(e)) => assert!(e.to_string().contains("no model"), "{e}"),
            Err(e) => panic!("{e}"),
            Ok(_) => panic!("a model it doesn't have"),
        }

        // loaded for the first conversation; a turn that calls a tool, whose
        // result goes back
        let (mut chat, opened) = connect(addr, &spec);
        assert_eq!(loaded(&server, &spec), Some((true, 1)));
        assert!(opened.processed.is_some(), "first: system prompt processed");
        assert!(chat.n_system() > 0 && chat.n_past() == chat.n_system());
        let n = chat.count(&["hello world", ""]);
        assert!(n[0] > 0 && n[1] == 0, "{n:?}");
        let mut text = String::new();
        let stats = chat
            .turn(
                Input::User("What is in the file Cargo.toml? Read it."),
                &mut |ev| {
                    if let Event::Answer(t) = ev {
                        text.push_str(t)
                    }
                },
                &|| false,
            )
            .expect("turn");
        assert_eq!(stats.tool_calls.len(), 1, "{text}");
        assert_eq!(stats.tool_calls[0].name, "read_file");
        let before = chat.n_past();
        let stats = chat
            .turn(
                Input::Tools(&["[package]\nname = \"demo\"".into()]),
                &mut |_| {},
                &|| false,
            )
            .expect("results");
        assert!(stats.gen_tokens > 0);
        assert!(chat.n_past() > before);

        // a second conversation, by the model's name, on the model loaded:
        // from the saved system prompt
        let name = server
            .models(Duration::from_secs(3600))
            .into_iter()
            .find(|a| a.spec == spec)
            .unwrap()
            .name;
        let (mut other, opened) = connect(addr, &name);
        assert!(opened.processed.is_none(), "second: system prompt restored");
        assert_eq!(loaded(&server, &spec), Some((true, 2)));

        // stopped by the user
        let stop = Arc::new(AtomicBool::new(false));
        let s2 = stop.clone();
        let mut events = 0;
        other.set_reply(false, 2000);
        let stats = other
            .turn(
                Input::User("Count from 1 to 500, one number per line."),
                &mut |_| {
                    events += 1;
                    if events == 20 {
                        s2.store(true, Ordering::SeqCst);
                    }
                },
                &|| stop.load(Ordering::SeqCst),
            )
            .expect("stopped turn");
        assert!(
            stats.gen_tokens < 500,
            "stopped early: {}",
            stats.gen_tokens
        );

        // the third is refused: two slots
        match try_connect(addr, &spec) {
            Err(OpenError::Busy(_)) => {}
            Err(e) => panic!("{e}"),
            Ok(_) => panic!("a third conversation on two slots"),
        }
        assert_eq!(server.load().busy, 2);

        // cleared: back to the system prompt
        chat.clear().unwrap();
        assert_eq!(chat.n_past(), chat.n_system());
        drop(chat);
        drop(other);

        // unloaded once unused for `idle`, loaded again when asked for
        let t = Instant::now();
        while loaded(&server, &spec) != Some((false, 0)) {
            assert!(t.elapsed() < Duration::from_secs(30), "not unloaded");
            std::thread::sleep(Duration::from_millis(200));
        }
        assert!(t.elapsed() >= Duration::from_secs(1), "unloaded too soon");
        let (chat, opened) = connect(addr, &spec);
        assert!(opened.processed.is_some(), "loaded again: a new cache");
        drop(chat);

        // too large for the memory it is given
        let small = Server::start(server_options(1000), None);
        let addr = listen(&small);
        match try_connect(addr, &spec) {
            Err(OpenError::Failed(e)) => assert!(e.to_string().contains("larger"), "{e}"),
            Err(e) => panic!("{e}"),
            Ok(_) => panic!("loaded beyond its memory"),
        }
    }

    /// The text of the answer to `q` in `chat`
    fn ask(chat: &mut RemoteChat, q: &str) -> String {
        let mut text = String::new();
        chat.turn(
            Input::User(q),
            &mut |ev| {
                if let Event::Answer(t) = ev {
                    text.push_str(t)
                }
            },
            &|| false,
        )
        .expect("turn");
        text
    }

    /// Sessions the server keeps: read back in a conversation of another
    /// stream, or written from their messages when it hasn't them
    #[test]
    #[ignore = "needs a model"]
    fn remote_sessions_kept() {
        use biv::chat::{Answer, Message};

        use crate::session::Level;

        let spec = model();
        let root = std::env::temp_dir().join(format!("vcode-keep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut o = server_options(u64::MAX);
        o.keep = Some(super::keep::Store {
            root: root.clone(),
            budget: u64::MAX,
        });
        let server = Server::start(o, None);
        let addr = listen(&server);
        let id = "20261210-000000-test";

        let (mut chat, _) = connect(addr, &spec);
        chat.keep(Some(id), Level::Full);
        ask(&mut chat, "Remember: the code word is teal. Reply with OK only.");
        let tokens = chat.n_tokens();
        drop(chat);
        let dir = root.join("sessions/me").join(id);
        assert!(dir.join("tokens.bivt").exists(), "its tokens kept");
        assert!(crate::state::has_state(&dir), "and its state");

        // read back in another conversation, if it holds those tokens
        let (mut chat, _) = connect(addr, &spec);
        assert!(chat.resume_kept(id, Level::Full, tokens + 1).is_err());
        assert_eq!(chat.n_past(), chat.n_system(), "unchanged");
        chat.resume_kept(id, Level::Full, tokens).expect("resumed");
        assert_eq!(chat.n_tokens(), tokens);
        let a = ask(&mut chat, "What is the code word? One word.");
        assert!(a.to_lowercase().contains("teal"), "{a}");
        drop(chat);

        // one it hasn't: written from its messages instead
        let (mut chat, _) = connect(addr, &spec);
        assert!(chat.resume_kept("20261210-000000-gone", Level::Full, 99).is_err());
        assert!(chat.resume_kept("../x", Level::Full, 99).is_err());
        let n = chat
            .write(&[
                Message::User("Remember: the code word is otter. Reply with OK only.".into()),
                Message::Answer(Answer {
                    text: "OK".into(),
                    ..Default::default()
                }),
            ])
            .expect("written");
        assert!(n > 0 && chat.n_tokens() == chat.n_system() + n, "{n}");
        let a = ask(&mut chat, "What is the code word? One word.");
        assert!(a.to_lowercase().contains("otter"), "{a}");

        // at the level none, what it kept goes
        chat.keep(Some(id), Level::None);
        // a request after: the one before is done
        chat.count(&["x"]);
        assert!(!dir.exists(), "deleted");
        drop(chat);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Two models that don't fit together: the second waits for the first    /// Two models that don't fit together: the second waits for the first
    /// to be let go, then takes its place. `VCODE_TEST_MODEL2`, a larger one
    /// by default.
    #[test]
    #[ignore = "needs two models"]
    fn models_make_room() {
        let (small, large) = (
            model(),
            std::env::var("VCODE_TEST_MODEL2")
                .unwrap_or_else(|_| "hf.co/unsloth/Qwen3.8-27B-GGUF:Q4_1".into()),
        );
        let bytes = |spec: &str| super::models::named(spec).expect("model").bytes;
        let memory = bytes(&small) + bytes(&large) - 1;
        let server = Server::start(server_options(memory), None);
        let addr = listen(&server);

        let (chat, _) = connect(addr, &small);
        match try_connect(addr, &large) {
            Err(OpenError::Busy(why)) => assert!(why.contains("no memory"), "{why}"),
            Err(e) => panic!("{e}"),
            Ok(_) => panic!("both loaded beyond the memory"),
        }
        assert_eq!(loaded(&server, &small), Some((true, 1)), "in use: kept");
        drop(chat);
        // let go: unloaded for the other, before its time is up
        let t = Instant::now();
        while loaded(&server, &small) != Some((true, 0)) {
            assert!(t.elapsed() < Duration::from_secs(10), "not let go");
            std::thread::sleep(Duration::from_millis(50));
        }
        let (chat, _) = connect(addr, &large);
        assert_eq!(loaded(&server, &large), Some((true, 1)));
        assert_eq!(loaded(&server, &small), Some((false, 0)));
        drop(chat);
    }
}
