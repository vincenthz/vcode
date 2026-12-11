//! The dialog that offers the models vcode is made for, and downloads those
//! picked: at the first start (no such model is here yet), and for
//! `vcode download`. It is drawn under the shell's prompt rather than on a
//! screen of its own, so what was downloaded stays in the scrollback.

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Padding, Paragraph};
use ratatui::{Frame, TerminalOptions, Viewport};

use super::themes::{ColorPurpose, Theme};
use crate::download::{self, CHOICES, Choice, Step, human};

/// How the dialog ended
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// what was picked was downloaded (or nothing was picked: everything
    /// was here)
    Done,
    /// not everything picked was downloaded: stopped, or failed
    Incomplete,
    /// nothing downloaded, this time
    Skipped,
    /// nothing downloaded, and don't ask again at startup
    Declined,
    /// ctrl+c: leave vcode
    Quit,
}

/// Where a model's download is
#[derive(Debug, Clone, PartialEq)]
enum State {
    /// not picked, or not started yet
    Idle,
    /// asking the hub which files
    Asking,
    Checking {
        done: u64,
        total: u64,
    },
    Downloading {
        done: u64,
        total: u64,
        fresh: u64,
        since: Instant,
    },
    Done,
    Failed(String),
    Stopped,
}

struct Row {
    choice: &'static Choice,
    /// downloaded already
    here: bool,
    /// leaves a quarter of the memory free
    fits: bool,
    picked: bool,
    state: State,
}

/// What the downloading thread tells the dialog: of row `.0`
enum Ev {
    State(usize, State),
    /// everything picked was tried
    Finished,
}

struct Dialog {
    rows: Vec<Row>,
    at: usize,
    theme: Theme,
    /// at startup, rather than for `vcode download`
    first: bool,
    /// the downloads, going on
    running: Option<(Arc<AtomicBool>, Receiver<Ev>)>,
    /// they were started, and are over
    finished: bool,
    memory: Option<u64>,
}

/// Lines the dialog takes: the borders, the text, two per model, the keys
const HEIGHT: u16 = 2 + 3 + 2 * CHOICES.len() as u16 + 2;

/// Offer the models to download, at startup (`first`) or for
/// `vcode download`
pub fn offer(first: bool) -> io::Result<Outcome> {
    let mut d = Dialog::new(first);
    let mut terminal = ratatui::try_init_with_options(TerminalOptions {
        viewport: Viewport::Inline(HEIGHT),
    })?;
    let result = d.run(&mut terminal);
    // the downloads stop with the dialog
    if let Some((stop, _)) = &d.running {
        stop.store(true, Ordering::Relaxed);
    }
    let _ = terminal.draw(|f| d.draw(f, f.area()));
    // what follows goes under the dialog, not where its last change was
    let bottom = terminal.get_frame().area().bottom();
    let _ = terminal.set_cursor_position((0, bottom.saturating_sub(1)));
    ratatui::restore();
    println!();
    // in full: the dialog has a line for each
    for r in &d.rows {
        if let State::Failed(e) = &r.state {
            eprintln!("vcode: {}: {e}", r.choice.spec);
        }
    }
    result
}

impl Dialog {
    fn new(first: bool) -> Self {
        let mut rows: Vec<Row> = CHOICES
            .iter()
            .map(|c| Row {
                choice: c,
                here: download::here(c.spec),
                fits: download::fits(c.bytes),
                picked: false,
                state: State::Idle,
            })
            .collect();
        // the best that fits, unless one is here already
        if !rows.iter().any(|r| r.here)
            && let Some(r) = rows.iter_mut().find(|r| r.fits)
        {
            r.picked = true;
        }
        let at = rows
            .iter()
            .position(|r| r.picked || !r.here)
            .unwrap_or_default();
        Dialog {
            rows,
            at,
            theme: Theme::default(),
            first,
            running: None,
            finished: false,
            memory: download::physical_memory(),
        }
    }

    fn style(&self, p: ColorPurpose) -> Style {
        self.theme.style(p)
    }

    fn run(&mut self, terminal: &mut ratatui::DefaultTerminal) -> io::Result<Outcome> {
        loop {
            self.drain();
            terminal.draw(|f| self.draw(f, f.area()))?;
            if self.finished {
                let all = self
                    .rows
                    .iter()
                    .filter(|r| r.picked)
                    .all(|r| r.state == State::Done);
                if all {
                    return Ok(Outcome::Done);
                }
            }
            if !event::poll(Duration::from_millis(100))? {
                continue;
            }
            let Event::Key(k) = event::read()? else {
                continue;
            };
            if k.kind != KeyEventKind::Press {
                continue;
            }
            let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
            if ctrl && k.code == KeyCode::Char('c') {
                return Ok(Outcome::Quit);
            }
            if self.finished {
                // some failed or were stopped: said, and done
                if matches!(k.code, KeyCode::Enter | KeyCode::Esc | KeyCode::Char('q')) {
                    return Ok(Outcome::Incomplete);
                }
                continue;
            }
            if let Some((stop, _)) = &self.running {
                if k.code == KeyCode::Esc {
                    stop.store(true, Ordering::Relaxed);
                }
                continue;
            }
            let last = self.rows.len() - 1;
            match k.code {
                KeyCode::Up | KeyCode::Char('k') => self.at = self.at.saturating_sub(1),
                KeyCode::Down | KeyCode::Char('j') => self.at = (self.at + 1).min(last),
                KeyCode::Char(' ') | KeyCode::Char('x') => {
                    let r = &mut self.rows[self.at];
                    r.picked = !r.picked && !r.here;
                }
                KeyCode::Enter => {
                    if !self.rows.iter().any(|r| r.picked) {
                        let r = &mut self.rows[self.at];
                        if r.here {
                            return Ok(Outcome::Done);
                        }
                        r.picked = true;
                    }
                    self.start();
                }
                KeyCode::Esc | KeyCode::Char('s') | KeyCode::Char('q') => {
                    return Ok(Outcome::Skipped);
                }
                KeyCode::Char('n') if self.first => return Ok(Outcome::Declined),
                _ => {}
            }
        }
    }

    /// Download the models picked, one after the other, on a thread
    fn start(&mut self) {
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();
        let picked: Vec<(usize, &'static str)> = self
            .rows
            .iter()
            .enumerate()
            .filter(|(_, r)| r.picked)
            .map(|(i, r)| (i, r.choice.spec))
            .collect();
        let halt = stop.clone();
        std::thread::spawn(move || {
            for (i, spec) in picked {
                if halt.load(Ordering::Relaxed) {
                    let _ = tx.send(Ev::State(i, State::Stopped));
                    continue;
                }
                let _ = tx.send(Ev::State(i, State::Asking));
                let plan = match download::plan(spec) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = tx.send(Ev::State(i, State::Failed(e)));
                        continue;
                    }
                };
                let total = plan.bytes();
                // since the first byte downloaded, not since checking what was here
                let mut since = None;
                let mut last = Instant::now() - Duration::from_secs(1);
                let r = download::fetch(&plan, &halt, &mut |s| {
                    if last.elapsed() < Duration::from_millis(100) {
                        return;
                    }
                    last = Instant::now();
                    let state = match s {
                        Step::Checking { done } => State::Checking { done, total },
                        Step::Downloading { done, fresh } => State::Downloading {
                            done,
                            total,
                            fresh,
                            since: *since.get_or_insert_with(Instant::now),
                        },
                    };
                    let _ = tx.send(Ev::State(i, state));
                });
                let state = match r {
                    Ok(_) => State::Done,
                    Err(e) if e == download::STOPPED => State::Stopped,
                    Err(e) => State::Failed(e),
                };
                let _ = tx.send(Ev::State(i, state));
            }
            let _ = tx.send(Ev::Finished);
        });
        self.running = Some((stop, rx));
    }

    /// What the downloads said
    fn drain(&mut self) {
        let Some((_, rx)) = &self.running else {
            return;
        };
        let mut over = false;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                Ev::State(i, s) => {
                    if s == State::Done {
                        self.rows[i].here = true;
                    }
                    self.rows[i].state = s;
                }
                Ev::Finished => over = true,
            }
        }
        if over {
            self.running = None;
            self.finished = true;
        }
    }

    fn draw(&self, f: &mut Frame, area: Rect) {
        let title = if self.first {
            " vcode · a model to start with "
        } else {
            " vcode · models "
        };
        let block = Block::bordered()
            .padding(Padding::horizontal(1))
            .border_style(self.style(ColorPurpose::Cyan))
            .title(Span::styled(title, self.style(ColorPurpose::CyanBold)));
        let inner = block.inner(area);
        f.render_widget(block, area);
        let dim = Style::new().add_modifier(Modifier::DIM);
        let key = |k: &str| Span::styled(k.to_string(), self.style(ColorPurpose::CyanBold));
        let memory = self.memory.map_or(String::new(), |m| {
            format!(" ({} of memory)", download::memory(m))
        });
        let cache = biv_cli::hf::cache_dir();
        let home = std::env::home_dir().unwrap_or_default();
        let cache = match cache.strip_prefix(&home) {
            Ok(rest) => format!("~/{}", rest.display()),
            Err(_) => cache.display().to_string(),
        };
        let mut lines = vec![
            Line::raw(if self.first {
                format!("vcode runs the model on this machine{memory}, and none is here yet.")
            } else {
                format!("The models vcode is made for, to run on this machine{memory}.")
            }),
            Line::styled(
                format!("From Hugging Face, into {cache}"),
                dim,
            ),
            Line::raw(""),
        ];
        let recommended = self.rows.iter().position(|r| r.fits);
        let busy = self.running.is_some() || self.finished;
        for (i, r) in self.rows.iter().enumerate() {
            let selected = i == self.at && !busy;
            let mark = match (&r.state, r.here, r.picked) {
                (State::Done, ..) | (_, true, _) => {
                    Span::styled("✓", self.style(ColorPurpose::Green))
                }
                (State::Failed(_), ..) => Span::styled("✗", self.style(ColorPurpose::Red)),
                (_, _, true) => Span::styled("●", self.style(ColorPurpose::CyanBold)),
                _ => Span::styled("○", dim),
            };
            let mut tag = String::new();
            if r.here && r.state != State::Done {
                tag = "downloaded".into();
            } else if !r.fits {
                tag = "too large for this machine".into();
            } else if Some(i) == recommended {
                tag = "recommended".into();
            }
            lines.push(Line::from(vec![
                Span::styled(
                    if selected { "› " } else { "  " },
                    self.style(ColorPurpose::CyanBold),
                ),
                mark,
                Span::raw(" "),
                Span::styled(
                    format!("{:<28}", r.choice.name),
                    if selected {
                        Style::new().add_modifier(Modifier::BOLD)
                    } else {
                        Style::new()
                    },
                ),
                Span::styled(format!("{:>8}  ", human(r.choice.bytes)), dim),
                Span::styled(
                    tag,
                    if r.fits {
                        self.style(ColorPurpose::Green)
                    } else {
                        self.style(ColorPurpose::Yellow)
                    },
                ),
            ]));
            lines.push(self.detail(r, inner.width.saturating_sub(4) as usize));
        }
        lines.push(Line::raw(""));
        lines.push(if self.finished {
            let failed = self
                .rows
                .iter()
                .any(|r| matches!(r.state, State::Failed(_) | State::Stopped));
            Line::from(vec![
                Span::raw(if failed {
                    "What came is kept: `vcode download` goes on with it.  "
                } else {
                    ""
                }),
                key("enter"),
                Span::raw(" go on"),
            ])
        } else if self.running.is_some() {
            Line::from(vec![
                key("esc"),
                Span::raw(" stop (what came is kept, and goes on the next time)"),
            ])
        } else {
            let mut keys = vec![
                key("↑↓"),
                Span::raw(" select  "),
                key("space"),
                Span::raw(" pick  "),
                key("enter"),
                Span::raw(" download  "),
                key("esc"),
                Span::raw(if self.first { " not now" } else { " quit" }),
            ];
            if self.first {
                keys.extend([Span::raw("  "), key("n"), Span::raw(" never ask")]);
            }
            Line::from(keys)
        });
        f.render_widget(Paragraph::new(lines), inner);
    }

    /// The line under a model: what it is, or how its download goes
    fn detail(&self, r: &Row, width: usize) -> Line<'static> {
        let dim = Style::new().add_modifier(Modifier::DIM);
        let pad = Span::raw("    ");
        match &r.state {
            State::Idle if r.picked && self.running.is_some() => {
                Line::from(vec![pad, Span::styled("waiting for the one before", dim)])
            }
            State::Idle => Line::from(vec![pad, Span::styled(r.choice.note, dim)]),
            State::Asking => Line::from(vec![pad, Span::styled("asking the hub…", dim)]),
            State::Checking { done, total } => Line::from(vec![
                pad,
                Span::styled(
                    format!("checking what an earlier download left: {}", human(*done)),
                    dim,
                ),
                Span::styled(format!(" of {}", human(*total)), dim),
            ]),
            State::Downloading {
                done,
                total,
                fresh,
                since,
            } => {
                let text = format!(
                    " {:>3}%  {} of {}{}",
                    done * 100 / (*total).max(1),
                    human(*done),
                    human(*total),
                    download::speed(*done, *total, *fresh, since.elapsed().as_secs_f64()),
                );
                let bar = width.saturating_sub(text.chars().count()).clamp(10, 30);
                let full = (bar as u64 * done / (*total).max(1)) as usize;
                Line::from(vec![
                    pad,
                    Span::styled("━".repeat(full), self.style(ColorPurpose::Cyan)),
                    Span::styled("━".repeat(bar - full), dim),
                    Span::raw(text),
                ])
            }
            State::Done => Line::from(vec![
                pad,
                Span::styled("downloaded", self.style(ColorPurpose::Green)),
            ]),
            State::Failed(e) => Line::from(vec![
                pad,
                Span::styled(e.clone(), self.style(ColorPurpose::Red)),
            ]),
            State::Stopped => Line::from(vec![
                pad,
                Span::styled("stopped", self.style(ColorPurpose::Yellow)),
            ]),
        }
    }
}
