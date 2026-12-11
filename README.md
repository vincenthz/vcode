# vcode

A terminal coding agent in the spirit of Claude Code, Codex or opencode, with
the model running on your machine: Qwen GGUFs on [biv](https://github.com/vincenthz/biv)
(pure Rust inference, Metal or CPU). No server, no API key, nothing leaves the
machine.

```sh
cargo build --release
./target/release/vcode                 # in the current directory
./target/release/vcode ~/src/project   # or another one
./target/release/vcode -m hf.co/unsloth/Qwen3.8-27B-GGUF:Q4_1
./target/release/vcode -y -p "the tests fail, fix them"   # one task, no interface
./target/release/vcode --pilot         # the agent plans and directs subagents
./target/release/vcode -c              # go on with the last session here
./target/release/vcode -r              # or pick one
```

Models come from the Hugging Face cache, named as biv names them. Without `-m`,
vcode takes the first of these that is downloaded:

| model | `-m` | size |
|---|---|---|
| Qwen3.6 35B-A3B | `hf.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF:Q8_0` | 37.8 GB |
| Qwen4 35B-A3B | `hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` | 36.2 GB |
| Qwen3.8 27B | `hf.co/unsloth/Qwen3.8-27B-GGUF:Q4_1` | 17.5 GB |
| Qwen3.8 27B | `hf.co/unsloth/Qwen3.8-27B-GGUF:Q8_0` | 29.0 GB |

Qwen4 reads prompts a little faster than Qwen3.6 (~870 tok/s on an M2 Max), but
biv has no MTP drafts for it yet, so it answers at about 55 tok/s. When none of the models it is made for is there, vcode offers them at
startup: the largest that leaves a quarter of the memory free is picked, `space`
picks others, `enter` downloads, `esc` goes on without, and `n` stops asking.
`vcode download` offers them again, or downloads any model of the hub:

```sh
vcode download                                       # pick, in a terminal
vcode download --list                                # the models, and which are here
vcode download hf.co/unsloth/Qwen3.8-27B-GGUF:Q4_1   # 17.5 GB
```

Downloads go through `curl`, into the cache as `hf download` lays it out (so
either goes on with what the other started), checked against the SHA-256 the
hub gives. One stopped goes on where it was the next time. Gated or private
repositories take the token of `hf auth login`, or `$HF_TOKEN`; `$HF_ENDPOINT`
names a mirror.

The mixture of experts suits an agent better: an agent's turn is many short
prompts (tool results) and answers, and on an M2 Max the 35B-A3B processes
prompts at ~750 tok/s and answers at ~100 tok/s, against ~170 and ~35 for the
27B. Fixing two bugs in a small crate (run the tests, read, edit twice, run
the tests again) takes 12 s with it, 35 s with the 27B.

## Tools

| tool | does | asks first |
|---|---|---|
| `read_file` | lines of a file with their numbers, 400 at a time | no |
| `grep` | regex search, skipping what git ignores | no |
| `glob` | files by pattern, newest first | no |
| `list_dir` | entries of a directory | no |
| `edit_file` | exact replacement of a unique string, shown as a diff | yes |
| `write_file` | create or overwrite a file, shown as a diff | yes |
| `bash` | a command in the working directory, with a timeout | yes |
| `task` | gives a task to a subagent, see below | no (its calls do) |
| `update_plan` | the pilot's view of the project and its task list | no |
| `skill` | the instructions of one of the project's skills, see below | no |

The permission mode (shift+tab) goes from *ask before edits and commands* to
*accept edits* to *accept everything*; `-y` starts in the last one. When
asked: `y` allows, `a` allows and stops asking for that kind of call, `n`
refuses (the model is told and goes on), `esc` refuses and stops the turn.

The system prompt holds the working directory, platform, date, git branch and
top-level entries, and the project's `AGENTS.md` (or `VCODE.md`, `CLAUDE.md`).
It is processed once at startup and saved, so `/clear` is instant.

## Skills

A skill is instructions for a kind of task, kept in the project: a directory
with a `SKILL.md`, whose front matter gives its name and when to use it, next
to the scripts or references it needs.

```markdown
---
name: release
description: Cut a release. Use when asked to release or publish a version.
---
1. Run `scripts/bump.sh VERSION` (in this skill's directory) ...
```

vcode finds them, at startup, in the working directory's `.agents/skills/`,
`.vcode/skills/` and `.claude/skills/` (the first wins for a name): only the
workspace's skills, never those of the user's home directory. Their names and
descriptions go into the system prompt, and the model loads a skill's
instructions with the `skill` tool when a request matches it; so do the
subagents, and the pilot is told to name the skill in a task's prompt.
`/release 0.4.0` gives the model the skill's instructions for that request,
`/skills` lists them, and `-p "/release 0.4.0"` works too. A skill without a
description, or whose name isn't one word (letters, digits, `-`, `_`, `.`),
is left out.

## Subagents

`task(agent, description, prompt)` hands work to a subagent, which starts
knowing nothing of the conversation, works in a context of its own
(`--sub-ctx`, 128k by default; `0` turns subagents off), runs its own tool loop,
and whose final report is the result of the call. The main conversation only
grows by that report, however many files the subagent read. Its edits and
commands are approved like the agent's, and its calls show under the task,
collapsed once it is done (ctrl+o shows them).

Each kind of subagent has its own instructions and tools:

| agent | tools | does |
|---|---|---|
| `explore` | read, search | investigates the code and answers questions; changes nothing |
| `implement` | all | makes one change, then builds and tests it |
| `verify` | read, search, bash | checks a change or a claim independently; reports PASS or FAIL with evidence |
| `review` | read, search, bash | reviews changes for bugs and differences from what was asked; changes nothing |
| `formalize` | read, search, edit, bash | makes requirements precise (invariants, edge cases, examples) and encodes them as tests |
| `document` | read, search, edit | writes or updates documentation |
| `general` | all | anything else |

The system prompt of each kind is processed the first time it is used and
saved, and every task gets a chat of its own that starts from its kind's (a
saved system prompt is a copy of the recurrent states plus its tokens' KV
cache; a task's session is about 3.5 GB with the 35B-A3B at 128k).

### Tasks at the same time

Tasks the model calls together, in one answer, run at the same time when their
kinds don't change files (`explore`, `verify`, `review`): up to `--parallel` of
them (4 by default), each subagent on a thread of its own. The engine is then
served by biv's [continuous batching](https://github.com/vincenthz/biv#batching)
scheduler, whose passes take the tokens of every chat ready for one, so the
weights are read once for all of them. Tasks that can change files
(`implement`, `formalize`, `document`, `general`) run alone, so two subagents
never edit the tree at the same time. The calls of each task show under it,
and approvals they ask for at the same time are asked one after the other.

Two explore tasks on the 35B-A3B (M2 Max) answer at about 50 tok/s each, about
100 tok/s together against 115 for one alone. Each task running needs its own
session: 4 at 128k are about 14 GB on top of the model. MTP drafts gain less in a
batch (see biv's numbers): with many tasks at once, `-d 1` can be faster.
`--parallel 1` runs tasks one after the other on the engine itself, without the
scheduler.

Outside pilot mode the agent has every tool and delegates when it chooses to,
and is told that explore, verify and review tasks called together run at the
same time.
Qwen3.6 35B-A3B does when asked ("use a subagent to…"), but seldom on its own:
given an open question over several files, it reads them itself.

## Pilot mode

With `--pilot` (or `/pilot`, which starts a new conversation), the main agent
has no tools but `task` and `update_plan`: it can't read or change files, so
everything goes through subagents, and its context holds only the overall
view: the request, its overview of the project, the plan, and the reports. Its
instructions are to explore first, record a plan, then take the tasks one at a
time: implement, verify (and review when it matters: the two together, at
the same time), a new implement task with what failed, formalize when the requirements are subtle, document when
users or interfaces change, and a summary at the end. A change is done when a
verify task passed.

The plan shows in the transcript (✓ done, ◐ in progress, ○ to do, ✗ blocked)
and its progress in the status line, and it is carried over when the
conversation is compacted.

## Sandbox

With `--sandbox`, every tool runs on another machine, in a work directory that
holds a copy of the project: the files read, searched and edited are those
there, and commands run there. The copy is made at the start, and kept between
sessions: the next start copies only what changed here since.

```sh
vcode --sandbox ssh:devbox                    # a host, in ~/vcode/<project>
vcode --sandbox ssh:me@host:2222,dir=/srv/w   # another port, another directory
vcode --sandbox vemu:dev,image=alpine.raw,kernel=Image   # a VM, made the first time
vcode --sandbox vemu:dev                      # and started again afterwards
```

A `vemu:` sandbox is a VM run by [vemu](https://github.com/vincenthz/vemu), on
a golden image from `vemu build` (with ssh for your key, and git) and the
kernel it was built with. Made on first use, its overlay and settings
(`memory=`, `cpus=`, `key=`, `append=`) are kept in
`~/.local/share/vcode/vms/NAME`, and it is booted for each session, with a free
port of this host forwarded to its ssh server, and powered off at the end. Its
console goes to `console.log` there. Nothing asks for approval in a VM (shift+tab
still changes that); on an ssh host, approvals are as without a sandbox. The
agent is told where it works, and that in a VM it may install what it needs.

What is copied: the files the project's `.gitignore` files don't ignore (so
not `target/`, nor an ignored `.env`), and the repository itself. Changes made
there come back only when you ask:

- `/sandbox` lists the files changed there since the copy
- `/sandbox diff` shows them, as diffs from the files here
- `/sandbox pull` brings them here; `/sandbox push` copies there what changed
  here since (both wait for the agent to be done)
- `-p … --pull` pulls once the task is done

A file changed on both sides is left as it is on both, and said so. Commits
made there stay there (pull brings the working tree only). `!cmd` runs in the
sandbox too; `!!cmd` runs here. On quitting, vcode says what was changed there
and not pulled: it is still there next time.

Everything goes through one ssh connection (ControlMaster), opened before the
interface starts, so a password or a passphrase can be asked for. The other
side needs only a POSIX shell, `find`, `tar` and `cksum` (busybox will do),
and uses `git` and `bash` when it has them. A command killed from the list
(ctrl+p) is killed there, with what it started.

## vcode servers

A machine too small for the model can give its conversations to one that
has it: a vcode server (`vcode serve`) runs the models, and vcode the tools,
on its own files (or in its sandbox). Only text goes to the server: the
messages, the tools' definitions and their results; the model's answers
and calls come back. Machines find each other in a
[collective](https://github.com/vincenthz/collective): they reach each other directly (the LAN, a
hole punched through the NATs) or through its relay, `collective-relay`,
which runs on a machine every member can reach.

Everything is set up from vcode itself, with `/collective` (or the same
commands on the command line: `vcode collective …`); only the relay is a
program of its own:

```sh
relay$ collective-relay keygen                     # prints KEY
laptop> /collective found KEY@relay.example.org:7700  # prints ID
relay$ collective-relay add ID && collective-relay run
laptop> /collective invite server                  # prints an invite
gpu>    /collective server join 'cv1:…'            # or: vcode serve join 'cv1:…'
laptop> /collective approve gpu                    # check it shows the key gpu printed
gpu$    vcode serve                                # serves the models of its cache
laptop> /collective invite client
small>  /collective join 'cv1:…'                   # its conversations go to gpu now
```

(`>` is in vcode, `$` in a shell.) What a command does shows in the
conversation; a join waits there for the admin's approval. Joining (or
founding) puts the vcode running in the collective at once: its
conversations may go to the servers from then on, without starting it
again, and `--compute remote` started outside of a collective waits for
it.

`/collective` shows this machine in the collective (its relay, its
client, its server, its admin key), the servers, their models and load,
and the join requests waiting for an admin's; one waiting is also shown
once the agent is idle. The commands (`/collective help`):

- `found RELAY [NAME]`, `join INVITE [NAME]`: this vcode in a new
  collective (this machine its admin), or in one there is
- `server join [INVITE] [NAME]`: this machine's server (`vcode serve`);
  on an admin's machine, no invite is needed
- `relay [KEY@HOST:PORT]`: the relay, or a new one (moved, or with a new
  key) for this machine's members
- `leave [client|server]`: out of the collective; the keys are kept, and
  the founder's admin key lets it found the same collective again
- `servers`: the servers, their load, how they are reached (directly,
  or through the relay) and their models
- `info`, when something doesn't work: the relay asked directly (does it
  answer, with which error, does it serve the collective), whether this
  vcode is connected to it and its endpoints, this machine's members as
  the relay sees them (its server online or not), what the last look at
  the servers in the background ran into, and the servers
- `key`: this machine's admin key, made the first time, for an admin to
  add
- an admin's: `invite client|server [NAME]`, `pending`, `approve`,
  `deny`, `invites`, `revoke NAME|KEY`, `admin add|remove KEY`

On the command line, what isn't given is asked for. The keys and
memberships are in `~/.config/vcode/collective` (`VCODE_COLLECTIVE_DIR`),
one identity for the vcode the user runs and one for its server, as
collective has clients and services apart.

Where the model runs is `--compute`:

- `auto` (the default): the conversation and its subagents here, and the
  subagents that don't fit here (more called together than `--parallel`)
  on the servers; all on the servers when the model isn't here, or would
  take more than three quarters of the memory
- `remote`: everything on the servers, no model loaded here; the model
  `-m` names if a server has it (it must, when `-m` is given), else one a
  server has loaded, else any it has
- `local`: never on a server

A server has the models of its Hugging Face cache that biv runs, and
those `vcode serve -m` names (again for another), which are loaded at the
start and kept. The others are loaded when a conversation asks for one,
and unloaded once none has used it for `--idle` (10 minutes by default:
long enough that a model isn't loaded again and again), or sooner when
another needs the memory, the one unused the longest first. A server loads
`--memory` of models at most (three quarters of the machine's by default);
a model that doesn't fit beside those in use isn't loaded, and the client
tries another server. `/collective servers` lists each server's
models, and which are loaded.

The memory counted is the models' files; the conversations' caches come
on top of it, `--slots` × `--ctx` at most.

A conversation goes to a server that has this vcode's model: by its `-m`
name, else its GGUF's file name, else its model name (the smallest of
those, unless one is loaded); to one that has it loaded first. Each
server takes `--slots` conversations at most (4 by default), of `--ctx` tokens at
most, on biv's batch scheduler; it saves the system prompt of each kind of
conversation, as vcode does. The servers' load (conversations open,
generating, their rates) is asked every 30 s, and a task goes to the one
with room that would answer fastest. A server lost in the middle of a task
fails it. vcode built without the `collective` feature (`cargo build
--no-default-features`) has none of this.

## Sessions

Each conversation is saved as you go, per directory, in
`~/.local/share/vcode/sessions` (`$XDG_DATA_HOME`): its events (what was said,
the calls and their results, the plan, compactions) as JSON lines, the
model's tokens, and the model's state after them (its KV cache and recurrent
states). `-c` (`--continue`) goes on with the directory's last session, `-r`
(`--resume`) with one picked from a list (↑/↓, enter, `d` deletes, `a` adds
those of `-p` runs; `state` marks those resumed at once), and `-r ID` with
one named by its id, the start of it, or its title; `/resume` does the same
while running. The transcript is shown again and the model's state read
back: a session of 77k tokens resumes in 0.7 s with the 35B-A3B, where
processing its tokens again takes 3 minutes (which happens when its state is
gone, or was made by another model file or backend; it is then written
again). A session is resumed with its model, its context size and its
reasoning setting, and is open in one vcode at a time. With another model
(`-m`, or `/resume` from a vcode running another one) whose vocabulary
differs, its conversation is written again from its events, as that model's
chat template writes it, then processed; that model goes on with it from
then on. Only what the model was given is written again: since the last
compaction, the messages and what went with them, the answers (their
reasoning when thinking is on) and calls, and the calls' results.

The state is big, ~22 KB a token with the 35B-A3B and ~68 KB with the 27B
(1.7 GB for those 77k tokens), so all of it is kept under a budget, 32 GB by
default (`--state-budget`, or `state-budget` in the configuration): the least
recently used goes first, and its session then resumes from its tokens. The
system prompts' state is kept too, in `~/.local/share/vcode/prefixes`, so
that vcode starts without processing them (3 s, or 0.02 s).

A session is named by its first message, then by the model in the
background after the first answer; `/rename TITLE` names it and wins.
`/session` says what it is, where it is saved, and the disk it takes. What
is saved is the level: `full` (by default: the model's state too), `tokens`
(the events and tokens: a resume processes them again), or `none`.
`--record LEVEL` sets it, `/session record LEVEL` changes it while running
(down from `full` deletes the state, up to it writes it at once, `none`
deletes what was saved, and back from `none` saves the conversation as it
is), and so does the configuration file, `~/.config/vcode/config`
(`$XDG_CONFIG_HOME`):

```ini
[sessions]
record = tokens
state-budget = 64g
```

**Rewinding** goes back to one of your messages: esc twice (with the input
empty and the model idle) or `/rewind` lists them, and the one picked comes
back in the input, to edit and send again, with the conversation and the
files as they were before it. The conversation goes on in a fork of the
session, which starts from its state (at once at the level `full`; its
tokens processed again at the level `tokens`), and the session is kept as
it was, to `/resume`. The files are put back from the snapshot vcode takes
before each of your messages, in a git repository of its own
(`~/.local/share/vcode/shadow/`, or next to the work directory with
`--sandbox`), never the project's: what the `.gitignore` files ignore
isn't snapshotted, nor a new file over 16 MB, and the files as they were
before the rewind are snapshotted in the session left. What commands did
besides the directory's files (packages, databases, commits, pushes) isn't
undone, and the rewind says so when commands ran since. `/fork [TITLE]`
goes on in a fork from where the conversation is, the files left as they
are. A fork keeps only what is its own, the rest is its parent's: deleting
a session that has forks hides it, and its files go with its last fork. A
fork left without a message of its own is deleted, as a session never
starts before its first message.

A `-p` run is saved too, apart from the interface's sessions: `-c` and
`-r` take them with `--all` (and `-p` with `-c` or `-r ID` takes them
always), and it says its id at the end.

```sh
vcode sessions                            # the directory's, the last updated first
vcode sessions list --all                 # with those of -p runs
vcode sessions rename 20261210 "the parser"
vcode sessions export 20261210 -o s.jsonl
vcode sessions delete 20261210
vcode sessions prune --older-than 30d --all-dirs
```

A session whose model runs on a vcode server (`--compute`) is kept there
too: its tokens and the model's state, under the server's budget
(`vcode serve --state-budget`, 32 GB by default), for this vcode's key
only. Resuming it opens its conversation on that server, which reads it
back at once; a server that hasn't it any more (evicted, another server,
a session that went on elsewhere since) has the conversation written again
from the events, as for another model. A server drops the sessions no one
went on with for 30 days. See [docs/sessions.md](docs/sessions.md) for the
design.

## Interface

- enter sends; shift+enter, alt+enter, ctrl+j, or `\` then enter, start a new line
- esc interrupts the model or a running command; messages typed while it works are queued
- esc twice, with the input empty and the model idle (or `/rewind`), rewinds:
  see [Sessions](#sessions)
- ctrl+t shows the reasoning, ctrl+o expands tool output and diffs
- pgup/pgdn or the mouse wheel scroll
- drag over the transcript to select, and the selection is copied when the
  button is released; double-click selects a word (or a path with its line
  number), triple-click a line; dragging past the top or bottom scrolls. The
  copy goes through `pbcopy` (`wl-copy`, `xclip`, `xsel` on Linux), or over
  ssh through the terminal (OSC 52; in tmux, `set -g set-clipboard on`).
  `--no-mouse` leaves the mouse to the terminal instead
- up/down go through the history
- `!cmd` runs a shell command (in the sandbox, if any; `!!cmd` here); its
  output goes to the model with your next message
- ctrl+p (or `/ps`) lists the shell commands running, the agents' and yours:
  ↑/↓ select, `k` kills one with everything it started, esc closes. A command
  whose shell exits but leaves processes running (`npm run dev &`) returns to
  the model and stays listed, in the background, until they end or are
  killed; the status line counts them. Quitting vcode kills them all
- the terminal's bell rings when a call waits for your approval, or an answer
  that took 10 s or more is done, while the terminal doesn't have the focus
  (or doesn't say whether it has it); most terminals then flag the tab or
  bounce the dock icon, tmux marks the window. `/bell off` or `--no-bell`
  silence it
- with `--notify` (or `/notify on`), a desktop notification says why at the
  same times: "waiting for your approval: cargo test", "done in 1m15s: All
  42 tests pass." It goes through the terminal when it shows them (iTerm2,
  kitty, WezTerm, Ghostty, foot: this also works over ssh; in tmux, `set -g
  allow-passthrough on`), else through `osascript` or `notify-send`

Commands: `/clear` (a new session), `/resume`, `/session`, `/rename`, `/rewind`, `/fork`, `/ps`, `/collective`, `/compact` (replace the conversation with the model's
summary of it, which also happens by itself at 80% of the context), `/pilot`,
`/think`, `/nothink`, `/mode`, `/context`, `/bell`, `/notify`, `/sandbox`, `/skills`, `/help`, `/quit`,
and `/NAME` for each of the project's skills.

The context is 256k tokens by default (`--ctx`), at most the model's; a session
allocates its whole KV cache up front, about 6.5 GB with the 35B-A3B at 256k.
`/context` shows its use, and `/context 64k` changes its size while running:
the conversation goes on in a new session, its state moved there (it must fit
in 80% of the new size: if it doesn't, it is compacted first). `/context sub 64k` changes the subagents' for the
tasks that start from then on. Sizes are tokens, or with `k` or `m`.

## Layout

| file | role |
|---|---|
| `src/main.rs` | options, the headless mode (`-p`), `vcode sessions` |
| `src/agent.rs` | the agent thread: owns the model and the chats (main, subagents), the batch scheduler, runs the tool loops and the subagents' threads, compaction |
| `src/roles.rs` | the kinds of subagents: instructions, tools |
| `src/tools.rs` | tool definitions (as the chat template's `tojson` writes them), planning (argument checks, diffs) and running |
| `src/procs.rs` | the shell commands running, listed and killed from the interface |
| `src/sandbox.rs` | sandboxes: ssh hosts and vemu VMs, the tools' operations there, copying both ways |
| `src/tar.rs` | the tar archives the copies go in, and `cksum`'s CRC |
| `src/session.rs` | sessions: their events and tokens written as they come, `meta.json`, the lock, listed, found, replayed |
| `src/state.rs` | the model's state of the sessions and the system prompts on disk, read back, under the budget; forks' from their parents' |
| `src/shadow.rs` | the snapshots of the working directory's files, in a git repository of vcode's own, for rewinds |
| `src/json.rs` | a small JSON reader and writer, for the sessions' files |
| `src/config.rs` | the configuration file (INI) |
| `src/conv.rs` | conversations with the model, here (a chat on the engine) or on a server, and the saved system prompts |
| `src/remote/` | vcode servers: the protocol (`wire`), a server's side (`server`, `serve`, `models`: what it has, `keep`: the clients' sessions it keeps) and a client's (`client`, `pool`: the servers and where a conversation goes), the collective's files and commands (`member`, `cli`, and `setup`: `/collective` in the interface) |
| `src/prompt.rs` | the system prompts: agent, pilot, subagents |
| `src/skills.rs` | the workspace's skills: found, their front matter read, loaded and listed |
| `src/ui/mod.rs` | the ratatui interface: transcript, approvals, status |
| `src/ui/text.rs` | word wrapping, a little Markdown |
| `src/ui/input.rs` | the multi-line input with history |

biv's engine is not `Send`, so the agent thread loads the model itself and
the two threads only exchange messages: `Cmd` to the agent, `Msg` back, and a
reply channel in each approval request. With `--parallel` above 1 the agent
thread runs biv's batch scheduler, and the agent itself runs on a thread of
its own with the scheduler's handle, an engine that can be shared: the
subagents working at the same time make their chats on it from their threads.
