# Sessions

*Design. Stages 1 (events and tokens), 2 (the state) and 3 (rewinds and
forks) are implemented: see [Stage 1, as built](#stage-1-as-built),
[Stage 2, as built](#stage-2-as-built) and
[Stage 3, as built](#stage-3-as-built) for where they differ from what
follows.*

A session is a conversation kept on disk: vcode can go on with it after
quitting (`--continue`, `--resume`), go back to an earlier message and take
another way from there (rewind, which also puts the files back as they were),
and list, rename, export or delete it.

What makes it hard here is the model running on this machine. Codex or
opencode resume by sending the history to a server again: free for them. For
vcode, resuming means the model processing every token again, ~750 tok/s on
the 35B-A3B and ~170 tok/s on the 27B (M2 Max): a session of 150k tokens comes
back in 3.5 minutes, or 15. So vcode keeps, besides the conversation, the
model's state after it (the attention layers' kv cache and the recurrent
states), and reads it back in a second or two; and falls back to processing
the tokens again when that state is gone or doesn't fit the model.

## What a session keeps

Three records of the same conversation, each needed when the next isn't there:

| record | what | size | resume with it |
|---|---|---|---|
| events | the messages, the model's answers and calls, the tools' results, the settings, as JSON lines | ~the text | any model: the conversation is written again by its chat template and processed (slow) |
| tokens | the conversation as token ids, biv's `Transcript` | ~2 bytes a token | a model of the same vocabulary: processed again (slow), exactly as it was |
| state | the kv cache of the attention layers, appended each turn, and the recurrent states at each user message | ~22 KB a token (35B-A3B), ~68 KB (27B) | the same model file and backend: read back (fast), exactly as it was |

The events are the record of the session: the transcript is shown from them,
the picker lists from them, the other two are caches of what the model made
of them, and may be missing.

### The state's size

From the models' GGUF headers: both are hybrids, one layer in four attention
(the others keep a recurrent state of a fixed size), and biv's Metal backend
keeps the kv cache in f16.

| | 35B-A3B (Q8_0) | 27B (Q4_1) |
|---|---|---|
| attention layers (+ MTP head) | 10 + 1 | 16 + 1 |
| kv cache per token | 22 KB | 68 KB |
| a session of 150k tokens | 3.4 GB | 10 GB |
| recurrent states, at each checkpoint | ~60 MB | ~150 MB |
| read back from the SSD | < 1 s | ~2 s |
| processed again instead | ~3.5 min | ~15 min |

The CPU backend keeps the cache in f32: twice that, and not interchangeable
with Metal's.

## Recording levels

How much is kept is the recording level:

| level | kept | resume | rewind |
|---|---|---|---|
| `full` (default) | events, tokens, state | about a second | instant |
| `tokens` | events, tokens | the tokens processed again: minutes | the files at once, the conversation processed again up to there |
| `none` | nothing | | |

It is set in the configuration (`record = full`), for one launch with
`--record full|tokens|none`, and while running for the current session with
`/session record LEVEL`:

- `full` to `tokens`: the session's state is deleted at once (the rows a fork
  still uses excepted, see [Forks](#forks)), freeing the disk.
- `tokens` to `full`: the conversation's state, in memory, is written at once
  (in the background, between turns: GBs, a few seconds), with a checkpoint,
  then appended as usual. The user messages before have no checkpoint: a
  rewind to one of them processes the tokens again.
- to `none`: the session's files are deleted, as if it had never been saved.
- from `none`: the conversation is saved as it is now. vcode keeps the
  session's events in memory whatever the level, so this is only writing
  them out (and the tokens, and the state if `full`).

`/session` shows the session: its id, title, level, the disk it takes, and how
long it would take to resume. The status line shows the level when it isn't
`full`.

A session whose state was evicted (see [The state's budget](#the-states-budget))
is a `tokens` session from then on: there is a single fallback.

## On disk

```
~/.local/share/vcode/                    ($XDG_DATA_HOME/vcode, as vms/ and hosts/)
  sessions/<dir>-<hash>/                 the sessions of one working directory
    <id>/
      meta.json                          title, timestamps, model, level, parent: rewritten whole
      events.jsonl                       appended
      tokens.bivt                        biv Transcript, rewritten at the end of each turn
      lock                               held by the vcode that has it open
      state/
        <segment>.kv                     kv cache rows, appended at the end of each turn
        <segment>.<pos>.ckpt             recurrent states after <pos> tokens
  prefixes/<hash>.state                  the kv cache of a system prompt and tools
  shadow/<dir>-<hash>.git                the snapshots of the files, for rewinds
~/.config/vcode/config                  ($XDG_CONFIG_HOME/vcode, as collective/)
```

- **The project** is the working directory, canonical (symlinks resolved):
  each clone or worktree has its sessions, and `--continue` never takes one of
  another directory. `<dir>` is its last component, for reading; `<hash>`
  tells apart two of the same name.
- **A session's id** sorts by time, newest last: `20261210-143012-k3f9`
  (UTC, then random: ids don't go backwards when the clock changes zone).
  Commands take any unique prefix of it, or its title.
- **Nothing is written** before the first message: starting vcode and
  quitting leaves no empty session.
- **A segment** is a run of the conversation from its system prompt: a session
  starts with segment 0, and a compaction starts the next (the conversation is
  replaced by its summary, so its state starts again). The state of a segment
  before the last is deleted, unless a fork uses it.
- **The system prompt's state** is shared: a session's `.kv` starts after its
  system prompt, whose rows are in `prefixes/`, by the hash of the system
  prompt and tools (a few thousand tokens: ~100 MB on the 35B-A3B, ~300 MB on
  the 27B, saved once rather than per session). It also lets vcode start
  without processing the system prompt, which it does at each launch today.

### Events

One JSON object per line, each with `seq` (from 0, one more each line) and
`t` (milliseconds since the epoch):

```jsonl
{"seq":0,"t":…,"type":"session","v":1,"id":"20261210-143012-k3f9","cwd":"/Users/me/src/p","vcode":"0.1.0","source":"interactive","model":{"name":"hf.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF:Q8_0","file":"Qwen3.6-35B-A3B-Q8_0.gguf","fingerprint":"…"},"backend":"metal","context":262144,"sub_context":131072,"pilot":false,"thinking":true,"effort":"medium","system":"<hash>","parent":null}
{"seq":1,"t":…,"type":"snapshot","tree":"9fceb02…"}
{"seq":2,"t":…,"type":"user","text":"the tests fail, fix them","pos":4211}
{"seq":3,"t":…,"type":"answer","reasoning":"…","text":"…","calls":[{"id":7,"name":"bash","args":{"command":"cargo test"}}]}
{"seq":4,"t":…,"type":"call","id":7,"title":"cargo test","ok":false,"summary":"2 failed","result":"…"}
{"seq":5,"t":…,"type":"turn","tokens":9120,"pending":12,"interrupted":false,"stats":"…"}
```

| type | what |
|---|---|
| `session` | the first line: the session's settings, model, system prompt (hash), and for a fork its parent |
| `user` | a message of the user, `pos` the tokens of the conversation before it; `skill` when it came through `/NAME` |
| `carry` | text given to the model with the next message: a `!` command's output, a summary after a compaction |
| `answer` | a turn of the model: its reasoning, text, and calls |
| `call` | a call's result as the model got it, with what the transcript shows: title, diff, summary, whether it was allowed |
| `turn` | the end of a turn: the conversation's tokens then (what `tokens.bivt` and the state are written up to), interrupted or not |
| `task` | a subagent's events, nested: `{"type":"task","call":7,"event":{…}}` |
| `compact` | the conversation replaced by a summary: a new segment starts |
| `model` | the conversation written again for another model (`spec`, `name`, `vocab`, `system`), which goes on with it |
| `settings` | pilot mode, thinking, effort, context sizes, the level, changed |
| `snapshot` | the files' tree in the shadow repository, before a user message |
| `checkpoint` | the recurrent states were saved after `pos` tokens |
| `title` | a title, and where it comes from: `first`, `model`, `user` |

What isn't kept: the text as it streams (an answer is written when it is
done), the approvals asked, the progress shown while loading. A tool's result
is kept as the model got it: already cut to what fits.

The pilot's plan needs nothing of its own: it is in the `update_plan` calls.

The JSON is vcode's own (`src/json.rs`), not a library's: a writer and a
reader of the little the events use. Objects, arrays, strings (every escape,
`\u` with surrogate pairs), integers, `true`, `false`, `null`; no floats
(nothing here is one). The writer puts no newline in a line (they are
escaped in strings), keeps the keys in the order given, and writes a `seq`
and `t` first. The reader reads a log line by line, and a last line cut short
(a crash in the middle of a write) is left out, not an error. A tool call's
arguments are what biv gives: names and strings.

### `meta.json`

What the picker shows, so that listing a project reads one small file per
session rather than their logs: the title and where it came from, the first
message, created and updated times, the model, the level, the turns, the
tokens, the bytes of each record, the parent and fork point, `source`
(`interactive` or `headless`), and `deleted` (see [Forks](#forks)). Written
whole (a temporary file renamed over it) when one of those changes. It can be
made again from the events.

### When things are written

- **Events**: each line appended and flushed when what it records is done.
- **Tokens**: `tokens.bivt` written whole (temporary file, renamed) at each
  `turn`: a few hundred KB at most.
- **State**: at the end of each turn, the rows of the tokens processed in it
  are appended to the segment's `.kv`; before each user message, a checkpoint.
  On Metal, the buffers are in unified memory: the rows are copied out on the
  agent's thread before the next turn, then written on a thread of their own,
  so the next turn doesn't wait for the disk.

A crash loses the turn being generated: resuming takes the conversation as it
was at the last `turn`, and the events after it are shown, marked as lost, but
not given to the model. An interrupted turn (esc) is an ordinary `turn`.

### The configuration

vcode has no configuration file yet; this is the first, `config`, in the
INI style:

```ini
# the sessions kept: full, tokens or none (--record for one launch)
[sessions]
record = full
# the state of all sessions, at most (--state-budget)
state-budget = 32g
```

Sections in brackets, `key = value` lines (the value up to the end of the
line, spaces around it removed), and comments on lines of their own, from `#`
or `;`. No quotes, no escapes, nothing on several lines: what vcode will put
there is words and sizes. A key or section vcode doesn't know is said once
at startup, and left out; a value it can't read is an error, which says the
file and the line. Flags override the file; without it, the defaults above.

## Resuming

```sh
vcode -c                         # --continue: the last session of this directory
vcode -r                         # --resume: a picker of this directory's sessions
vcode -r 20261210-1430           # a session, by id (any unique prefix) or title
vcode -c -p "now also the docs"
```

`-c` was `--ctx`'s: the context's size is `--ctx` only from then on (it is
set seldom, and `/context` changes it while running), and the README and
`--help` say so. In vcode, `/resume` opens the picker; the conversation going
on is kept, as any other.

**The picker** lists the directory's sessions, the last updated first: title,
when, turns, model, and how long it would take to resume (`~1 s` with its
state, `~3 min` without). Headless sessions are left out unless asked
(`--all`, or a key in the picker). Enter resumes, `r` renames, `d` deletes.

**What comes back**: the transcript, shown from the events at once, subagents'
calls included (collapsed as before, ctrl+o shows them); pilot mode and its
plan; thinking and effort; the context sizes; what was to be carried with the
next message. Not the permission mode: it is what this launch says, so that a
session that accepted everything doesn't silently accept everything again.

**The model** is the session's: `--resume` and `--continue` load it, unless
`-m` names another. Then, by what fits:

1. the same model file and backend, and its state there: the state read back,
   then the tokens after the last checkpoint processed (the end of the last
   answer: a few);
2. a model of the same vocabulary: the tokens processed again;
3. another model (`-m`, or `/resume` from a vcode running another): the
   conversation written again from the events by this model's chat template,
   then processed.

Processing the tokens again happens in the background: the transcript is
there and the input accepts a message, which waits for it; the status line
shows the progress. At the end of it, a `full` session's state is written
(the same as going from `tokens` to `full`).

**The system prompt** stays the one the session started with: its tokens and
state depend on it. When what it was made of has changed since (the date,
the branch, AGENTS.md, the skills), the next message says so in a line, as a
`carry`.

**Two vcode on one session**: the one that has it holds its `lock`; another
opening it is offered a fork instead.

### The context's size

A session's state holds the rows of the tokens of its conversation, whatever
the size of the context they were processed in: a context's size changes
the memory vcode allocates, not what is saved. So the state follows the
conversation:

- `/context` changing the size is a `settings` event, and a session resumes
  in its last size (unless `--ctx` says another);
- when a smaller context makes the conversation smaller, the state is made
  smaller with it: the conversation is compacted to fit (a new segment,
  whose state is written from the summary), and the rows of the segment
  before are deleted (unless a fork uses them). This happens with `/context`
  going below what the conversation needs (80% of the new size, as today),
  and with a session resumed with a `--ctx` too small for it;
- `/context sub` only changes the subagents', which have no saved state.

A context too small for the conversation was refused by `/context` until
now; with sessions it compacts instead, saying so first, as when the context
fills up.

## Rewinding

Esc twice when the agent is idle and the input empty (or `/rewind`) lists the
user messages of the conversation; the one chosen goes back into the input,
to edit and send again, and the conversation and the files go back to how they
were before it:

- **The conversation**: the session forks there (see [Forks](#forks)): the
  new session goes on, the old one is kept as it was. With the state, the
  fork starts at once: the kv rows up to the message, and the checkpoint the
  message has. Without, its tokens up to there are processed again.
- **The files**: put back as they were in the snapshot taken before that
  message: what the agent's edits and commands changed, and the user's own
  changes since. Before putting them back, the tree as it is now is
  snapshotted too, and recorded in the old session: nothing is lost, only out
  of the way.

### Snapshots

A git repository of vcode's own, in `shadow/`, bare, whose work tree is the
working directory: never the project's repository, which it doesn't touch,
and the project needn't be one. Before each user message: `git add -A` then
`git write-tree` (fast once its index knows the files), and the tree's hash in
a `snapshot` event. Putting back: `git read-tree` and `git checkout-index`,
and the files the snapshot doesn't have but the tree has now removed. What the
`.gitignore` files ignore isn't snapshotted, so it isn't put back (`target/`,
`node_modules/`).

With `--sandbox`, the files change on the other machine: the shadow
repository is there, in the work directory's parent, and the commands run
there through the sandbox's ssh connection. A sandbox without git rewinds the
conversation only, and says so.

What a rewind can't undo, and says so when the commands since might have done
it: what is outside the working directory (packages installed, a database),
what was pushed or sent, and commits made in the project's repository (their
files come back, the commits stay).

The shadow repository is garbage-collected with the sessions: a tree no
session has a `snapshot` of goes with the next `git gc`.

## Forks

A fork is a session that starts as a prefix of another: rewinding makes one,
at the message chosen, and `/fork [TITLE]` makes one where the conversation
is: the files are left as they are, and vcode goes on in the fork (named
TITLE, or the parent's title with "(fork)"), the parent kept as it was, to
`/resume` later. Between turns only: with the agent working, `/fork` waits for
the turn to end, as a message would. The fork's first checkpoint is taken
then (with the state), so that it starts from its parent's rows at once.

A fork records its parent and where it forks (`parent: {id, seq, pos}` in its
`session` event), and keeps only what comes after:

- its events are the parent's up to `seq`, then its own;
- its state is the parent's kv rows up to `pos`, the parent's checkpoint at
  `pos`, then its own rows;
- its tokens are written whole, as any session's (they are small).

A parent is deleted from the user's view at once (`deleted` in its
`meta.json`), but its files go only when no fork uses them, and only what no
fork uses: the events up to the last fork point stay, and the state rows up to
the last fork's `pos`. Exporting a fork writes its parent's events in front of
its own: an export stands alone.

## The state's budget

The state of all sessions together is kept under `state_budget` (32 GB by
default): when a write would go past it, the state least recently used goes,
a whole segment at a time, until it fits. A fork's use counts as a use of the
parent's rows it starts from; evicting rows a fork uses makes the fork a
`tokens` session too. The system prompts' state counts, and goes when no
session's state uses it and it hasn't been used at startup for a while.

The events and tokens are never deleted but by the user (`delete`, `prune`).

## Titles

A session is named by its first message (cut to a line) until the model
names it: once the first answer is done and vcode idle, the model writes a
title (a chat of its own, thinking off, a few tokens: a second or two on the
35B-A3B), from the first message and answer. `/rename TITLE` names it, and
from then on nothing else does: a title of the model's arriving after a rename
is dropped.

## Subagents

A task's subagent is not a session of its own: its events go into the
parent's log (`task`), so that the transcript shows what it did when the
session is resumed, but not its tokens or state. Its report, the `task`
call's result, is part of the conversation as any result: a subagent is not
resumed, its work lives on in what it reported.

## Headless runs

`-p` saves its session as any other (`source: "headless"`), at the level of
the configuration or `--record`: `-p "…" -c` goes on with the last one,
`-p "…" -r ID` with another. They are left out of the picker and of a
bare `--continue` in the interface, unless asked with `--all`.
`--record none` saves nothing, as `-p` does today.

## On a vcode server

A conversation on a vcode server has its tokens and state there: the client
has only the text. So the server keeps them, under its own budget
(`vcode serve --state-budget`, in its own data directory), for the client that
made them:

- `Session(id, level)` tells the server which session the conversation is
  (a session begins with its first message, after the conversation is
  opened); at `tokens` and `full`, the server writes the tokens (and the
  state) as vcode does, under (client's key, session id), so that no other
  member of the collective can open it.
- `Resume(id, level, tokens)` asks a server to go on with a session it has:
  it reads the state back and checks it holds those tokens; if it hasn't it
  (evicted, another server, not `full`), it says so, and the client has the
  conversation written again there from its events (`Write`, as for another
  model).
- The client records, in `meta.json`, which server had the session, and asks
  that one first.

The protocol's version goes up to 3; servers take clients of version 2,
which ask none of it.

## Commands

| command | does |
|---|---|
| `vcode -c/--continue`, `-r/--resume [ID]` | go on with a session |
| `--record full\|tokens\|none`, `--state-budget N` | the level and the budget, for this launch |
| `vcode sessions list [--all] [DIR]` | the sessions of a directory (the current one), headless ones with `--all` |
| `vcode sessions rename ID TITLE` | as `/rename` |
| `vcode sessions delete ID` | delete a session (its files go once no fork uses them) |
| `vcode sessions export ID [-o FILE]` | the session's events, a fork's with its parent's, as JSON lines |
| `vcode sessions prune [--older-than 30d] [--all-dirs]` | delete sessions not updated since |
| `/resume`, `/rewind` (esc esc) | in vcode |
| `/fork [TITLE]` | go on in a fork of the session, from where it is |
| `/session`, `/session record LEVEL` | the session, and its level |
| `/rename TITLE` | name the session |

`/clear`, and `/pilot` (which starts a new conversation), start a new session;
the one before is kept.

## What biv needs

- **The state on disk**: a snapshot written and read in parts, versioned and
  checked: the model's fingerprint (from its GGUF header and tensors' layout,
  not the whole file), the backend and its types, whether the MTP head drafts
  (a drafting session needs its history). Restoring from the rows `0..n` of
  the attention layers and a checkpoint of the recurrent states at `n`;
  copying out the rows `a..b`, and a checkpoint, of a session.
- **A conversation written from its messages**: adding a user message, an
  answer (reasoning, text, calls) and the tools' results to a chat without
  generating, as the chat template writes them, to rebuild a session from its
  events for another model.

## Stages

1. **Events and tokens**: the JSON reader and writer, the configuration
   file, the log, `meta.json`, the levels `tokens` and `none`,
   `-c/--continue` (`--ctx` losing `-c`), `-r/--resume`, the picker,
   `/rename`, titles, `vcode sessions`. Resuming processes the tokens again.
   Nothing new in biv.
2. **The state**: biv's snapshots on disk, the level `full`, the budget, the
   system prompts' state saved (a faster start, too), `/context` compacting
   rather than refusing.
3. **Rewinds**: checkpoints, forks and `/fork`, the shadow repository.
4. **Another model**: biv's conversation from messages, sessions rebuilt from
   their events.
5. **Servers**: the state kept on the server, `Resume`, protocol 3.

### Stage 1, as built

- **Levels**: `full` was accepted, and saved what `tokens` does, until
  stage 2.
- **Resuming** processes the tokens of `tokens.bivt` again (biv's
  `Chat::restore_transcript`): 2k tokens in 2.5 s on the 35B-A3B. The
  vocabulary is checked first (`model.vocab`: its size and a hash of its
  tokens' bytes), and a session can go on with another model that has the
  same; otherwise it is refused, until stage 4. A session whose system prompt
  changed (another vcode, other skills) goes on with its own, and the model
  is told with the next message. Remote conversations (`--compute` on a
  server) are saved but refused at resume, until stage 5.
- **The header** has `model: {spec, name, vocab}` rather than a file and a
  fingerprint, and no `parent` (no forks yet).
- **Calls** are two events: `call` (`id`, `tool`, `title`, `diff`) when it
  starts and `done` (`id`, `ok`, `summary`, `output`: what the transcript
  shows, 64 KB at most) when it ends; then `results` (`texts`: what the
  model got, after every call of the turn). A diff is `[["s"|"r"|"a", line,
  text], …]` (same, removed, added), `["g"]` for a gap.
- **Other events**: `answer` has `thinking`, `thought_ms`, `text`, `calls`
  (`name`, `args`), `stats`, `interrupted`; `user` has `shown` when the
  transcript showed something else (a skill's `/NAME args`); `carry` has
  `shell` (`cmd`, `ok`, `output`) for a `!` command, and `first` for a
  compaction's summary; `plan` is the pilot's plan as `update_plan` made it;
  `info` and `error` are the main agent's notes in the transcript. No
  `snapshot` or `checkpoint` yet.
- **A crash**: the events after the last `turn` are replayed as they are,
  not marked as lost.
- **The picker** is in the interface's bottom panel: ↑/↓, enter, `d` twice
  to delete, `a` for the `-p` runs' sessions (shown by themselves when
  there are no others), esc. No renaming from it, no time estimate.
- **Locking**: the session's `lock` file, `flock`ed while a vcode has it
  open; it is tried for 300 ms, since a process being started holds a copy
  of it for a moment.
- **Titles**: the model's is written on a small chat (8k tokens) after the
  first answer, while vcode waits for the next message; not for `-p` runs.

### Stage 2, as built

- **biv** copies a sequence's state out in
  parts: `Session::rows(a, b)` (the rows of the layers attending to every
  position, and the MTP head's history, one row behind) and
  `Session::checkpoint()` (the delta net states, the rows a sliding window
  sees, the MTP head's last hidden state), and puts them back
  (`put_rows`, `put_checkpoint`), through the batch scheduler too.
  `Chat::state_rows`, `Chat::checkpoint` and `Chat::restore_state(transcript,
  rows, checkpoint)` wrap them: the tokens before the first rows and after
  the checkpoint are processed, and the checkpoint carries a hash of its
  tokens. `biv::state` writes them as records (a header, then the data,
  read and written without a second copy), each with the engine's
  `state_id`: the backend's layout (`metal f16`, `cpu f32`) and the
  model's fingerprint, a hash of its GGUF's metadata, tensors' layout and
  first bytes. CPU and Metal have it; CUDA and Inkling on Metal refuse,
  and their sessions resume from their tokens. On the 4B, the 35B-A3B
  (drafting, batched) and the CPU, a chat restored from its state answers
  as the chat it came from, to the token (biv's `examples/state.rs`).
- **The files** are as above; a prefix's name is a hash of the state id and
  of its exact tokens, so that a session finds the rows it starts after
  from its own transcript (its segment's first rows say where), and a
  conversation starting with the same system prompt finds them too. A
  prefix written as a conversation starts has a checkpoint (it starts the
  next ones without processing: 0.02 s for 1944 tokens, against 3.1 s); one
  written by a session, rows only. Prefixes are written at the level
  `full` only, for every role's system prompt.
- **When**: at the end of each turn (that is, before each user message),
  the rows since the last write are appended, in records of 4096 tokens
  copied out one at a time, and a checkpoint is written. On the agent's
  thread, not one of its own: a turn's rows take a fraction of a second,
  and the 1.7 GB of a session of 77k tokens written at once about a second.
  Every checkpoint is kept (66 MB each on the 35B-A3B), for rewinds.
- **Resuming** takes the last segment's last checkpoint that its rows
  reach, within the tokens processed; rows written past it (a turn cut
  short) are cut off. 77k tokens resumed in 0.7 s, against 175 s processed
  again. When the state can't be used (gone, refused, another model or
  backend), the tokens are processed, then the state written again (a
  session whose state was evicted stays `full`: it is written again the
  next time it is resumed).
- **The budget** weighs segments and prefixes alike, least recently used
  first (by their files' modification times, which a resume or a start
  touches), after each write; the segment being written isn't evicted.
  Sizes are powers of 1000 (`32g` is 32 GB), as they are shown.
- **The context**: `/context` moves the state to the new session in memory
  rather than processing the tokens again, and compacts a conversation too
  large for the new size first. A session resumed with a `--ctx` too small
  is resumed in a context large enough, then compacted down to it.
- **Shown**: `/session` says the state's size and the budget's use, and the
  picker marks the sessions resumed from their state (`state`), without a
  time estimate.

### Stage 3, as built

- **Messages**: a `user` event has `pos`, `pending`, `generated` (the
  conversation's tokens before it, those not processed yet, those the
  model generated) and `segment` (the compactions before it), what a
  rewind cuts the tokens at. A compaction writes the conversation it ends
  as `tokens.<segment>.bivt`, and a compaction that fails (cleared) is a
  `compact` event too, without a summary. Messages of sessions from before
  stage 3 have none: they weren't listed for rewinds until stage 4.
- **Rewinds** list the session's messages (a fork's parent's included) in
  the interface's bottom panel, the last selected; enter rewinds. The
  conversation then is the current one cut at `pos` (or, before a
  compaction, that segment's tokens), and its state, when the session's
  has a checkpoint there (a turn's end: every message but the first
  after a resume from tokens), is its parent's; otherwise its tokens are
  processed, from the system prompt's state in `prefixes/` when it starts
  with this conversation's (a rewind to the first message: 0.4 s rather
  than 3). The fork is then resumed as any session (0.4 s from the state
  on the 35B-A3B), its message put back in the input. Rewinding says how
  many files were put back, and whether commands (`bash` calls, `!`)
  ran since.
- **Forks**: `meta.json` and the header have `parent: {id, seq, pos}`; a
  fork's `events.jsonl` has its header then its own events, its `seq`s
  after its parent's; `Store::load` and `export` put the parent's before
  `seq` (recursively) after the header. A fork's tokens are written whole,
  with its parent's segments' before its own (`tokens.<n>.bivt`, small).
  Its state is `state/0.base` (`<parent id> <segment> <pos>`: 28 bytes)
  until it writes rows of its own: its rows before `pos` are those of the
  parent's segment, and its first checkpoint the parent's at `pos`; the
  base may name the parent's own parent, when the checkpoint is there.
  Reading it back follows the bases up to the first segment, then the
  system prompt's prefix.
- **Kept for forks**: a session deleted (`d` in the picker, `vcode
  sessions delete`, `prune`, `/session record none`) that has forks gets
  `deleted` in its `meta.json`, is hidden, and keeps its events and the
  state segments forks' bases name; it goes when its last fork does. A
  compaction, the level going down from `full` and a state written again
  keep those segments too, and a session's segments are never numbered
  again. A segment a fork starts from is touched when the fork is read
  back or written, so that the budget evicts it after the fork; evicted
  anyway, the fork resumes from its tokens.
- **A fork left empty** (a rewind, then nothing sent) is deleted when vcode
  leaves it for another session, and at the next startup if vcode quit in
  it. A `/fork` followed by nothing is deleted the same way.
- **Snapshots**: a `snapshot` event (`tree`, `place`: `here` or the
  sandbox's label) before each user message, at the levels `tokens` and
  `full`; `why: "rewind"` for the one a rewind takes before putting the
  files back. The shadow repository is `shadow/<dir>-<hash>.git` (with
  `--sandbox`, `.vcode-shadow/<name>.git` next to the work directory
  there), its index shared by the sessions of the directory (a vcode
  snapshotting while another does waits for git's lock), and each session's
  snapshots are commits on `refs/vcode/<id>`, so that git keeps them; the
  ref goes with the session, and `prune` runs `git gc --auto`. The
  project's `.git/info/exclude` is the shadow's too. A file new since the
  last snapshot over 16 MB is left out from then on (listed in the
  shadow's `vcode-big`), and a directory with over 100,000 files not
  ignored isn't snapshotted at all. Putting back is `git read-tree --reset
  -u`: only the files that differ are written, those the snapshot doesn't
  have removed (and the directories they empty). On this repository, a
  snapshot takes 50 ms the first time, 25 ms then. Snapshots that fail
  (no git) are said once, and rewinds then put back the conversation only.
  Not tested in a sandbox yet.

### Stage 4, as built

- **biv**: `Chat::write(&[Message])` writes messages (`User`, `Results`,
  `Answer { reasoning, text, calls }`) after the conversation, each message
  then its answer, as the chat template writes them, and processes them
  without generating; the chat is then as after the last answer
  generated (its end token pending). A turn's tokens come from the same code
  as `send`'s and `send_tool_responses`'s; an answer's from the template
  rendering it after a stand-in message, less the generation prompt, cut at
  the end token. Calls' arguments that read as JSON (numbers, booleans,
  arrays, objects) are given to the template as that. Reasoning is written
  only when the chat thinks. With the compiled templates (Qwen3.5 to 4,
  Flint, Inkling-2) and the built-in ChatML; Flint's and Inkling's built-in
  formats refuse. Tested against scripted generations: the tokens written
  are those generated, with Inkling-2's template and Qwen3.6's (compiled
  and built-in, thinking on and off).
- **Which model's**: a `model` event (`spec`, `name`, `vocab`, `system`:
  the system prompt's hash) marks a conversation written again; the model
  in force at a point of the events is the last one's before it, else the
  header's. It updates `meta.json`'s `model`, so that `-c` goes on with
  the new model. The note on the system prompt compares with the last
  `model` event's.
- **Resuming** writes the conversation again when the vocabulary in force
  differs from this model's, or there are no tokens (its model ran on a
  vcode server); the remote refusal stays for stage 5. The messages come
  from the events since the last compaction: a `user` event's text after
  the `carry`s since the one before (those marked `first` in front, as the
  agent keeps them), `results`, `answer` (`thinking`, `text`, `calls`); a
  message without its answer (it failed, or vcode ended before) is left
  out, and so are subagents' events. The context's size is estimated from
  the texts' tokens before (16 tokens a message for the template's). Then
  the state is dropped and written again, with the tokens. The next
  message carries a note that the conversation started on another day,
  with another model.
- **Rewinds** to a message from before a `model` event (or without `pos`:
  sessions from before stage 3, now listed too) make a fork without
  tokens, which resuming writes again for this model.
- **Measured**: a session of the 35B-A3B (a read, its result, reasoning)
  went on with Inkling-2-Mini (rewritten in 0.5 s, the code word and the
  file's animal known), then `-c` went on with Inkling-2 from its tokens,
  then `-m` the 35B-A3B again listed the four messages, Inkling's answers
  included; a rewind from the 35B-A3B to a message of Inkling's time
  rebuilt the fork (2302 tokens) and it knew the two messages before.
  Inkling-2 on Metal gives no state to save (biv's `state_id`): its
  sessions keep their tokens only.

### Stage 5, as built

- **The protocol** (version 3, servers taking 2 and 3): `session {id?,
  level}` (no reply: the server writes what it has at once), `resume {id,
  level, tokens}` (`ok`, or an `error` saying why: not kept there, another
  vocabulary, another number of tokens), `write {messages}` (biv's
  `Chat::write` on the server; `ok`). A client of version 3 talks to
  servers of version 3 only.
- **The server** keeps sessions in `<data>/serve/sessions/<client's key>/<id>/`
  (`meta.json`: model, vocabulary, level, tokens, updated; `tokens.bivt`;
  `state/`) with its own `prefixes/`, the same code as vcode's
  (`state::save`, `restore`, `trim`) under `vcode serve --state-budget`
  (32 GB by default) across its clients. It writes after every change of
  the conversation (a turn, a write, a clear, a resize, a reconfigure), the
  tokens even when cleared (a compaction), so that its count is the
  client's. Ids are checked (letters, digits, `-`, `_`): a client reaches
  its own directory only. Sessions not updated for 30 days are deleted when
  `vcode serve` starts. A level a later vcode sends that it doesn't know is
  `tokens`, so that nothing is deleted by mistake.
- **The client** tells the server of the session when it begins, after a
  resume, a fork and `/session record`, and that it is no session's before
  clearing to leave one (`/clear`, pilot mode, a resume), so that the
  session left stays as kept. `meta.json` has `server`. A resume reopens
  the main conversation on that server if it is another one (a slot free
  there), asks it for the session with `meta.json`'s `tokens`, and writes
  the conversation again there when it can't: a session that went on
  elsewhere since (here, another server) has another number of tokens.
  `/session record none` deletes the server's copy. Forks and rewinds of a
  session on a server are written again from the events, as for another
  model; `forkable` no longer refuses them.
- **Measured** (Qwen3.5-4B, a server on this machine, a collective and its
  relay on 127.0.0.1): resumed from the server's state in 0.6 s (2140
  tokens, 33 processed for the next message); the server's copy deleted,
  the conversation written again there (0.9 s), then read back the next
  time; going on here (written again: its tokens were the server's), then
  on the server again (another number of tokens: written again). The
  protocol and the store are tested over TCP with a real model
  (`remote_sessions_kept`, `--ignored`).

## Prior art

How the others do it, and what was taken:

- **Codex** keeps a session as JSON lines, in `~/.codex/sessions/YYYY/MM/DD/`,
  with a SQLite index made again from them when it is out of date; resumes from
  its last compaction and what follows; makes the file only once the session is
  used; forks and rewinds into a new file that points into the old one, never
  changed; has the subagents' sessions apart, linked to their parent. Its
  history format changed under it once (two live side by side), and the
  sessions' code is ~60k lines. Taken: the log as the record, the file made
  late, forks that point into their parent.
- **opencode** keeps everything in one SQLite database (it moved from JSON
  files, then to a second schema), with a server owning the sessions and the
  interfaces its clients; titles by the model, kept from being overwritten by a
  rename; rewinds that put the files back from a shadow git repository; a
  turn cut by a crash resumed at restart. A SQLite schema the macOS system
  library didn't support broke every session on macOS 12 once. Taken: the
  shadow repository, the titles, ids that sort by time.

Neither has a resume that costs anything: the model's state is the thing they
don't have to keep, and the one vcode must.
