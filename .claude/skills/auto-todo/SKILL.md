---
name: auto-todo
description: Work the TODO.md backlog unattended - one entry per turn in a fresh context, GPU entries skipped while the driver is a card-served model. Use with /goal or /loop.
---

# Unattended backlog run

`next-todo` is one entry per run, started by a person. This is the driver
form: `/goal` (or `/loop`) keeps the session going and each turn is one entry.
`next-todo`'s steps 2-5 (check before booking, kill-gate on a sample, do it,
write it up, verify and commit) apply unchanged. This file adds only what a
loop needs: who may take the card, where an entry's context lives, and when to
stop.

## 0. Starting the run

Two forms, both one command:

* `./todo-run.sh` - **foreground**: arms goal mode over RPC, submits
  `/skill:auto-todo`, and streams the run to this terminal - goal state with
  its token count, turn boundaries, the assistant's text, each tool call and
  its result truncated. Ctrl-C stops the run.
* `./auto-todo.sh` - detached in a `pad-autotodo` scope. `./auto-todo.sh
  status` shows the scope and the last frames, `tail -f
  logs/auto-todo.log` watches it, `./auto-todo.sh stop` stops it. Use this
  when the run must outlive the terminal.

This skill cannot arm continuation by itself: goal mode is host-side, and a
model has no goal tool in a TUI session. The run is a second session on the
same model server, and Strata declares no parallel slots, so the two sessions
serialize on one slot — start it when you are not driving the TUI, or give it a
remote model (`MODEL=provider/id ./auto-todo.sh`), which also unlocks the GPU
entries.

## 1. Who is driving decides the GPU

The driver's own model runs on the same 4070 as the pipeline. Measured
2026-10-08: `strata` 9754 MiB and `strata-vision` 1216 MiB, 11.5 GB of
12.3 GB, 100% util, 131 W, with `pad-pipeline.scope` inactive - the card was
entirely the agent's inference. `~/Strata/start-lan.sh` shares the card with
llama-swap, one or the other.

* **Driver is a card-served model** (`strata/*`, `llama-swap/*`): work only the
  **Runs without the card** section of `TODO.md`. A GPU entry is skipped with
  the reason "the card is the driver's own inference". Never
  `systemctl --user stop pad-pipeline.scope` and never `./gpu-job.sh` in this
  mode: a fine-tune on a card that is answering the driver's own requests
  measures contention, not the stage.
* **Driver is a remote model**: `next-todo`'s GPU rule applies in full,
  including taking the card and `./run-all.sh` + `./status.py` afterwards.

Check `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader`
and `systemctl --user is-active pad-pipeline.scope` at the start of every turn,
not once per run: llama-swap loads and unloads stage models on its idle
timeout, so the card's holder changes mid-run.

CPU work is unaffected by a busy card: `taskset -c 8-19 env PAD_DEVICE=cpu ...`
runs on cores 8-19 while the card is saturated.

## 2. One entry, one fresh context

The entry's reading, probing, and editing go to a `task` subagent, not into
this session. A subagent starts blank and its context is discarded when it
settles - that is what keeps a 30-entry run from carrying 30 entries' tool
noise in the driver.

* The brief is self-contained: the entry's path, its four header lines, the
  `docs/measured/... § id` it cites, the code it names, the acceptance, and the
  standing rules it needs (kill-gate on a sample, retire-not-delete, a bound on
  every quoted number, `probes/` for a cited figure, no store experiments,
  `dupes.last()` as the last ORDER BY key).
* Use `task`, not `scout`, for a measurement pass: a scout has no shell, so
  `nvidia-smi` and `./status.py` are out of its reach. Measured 2026-10-08 on
  entry 122, where the card reading had to be inferred from the pipeline log
  instead of taken. `scout` is for reading an entry and its citations.
* This session does not read the entry's files first; the subagent reads them.
* The subagent returns: the finding with its bound, rows and columns touched,
  files changed, and the entry's new `Left:`. It does not commit.
* **The write-up and the commit stay with the driver** (`next-todo` steps 4-5):
  the docs file, the entry file, `TODO.md`'s ranking line, the "Where the spent
  numbers went" table, `pytest`, and the commit touch other entries' lines, so
  they belong to one writer.
* One entry per turn. Never two subagents on one entry, never a subagent that
  commits, never a subagent that takes the card.
* A subagent that runs a bulk `UPDATE`, writes `state`, `path` or
  `clean_path`, or does DDL is checked by a **second** fresh-context subagent
  against the escalation rules when `ask-opus` is out of usage: its brief
  carries the exact SQL, how many rows it can touch, and the repo rules, and
  its reject is a veto. Unattended, take the conservative, reversible option.

## 3. Dropping the finished entry

After the commit, save the state and roll the window:

1. `context_notes` with the running state: entries done this run with their §
   ids, entries blocked and the reason, the next entry in ranking order, and
   the driver's GPU mode.
2. `new_context` — rollover at the next safe boundary keeps the notebook and
   complete recent tool units and calls **no summarizer**. Needs
   `compaction.experimentalContextManagement: true`; without it, `/handoff`
   after each entry.

Compaction is the fallback, not the mechanism. On the local
`openai-completions` route `remote` is unavailable; `snapcompact` needs a
vision model (strata declares `input: [text, image]`, so it works); `handoff`
and `soft` each spend a request on the card that is already answering the
driver.

## 4. Stop

Stop the run, and say so with the skip list, when:

* every remaining entry is blocked on the owner's cards, a decision the file
  marks as the owner's, or a dependency that is not done — mark those todos
  `blocked`, which is what stops goal continuation;
* the driver is a card-served model and only GPU entries are left;
* an entry retires more than its own estimate (stop and report, per
  `next-todo`);
* the GPU mode check finds the card free *and* the pipeline down *and* a GPU
  entry is top-ranked while the driver is remote — that is a person's call, not
  this run's.

## 5. Driver

```
/goal Work the TODO.md backlog with /skill:auto-todo, one entry per turn in
ranking order. Skip owner-blocked entries, and GPU entries while the driver is
a card-served model. Keep TODO.md, the entry files, and the todo list current;
commit each finished entry. Continue until every remaining entry is blocked.
```

Bounded form: `/loop --until 'test -f scratchpad/auto-todo-stop'
/skill:auto-todo`, and `touch scratchpad/auto-todo-stop` at the stop condition.
`/loop 12 /skill:auto-todo` runs twelve entries.
