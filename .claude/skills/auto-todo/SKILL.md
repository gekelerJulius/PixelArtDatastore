---
name: auto-todo
description: Work the TODO.md backlog unattended - one entry per turn, each in a fresh subagent context, GPU entries
skipped while the driver is a card-served model. Works under Claude Code (/loop, /goal) and under the Strata/pi driver
(./auto-todo.sh). Use whenever asked to run the backlog unattended, in a loop, or "until everything left is blocked".
---

# Unattended backlog run

`next-todo` does one entry, started by a person. This skill is the loop: each turn is one entry, worked by
`next-todo`'s steps 2-5 unchanged (check before booking, kill-gate on a sample, do it, write it up, verify and
commit). This file adds only what a loop needs: how it starts, who may take the card, where an entry's context
lives, and when it stops.

## Two drivers

The steps are the same under both drivers. Only the mechanics differ.

| | Claude Code | Strata / pi |
|---|---|---|
| start | `/loop /auto-todo` in a session, or `/goal` with the objective in § 4 | `./auto-todo.sh` (detached `pad-autotodo` scope); `watch`, `status`, `stop` |
| the model | remote (Anthropic), so the card is free to take | `strata/*` or `llama-swap/*` on this 4070, unless `MODEL=provider/id` |
| an entry's worker | the `Agent` tool, `general-purpose` (it has a shell); `Explore` only to read | a `task` subagent (`scout` has no shell, so no `nvidia-smi`) |
| a second check of a risky write | a second `Agent` with the exact SQL | `ask-opus`, else a second `task` |
| between entries | nothing: the worker's context is discarded, and compaction is automatic | `context_notes`, then `new_context` (needs `compaction.experimentalContextManagement`), else `/handoff` |
| stop | end the `/loop` (`ScheduleWakeup` with `stop`) or let the `/goal` condition hold | mark the remaining todos `blocked`; `./auto-todo.sh stop` |

Under Strata, the run is a second session on the same model server, and Strata declares no parallel slots. Start
it when nobody is driving the TUI, or give it a remote model.

## 1. Who is driving decides the GPU

- **The driver is a card-served model** (`strata/*`, `llama-swap/*`). Work only "Runs without the card". Skip a GPU
  entry with the reason "the card is the driver's own inference". Never stop `pad-pipeline.scope` and never run
  `./gpu-job.sh`. On 2026-10-08 the driver held 11.5 of 12.3 GB at 100% use, so a bench would measure contention.
- **The driver is remote** (Claude Code, or `MODEL=provider/id`). `next-todo`'s GPU rule applies in full, including
  `./run-all.sh` + `./status.py` afterwards.

Check `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader` and
`systemctl --user is-active pad-pipeline.scope` at the start of every turn. llama-swap loads and unloads models on
its idle timeout, so the card's holder changes mid-run. CPU work runs on cores 8-19 whatever holds the card
(`taskset -c 8-19 env PAD_DEVICE=cpu ...`).

## 2. One entry, one fresh context

The entry's reading, probing and editing go to the worker subagent, not to the driver's session. That is what
keeps a 30-entry run from carrying 30 entries' tool output.

- The driver does not read the entry's files first; the worker does. The brief is self-contained:
  - the entry's path and its four header lines;
  - the `docs/measured/... §` it cites and the code it names;
  - the acceptance;
  - the rules it needs: kill-gate on a sample, retire, never delete, a bound on every quoted number, `probes/`
    for a cited figure, `dupes.last()` as the first ORDER BY key.
- The worker returns the finding with its bound, the rows and columns it touched, the files it changed and the
  entry's new `Left:`. It does not commit, and it does not take the card.
- **The write-up and the commit stay with the driver** (`next-todo` steps 4-5). The docs file, the entry,
  `TODO.md`'s line, the spent-numbers table (`todo/spent-numbers.md`), `pytest` and the commit all touch other entries,
  so they have one
  writer.
- One entry per turn, and one worker per entry.
- A worker that runs a bulk `UPDATE`, writes `state`, `path` or `clean_path`, or does DDL is checked by a second
  fresh worker before it lands. That worker gets the exact SQL, how many rows it can touch and the repo rules, and
  its reject is a veto. Unattended, take the conservative, reversible option.

## 3. Stop

Stop, and report the skip list, when:
- every remaining entry is blocked on the owner's cards, on a decision the file marks as the owner's, or on an
  unfinished dependency;
- the driver is card-served and only GPU entries are left;
- an entry retires more rows than its own estimate (`next-todo` stops and reports).

## 4. Objective

```
Work the TODO.md backlog with the auto-todo skill, one entry per turn in ranking order. Skip owner-blocked
entries, and GPU entries while the driver is a card-served model. Keep TODO.md and the entry files current;
commit each finished entry. Continue until every remaining entry is blocked.
```

Claude Code: `/goal <objective>` or `/loop /auto-todo`. Strata: `./auto-todo.sh` passes it as `OBJ`, and
`/loop --until 'test -f scratchpad/auto-todo-stop' /skill:auto-todo` is the bounded form.
