---
name: next-todo
description: Pick the highest-ranked TODO.md entry that can be finished without the owner, do it, write it up and commit. Use when asked to "do the next todo", "work the backlog", "/next-todo", or to pick up work autonomously.
---

# Do the next doable TODO entry

The owner's standing answers (2026-09-30): skip what needs them, take the GPU
when an entry needs it, write to the store as the entry says, commit on the
current branch. CLAUDE.md's rules all apply. This skill only decides *which*
entry and *when it is done*.

## 1. Pick

Read `TODO.md` top to bottom: the link order is the ranking. Walk "Runs
without the card" first, then "Needs the GPU". For each entry, open its file under
`todo/` and read the four header lines and the latest dated note or `Left:`.

**Skip** an entry when its *next step* is any of these, and note one line
why:

* the owner's cards or labels (`/label`, `/pairs`, "a person", "N cards of
  the owner's time", "read the ... deck");
* a decision the file marks as the owner's call, or an open question with no
  yardstick ("No yardstick, not ready");
* a dependency that is not done: "behind 78", "waits for build step 1",
  "blocked on entry 14", "after 68", "once 101's chips exist". Check
  `todo/done/` before trusting a "behind N".
* a "low priority" entry while any non-low one is doable.

The first entry left is the one. If none are, report the skip list and stop.
Do not start a second entry in the same run.

## 2. Check before booking

* `git status`: a dirty tree means someone else is mid-change. Stop and say
  so.
* `./status.py` and `systemctl --user is-active pad-pipeline.scope`.
* Read the docs the entry cites (`docs/measured/... § id`) and the code it
  names. If the entry's premise was cut by a later section, that is the
  finding: update the entry and its ranking, commit, stop.
* **Kill-gate on a sample first.** If the entry has a kill condition,
  measure it on a few hundred rows before any corpus-wide pass. A killed
  entry is a finished entry.

## 3. Do it

* **GPU**: `systemctl --user stop pad-pipeline.scope`, run through
  `./gpu-job.sh <name> ...`, watch `logs/pad-job-<name>.log` with Monitor
  (not sleep). When done, or on any failure path, `./run-all.sh` then
  `./status.py`. Leaving the pipeline down is the one real mistake.
* **CPU benches** while the pipeline runs: `taskset -c 8-19 env
  PAD_DEVICE=cpu ...`.
* **Store writes** follow the entry's plan. Schema changes: pipeline stopped,
  `alembic upgrade head`, restart. Retirements only through `ingest.retire`; nothing
  is deleted. Anything that retires more than the entry's own estimate
  stops and reports instead of proceeding.
* A number that is quoted goes through a script in `probes/`, with its
  bound (`util.ci`, bootstrap, TOST) and what the bound is a fraction of.
* Long passes print progress and run in their own scope.

## 4. Write it up

* New measurement: a file under `docs/measured/<topic>/<id>-<slug>.md`, with
  its line in the topic's list and the parent. Take the next free `§ 14xx`
  id by grepping the topic indexes.
* Entry finished: `git mv` it to `todo/done/`, drop its line from
  `TODO.md`, add its row to the "Where the spent numbers went" table. Entry
  partly done: update its file (dated note, new `Left:`) and its one-line
  summary in `TODO.md`; move the line if its worth changed.
* Touched a `browse*.py`: `./restart-browse.sh`.

## 5. Verify and commit

* `env -u PYTHONPATH .venv/bin/python -m pytest -m 'not store'`, plus the
  store tests for any module touched. Say what passed and what was already
  failing.
* One commit on the current branch, no push, in the house style:
  `entry N: <finding, with its bound> (§ id)`.

## 6. Report

Which entry, the result with its bound, what changed in the store (rows,
columns, passes), pipeline state from `./status.py`, and the skip list with
one reason each.
