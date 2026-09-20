# § 10. The pipeline's own bookkeeping, audited (2026-09-03)


A read of every module against the rules in CLAUDE.md, and then against the
live store rather than against a reading. Four bugs, three ideas killed by the
numbers, one question that can no longer be answered.

**Four rows that could never leave a pending set.** The rule is that a row
which fails permanently must be healed or retired, because the scheduler runs
the cheapest stage with work and one immortal row starves everything below it.
Three places broke it and one made it likely:

* `ingest.retire` cleared `captions`, `stats`, `emb_text`, `dupes` and
  `images`, but not `align`. Every other stage pends on a query over `images`,
  so a retired row leaves those sets by construction - `neighbours` pends on a
  query over `align`, so its orphan is an image that stage can never caption
  and never stops asking about. 22 such rows in the live store.
* `neighbors.run` then dropped exactly those rows again on the other side
  (`ids = [i for i in want if i in per]`), so an image with no vector - which
  `clean` also produces whenever it rewrites a file and calls `embed.forget` -
  was flagged, skipped, and flagged again forever. `""` is already this
  stage's answer for "the neighbours did not agree"; it is now also the answer
  for "there was nothing to ask about".
* `neighbors.topk` raised `selected index k out of range` on any store holding
  fewer than K=16 vectors. `dupes.semantic` had the `min(k, ...)` cap already.
* `db.connect()` ran `DROP VIEW`/`ALTER`/`CREATE INDEX` in **every process**,
  which is a write on a file four writers share; the test suite reproduced
  `database is locked` raised out of `connect()` itself. The DDL now runs only
  when `PRAGMA user_version` differs from a crc32 of `SCHEMA + VIEWS +
  ADDED_COLUMNS`, so it re-runs exactly when that text changes.

**A stage scheduled on one row set and working another.** `pipeline.STAGES`
states each stage's pending query and the runner then writes its own; two had
drifted. `attrs.focus` selected on `artist_text IS NULL` alone while
`artist-focus` was scheduled on "...and it has a caption and no facets yet"
(532,916 rows against 532,313 - 603 wasted LLM calls today, and unbounded once
the backlog thins), and `groups.run` cut sheets with no embedding while `split`
claimed to wait for one, which is the case `groups.sheetness` exists for. The
predicate is now one string used by both.

**`retire` must not touch `verdicts`, and the reason generalises.** The first
version of the fix above cleared verdicts too, on the same "no orphan
references" logic. That is wrong: `verdicts` is 119 hand-typed rows over 19
images, 6 of which survive **only** because retire left them alone, and the
`/label` flow itself writes `is_pixel_art ok=0` and then retires the image. The
distinction is not "is it an orphan" but **is it derived**: `align` is one dot
product away from being rebuilt, a human's judgement is not. Note the same
argument against `retire` deleting `captions`, which is where `gt-human` lives
- 868 gt captions, and the `/label` flow types a subject and then rejects the
image. TODO entry 16.

**Three optimisations that the numbers killed.** Each looked right on the code
and lost to the pending counts:

* *Fold `stats` into the `clean` worker* - both decode the same PNG, one right
  after the other. But `stats` is 694,682/694,682 with **0 pending**: the saving
  applies only to newly scraped rows, on the CPU lane, which is not the
  constraint (the LLM stages are, at 68 days). Against that, `measure()`'s
  float32 copies would land inside a worker already capped at `RLIMIT_DATA` 4 GB
  - the ceiling that got the parent oom-killed once already.
* *Move `embed-text` behind `attrs`* - `attrs` deletes `emb_text` when it writes
  `merged`, so every image is text-embedded twice. But `emb_text` is
  693,816/694,682, already built from the raw captions, and `attrs` has reached
  1,184 images. The second embed is paid lazily and only by rows `attrs`
  reaches, which entry 8 says will not be most of them; reordering would leave
  text search unbuilt for the majority instead.
* *`notpix` ahead of `embed-naflex`*, so the two base-SigLIP2 stages are
  adjacent - one model load per full drain, a few seconds, against a change to
  a documented stage order.

**`align`'s chunk is worth raising, but not the way it looks.** Measured:
`align.pending(limit=256)` costs 0.37s against ~1.03s of work per chunk, so
26% of the stage is its own pending query; at limit 2048 the same query costs
0.35s over 8.3s, i.e. 4%. The trap is that `align.run`'s inner `batch` also
defaults to 2048 *phrases*, which `cli.py` documents as a 2.6 GiB activation
that OOMs while anything else holds the card - today `limit=256` hides that by
never filling a batch. So the change is `limit=n*8, batch=512`: the fixed cost
is amortised and the activation stays under 1 GiB, below where it is today's
documented hazard. Worth ~15 minutes per corpus pass, and `align` runs the
corpus more than once (every tower change forces a `--redo`, and each of
`artist-focus`'s 532k rows adds an `artist` source to its per-source pending
set).

**Whether `dhash` earns its place can no longer be measured.** phash holds
5,033,834 pairs and dhash 5,589,097, and **neither has a single survivor at or
above the veto**: `dupes --apply` retired those images and `retire` deleted
their pairs, so both methods' `max(cos)` is exactly the cut (0.98999995 and
0.98999989). The comparison needs a fresh `pad dupes` run to exist at all -
which is what § 11 then did, regenerating both candidate sets in memory rather
than reading them off the table. dhash stays.
