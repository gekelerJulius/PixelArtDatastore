# The pipeline's own bookkeeping, the schema, and the test suite

Part of the measurement log; [the index](README.md) maps every section to its file. Append new sections at the end of the file whose question they answer, under the next free id, and correct an old one with a new one rather than editing it.

## 10. The pipeline's own bookkeeping, audited (2026-09-03)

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

## 10b. The scheduler pays 7.8s a step to be told nothing changed (2026-09-03)

**Half-fixed - see § 10c.** The memo below keeps only a *true zero*, and a
stage parked below its `BATCH_FLOOR` never says zero, so it kept being probed
every chunk. The numbers here stand; the fix was completed on 2026-09-05.

`step()` walks its lane's stages in cost order and runs the first with work.
The walk is not free, and in the state the pipeline is actually in - the cheap
stages caught up, the whole backlog at the bottom of the list - it is most of
what the cheap stages cost. Timed per stage, on 694k rows, with `pad variants`
running beside it:

| stage | lane | pending | probe at n=64 |
|---|---|---|---|
| clean | cpu | 0 | 0.000s |
| stats | cpu | 0 | 1.128s |
| sign | cpu | 0 | 0.000s |
| embed-image | gpu | 0 | **1.390s** |
| split | cpu | 0 | 1.204s |
| embed-naflex | gpu | 0 | **1.379s** |
| notpix | gpu | 0 | **0.797s** |
| caption-florence2 | gpu | 0 | **1.125s** |
| caption-wd-tagger | gpu | 0 | **1.114s** |
| align | gpu | 444,160 | 1.419s |
| attrs | gpu | 514,661 | 0.000s |

**7.8s on the GPU lane and 2.3s on the CPU lane, per `step()`.** The bold rows
are the five empty stages the GPU lane walks past to reach `align`, whose own
chunk is ~8s of work: the probe was ~45% of that stage.

`LIMIT` is why the stages with work are cheap and is exactly why the empty ones
are not. `_at_least` asks `SELECT 1 FROM (pending) LIMIT 64`, and sqlite stops
at the 64th row - on a stage with a backlog that is the first 64 rows it scans.
An empty stage gives it nothing to stop at, so `id NOT IN (SELECT image_id FROM
emb_image)` materialises 690k ids to return no rows at all. The two zero-cost
zeros in the table are the stages whose predicate is a plain indexed column on
`images`; every 1.1-1.4s is a `NOT IN`/`NOT EXISTS` against a second table.

**No index fixes this, which is why the answer is a memo.** `EXPLAIN QUERY
PLAN` puts the three caption stages and `stats` on `SCAN i` plus a correlated
lookup per row, and the filter they scan on - `clean_path IS NOT NULL` - is
694k of 694k rows, so a partial index on it indexes the whole table and saves
nothing. `embed-image` and `embed-naflex` are the documented `LIST SUBQUERY` +
bloom filter over a vec0 table, which is already the fast form (§ *Things that
look wrong*: 0.57s against 10.0s for the correlated one). The scan is the
cheapest way to ask; asking less often is the saving.

**Fixed by remembering the zero** (`pipeline.EMPTY_TTL`, 60s), the negative
half of the `_has_work` memo that was already there for the positive one.
Measured after: 7.40s on the first sweep, **1.45s on every sweep after it**,
and in the live pipeline even that goes - `align` returns a full chunk, so
`_has_work` answers for it.

Two things the memo has to get right, both of them ways to strand a tail:

* **Only a true zero is remembered.** `step()` probes each stage twice, at
  `min_batch` and then at 1, so a stage holding four rows answers no to the
  first and yes to the second. Memoising the first `no` would mean the last
  rows of every stage never drain, which is the failure this file already has
  a test for (`test_tail_drains_to_idle`).
* **A TTL, not invalidation by dependency.** Exact invalidation needs the
  feeds-what graph, and it is not the stage order: `caption-joycaption` is
  last and writes captions that `embed-text`, `align`, `artist-focus` and
  `attrs` all pend on, so "clear the stages below the one that ran" is wrong
  in the one direction that matters. A minute of staleness cannot starve
  anything - work appears in a stage only when another stage commits a chunk,
  and that stage is doing useful work while the memo ages.

## 10c. § 10b's memo only cached zeros, and a floored stage is not zero (2026-09-05)

§ 10b gave `_at_least` a 60s negative memo and measured the GPU lane's probe
cost from 7.8s a step down to ~1.3s. The memo remembered **only a true zero**,
on the argument that `step()` probes each stage twice - at `MIN_BATCH`, then at
1 - and a stage holding ten rows answers no to the first and yes to the second,
so one remembered "no" would strand the tail.

The argument is right and the fix was half of one. A stage with *some* rows and
fewer than it needs never says zero, so it is re-probed every chunk, forever.
`align` is exactly that stage: `BATCH_FLOOR['align']` is 2048 and it sat at
1,170 pending after the re-embed, four places above `embed-text` in the GPU
lane. Timed against the live store, in the order `step()` walks them:

| stage | want | pending | probe |
|---|---|---|---|
| embed-image | 64 | 0 | 1.223s (memoised) |
| embed-naflex | 64 | 0 | 1.219s (memoised) |
| notpix | 64 | 0 | 0.745s (memoised) |
| caption-florence2 | 64 | 0 | 0.958s (memoised) |
| caption-wd-tagger | 64 | 0 | 0.970s (memoised) |
| **align** | **2048** | **1,170** | **2.748s, every chunk** |
| embed-text | 64 | 845,430 | 0.023s → runs |

So every `embed-text` chunk paid 2.75s to be told the same thing about `align`,
against 1.74s of its own work. The same code standalone, six 256-row chunks in
one process with no scheduler around it, ran at **147 rows/s**; in the pipeline
it ran at **53.8**. That gap is the whole of it - `run_texts` was already
clean: 97% of a standalone pass is inside `texts()`, the pending query is 18ms
(it stops early on an index) and `store` plus its commits are 2%.

**The fix is one character of key.** `_empty` is keyed by `(name, n)` rather
than `name`, and the answer cached when `got < n` rather than `got == 0`. The
two-pass probe is preserved exactly, because the second pass asks with `n=1`
and gets its own entry.

| | before | after |
|---|---|---|
| embed-text | 53.8 rows/s (4.75s per 256) | **87.0 rows/s (2.94s per 256)** |
| GPU duty cycle (`nvidia-smi dmon`, 1s means) | 8 of 25s above 50% sm | 14 of 20s |
| 845,414-row pass | 4.4h | **2.7h** |

1.62x, and it is not specific to `embed-text`: any stage below its floor taxes
every cheaper stage the same way, which is why the number moved on a stage that
has no floor of its own.

**What it costs.** A stage that crosses its threshold is noticed up to
`EMPTY_TTL` late instead of on the next step - the trade § 10b already made for
empty stages, extended to short ones, and safe for the same reason: work
appears in a stage only when another stage commits a chunk, and that stage is
doing useful work while the memo ages. Two tests in
`tests/test_pipeline.py` encoded the old immediacy and now clear the memo
where they meant "and a minute passes"; the one they were written to defend
(`test_tail_drains_to_idle`) passes unchanged in substance.

**Still on the floor: 87 against 147.** The rest is the once-a-minute sweep of
the five memoised probes (~5.1s, visible as an 8s chunk a minute) plus the CPU
lane sharing the process. Not chased - the sweep is what keeps a stage that
gains work from waiting forever, and 60s of staleness for 5.1s a minute is the
same trade again.

## 11. The audit's three leftovers, closed - and one repro that no longer repros (2026-09-03)

§ 10 left four things that were minutes rather than research. All four are
done; two of them produced a number worth keeping.

**The orphan `align` rows are gone.** 22 rows over 7 images pointed at ids that
`retire` had removed before it cleared `align`. Pure derived data, so
`DELETE FROM align WHERE image_id NOT IN (SELECT id FROM images)`. One of the
seven was in `neighbours`' flagged set (pending 9,324 -> 9,323), which is
exactly the row that would have had a caption written against a dead id on the
next pass.

**align's chunk: the pending query is a fixed cost, and the scheduler was
paying it 8x over.** Timed on the live corpus with the lane stopped:

| chunk | pending query | per row |
|---|---|---|
| 256 | 0.38s | 1.47ms |
| 2048 | 0.35s | 0.17ms |

The query does not get cheaper with fewer rows - it is one scan either way - so
the whole of it is amortised over the chunk. Over the 694,682 rows queued for
the current redo that is **15 minutes per corpus pass**, and align runs the
corpus more than once (every tower change forces a `--redo`, and each of
`artist-focus`'s 532k rows puts its image back in the per-source pending set).
`pipeline._align` now passes `limit=n*8, batch=512`, as `_neighbours` already
did. `batch` has to move with `limit`: `align.run`'s 2048 default is the 2.6GiB
activation `cli.add_align` warns about, and `limit=256` was the only reason it
never materialised.

**dhash earns its extra pairs. It was not close.** The question was
whether `dhash`'s candidate set is redundant beside `phash`'s, and it could not
be read off the `dupes` table, because `--apply` retired every survivor above
the veto and `retire` deleted its rows - both methods' `max(cos)` is exactly
0.99, the cut. So both sets were regenerated in memory with the same faiss kNN
`dupes.near` uses (k=32, Hamming <= 8), on today's 694,682 images, and joined
back to the cosines already stored:

| set | pairs | scored | >= 0.95 | >= 0.90 |
|---|---|---|---|---|
| both methods | 1,020,023 | 871,850 | 316,284 | 686,388 |
| dhash only | 8,077,796 | 4,877,908 | 374,391 | 1,586,018 |
| phash only | 6,920,079 | 4,293,943 | 445,921 | 1,726,235 |

The two methods agree on **11% of dhash's pairs and 13% of phash's**, and the
pairs each proposes alone are not junk: dhash-only contributes 374,391 pairs the
embedding scores at 0.95 or better, within 16% of what phash-only contributes.
The decision rule was "if it is near zero, drop the method"; it is
not near zero, so **dhash stays** and the veto keeps its second half.

Two censoring effects, both stated because § 5 exists: the `>= 0.95` counts are
lower bounds over the pairs an *older* `near()` run had already recorded and
scored (56% of today's pairs), and the survivors above 0.99 were retired out of
the table entirely. And the low overlap is partly a k-truncation artifact - on a
corpus this repetitive both neighbour lists saturate at k=32, so they diverge
partly by being truncated, not only by disagreeing. Neither touches the
decision: the operational question is what the extra pass buys, and it buys
374k high-cosine pairs the other method's list did not contain.

**And the § 7 repro does not reproduce.** Entry 9 is an upstream report, so the
first step was to re-take the repro on the same build (`llama-server` 0.1.2-dev
build 1, commit `dc72703`) and the same `qwen-daily` cmd. **65 requests, 0
aborts**, in three arms, every one of them real corpus text rebuilt into the
shape `raw_text` used to build before it de-duplicated:

| arm | prompts | aborts |
|---|---|---|
| a synthetic 66-char line, duplicated | 2 | 0 |
| freepixel/searx rows whose `alt` or `description` repeats the `title` verbatim | 25 | 0 |
| the same over `reddit:*` rows, 46-164 chars | 20 | 0 |
| near-identical pairs differing by one digit (`... 028 v2` / `... 029 v2`) | 20 | 0 |

The first arm is the § 5 mistake again and is only listed because it was run
first; the other 65 are corpus text. So the report cannot be filed as it stands:
a bug report whose repro does not fire is worse than none, and this is now the
second time this crash's conditions have turned out not to be the ones written
down. What changed between 2026-09-02 and today is not known - nothing in the
config or the build moved, and the crashing texts themselves were never
recorded, which is the actual lesson.

**The stderr capture is done, and `logLevel` was not it.** Entry 9 said the
capture was a `logLevel` change in the llama-swap config. It is not: set to
`debug`, restarted, and driven with 65 requests and a model load and unload,
llama-swap (v250, `60226b6`) logged **not one line of the upstream's own
output** - not to the journal, not to its own `/logs`. What `debug` does buy is
the distinction between `process exited cleanly` and a crash, which is worth
keeping.

The capture is a four-line wrapper instead, `scripts/llama-server-logged.sh` in
the locag repo, with the `llama` macro pointing at it rather than at the binary
- `cmd:` is split into argv rather than run through a shell, so the redirect
cannot live in the config. Verified: `logs/llama-server.log` now carries
llama-server's own stderr, timings and all, for all three models. That is entry
9's yardstick met (the next upstream death arrives with an error message);
the report itself waits on a repro that fires.

## 14bu. Entry 41's tall fact table is 20.3M rows, 0.5 GB and one minute of insert (2026-09-09)

The entry proposes `image_facts` for the four shapes "what is true about this
image" lives in, and its scariest input had never been priced: wd-tagger's tags
are a comma list on 1.03M `captions` rows, so "the tag table falls out for free
as `attr='tag'`" is a claim about tens of millions of rows.
`probes/facts_sizing.py` puts 20,000 images through the entry's own DDL in a
scratch file and weighs the result.

| source | rows / 20k images | corpus-wide |
|---|---|---|
| wd-tagger (`attr='tag'`) | 279,606 | 16.5M |
| `stats.dither` / `aa` / `notpix` | 53,839 | 3.1M |
| siglip2 (`image_probes`) | 10,523 | 0.6M |
| `attrs` columns | 600 | 0.04M |
| human (`attributes`) | 55 | 0.003M |

**20.3M rows, 0.5 GB, and the insert alone is one minute** - against a 31 GB
store, so the storage objection to the tall form does not survive being
measured. Every read the new shape has to serve takes an index on
`(attr, value, image_id)` or the primary key, checked with `EXPLAIN QUERY PLAN`
before any DDL runs on the store (§ 13c is what skipping that costs): one
image's facts is a primary-key search, a stage's pending predicate and a single
tag's images are covering-index searches, and the **tag histogram `image_tags`
cannot express at all today is 2 ms over 279,606 tag rows**.

**The sampling constant matters and that is a finding in itself.** Drawn with
`(id * 2654435761) % 1000003` - the permutation `/label`, `/pairs` and `/cuts`
all draw from - a 1.7% sample carried **1,667 of the corpus's 2,564 human
answers**, because the labelled images *are* the small-hash head of that
permutation. Any probe sampling this corpus for something the decks have
touched needs a different constant, or it prices the labelled fraction 40x too
high.

## 14cb. The offline suite grabbed the card again, one line below where that was fixed (2026-09-10)

`test_ingest_and_dupes` died of `CUDA error: out of memory` during the entry 16
work, with the card at 11.6 GB of 12.3 — the same failure `dupes.vectors` and
`chunk_sim` were written for, and the same rule broken: the offline suite must
run while a caption job is up, because that is when the dev loop is needed.

The guard was around the matmul only. Both callers then ran a `topk` over the
3.4GB fp16 result *one line outside the try* - and `outliers.knn_mean` a
`.float()` before it, doubling the matrix - so the allocation that actually
failed was never guarded. `chunk_sim` now takes what to do with the matrix and
runs it inside the retry; both callers pass their post-step. 200 tests pass
with the card at 11.6 GB.

The lesson is the one § 14bd's fix also carries: a guard belongs around the
*peak*, and the peak of a similarity pass is not the matmul that produces the
matrix but the reduction that reads it.
