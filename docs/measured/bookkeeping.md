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

## 14ds. 174 GB of a full disk was rejections' bytes, not their rows (2026-09-16)

The nvme was at **91% (339 GB free of 3.6 TB)** with the four-lane scrape
landing 10k/min, so the question was which of the store's 3.1 TB is held by
something already judged. Measured over 1,465,805 `rejects` rows and
4,669,872 `derived/` files, by `os.path.getsize` per path:

| What | Files | On disk |
|---|---|---|
| deterministic rejections (duplicate 58.9, source 19.9, blank 6.6, unsplit/too small/placeholder/unreadable/npy 0.3) | 722,529 | **85.9 GB** |
| review rejections (medium 39.4, reject_suspect 2.4, manual_review 0.8) | 743,276 | **44.0 GB** |
| `derived/*.png` no live `clean_path` names | 2,435,466 | **42.3 GB** |
| `rejects.meta` json over the deterministic tier | 599,985 rows | 2.0 GB |

Two things are worth reading off that table. **The tiers are inverted from
what they cost.** 527k `reject_suspect` rows are 2.4 GB and 16k `medium:` rows
are 39.4 GB - the classifier's tier is sheet cells at 24x24, and the medium
gate's is 1080p screenshots off r/IndieDev. A row count is not a disk figure.
And **52% of `derived/` was garbage**: `retire` deletes the images row and
`clean.py` names its output by that id, so every retirement since the cleaner
landed leaked a PNG that nothing can ever open again.

**Nothing here is a row.** What makes a rejection reversible is the `rejects`
row - `source`, `sha256`, `meta` - the url inside `meta` (87-100% of rows carry
`meta.url` or `meta.page`), and, for anything retired after § 14co's fix, the
SigLIP2 vector `ingest.retire` copies into `emb_retired` (**753,681 vectors**,
3.4 GB, the reject classifier's whole positive class). The file is the one part
of that which is re-fetchable, so the file is the part `pad purge` unlinks.
`derived/` is not even that - it is one `clean` re-run, ~0.1s.

A purged path also needs no special case in `restore`: `features.extract`
fails on the missing file and `add` writes it straight back to `rejects` as
`unreadable:`, so it never becomes an images row pointing at nothing. The
missing half is re-downloading from `meta.url` first, and it is not written
until someone actually needs to restore one.

`rejects` was **6.9 GB of the 39 GB database** - second only to the two vector
tables (10.7 and 7.3) and larger than `images` (3.5). Most of it is one
opengameart `description`/`tags` blob repeated once per file in the zip;
keeping only what finds the file again (url, page, post_id, title, author, id,
license) is 2.0 GB of json over 599,985 rows, returned by the VACUUM.

Backups moved to the external disk in the same pass: 8 daily snapshots were
**68 GB** beside the file they back up, which is not a backup of the device.
Now every other day, cap 32 GB, 4 snapshots, on `/media/juli/Extern` - with a
mount check, because the failure mode of a missing external is a directory
created on `/` and 7 GB written into it nightly, silently.

The VACUUM that returns the freed pages is **22 minutes** on this file
(38.2 GB -> 32.5 GB) and writes the whole rewrite through the WAL first, so it
wants the database's size again in free space and leaves a 35 GB WAL that only
`wal_checkpoint(TRUNCATE)` gives back - the pipeline has to be stopped for both.

**Result: 339 GB free -> 633 GB.** Repro:

```bash
env -u PYTHONPATH .venv/bin/python -m pad purge --tier deterministic review --derived --meta
```

## 14dt. 71% of `derived/` was a re-encode of a file we already had (2026-09-17)

The store is 1.34 TB and the database is 3% of it: `data/` 880 GB (3.45M
originals), `derived/` 460 GB (3.57M cleaned files), `library.db` 42 GB. So the
question "what does an image cost" is a question about the two file trees, and
§ 14ds had already swept the rejections out of them. What was left was the
*live* corpus, and most of it was spent twice.

**The re-encodes.** `clean` writes `restore()`'s output for every row, and for
most rows `restore()` has nothing to do: the file is lossless, `pixel_scale` is
1, and it is under `features.MAX_PIXELS`, so what comes back out is what went
in. Measured on 400 random rows of that class, the derived PNG was **1.01x the
original it was copied from** - 52.8 MB against 52.4. Exactly, over the whole
store: **2,661,329 files, 326.5 GB**, 71% of `derived/` and 24% of everything.

`clean_path = path` is the fix and it is not a new state - `clean.run`'s error
path has always landed there, and `browse_dash` counts `clean_path <> path` as
"repaired" rather than counting cleaned rows. Checked before applying it: on 60
random already-cleaned rows, `Image.open(original).convert("RGBA")` was
pixel-identical to the stored derived PNG for every row the test called a
no-op, and `restore()` still reproduced all 60 exactly.

**One thing the row cannot answer.** `images.width` is already post-`fit`, so a
row whose original was *capped* looks equal to its own derived file - and
`variants.signature` and `groups.cells` open `clean_path` **without** going
through `fit`, so pointing those at a 40 Mpx original is the memory failure
`caption.py` documents. `Image.open(path).size` settles it in a header read, no
decode, and it is in `purge.copies` for that reason and no other.

**The other half: PNG was the wrong container.** The 907,452 derived files that
*are* a real repair keep their pixels somewhere, so they were re-encoded rather
than dropped. Lossless WebP against the PNG it replaces, 300 random derived
files:

| | bytes | decode | encode |
|---|---|---|---|
| PNG (Pillow default) | 40.1 MB | 4.3 ms | 28 ms |
| WebP lossless `method=2` | **13.7 MB** (0.34x) | **3.8 ms** | 63 ms |
| WebP lossless `method=6` | 12.6 MB | — | 1377 ms |

It is smaller *and* faster to read, because every stage below decodes a third
of the file; the 35 ms of extra encode is paid only by the 25% of images
`clean` rewrites, against `restore()`'s own 72.9 ms (§ 14dr). This retires
entry 64, which was asking whether to trade 29% of the derived tree for 5.5 ms
of `compress_level`: the container was worth more than the level.

**`exact=True` is not optional, and nothing would have failed without it.**
libwebp's lossless mode zeroes the RGB under fully transparent pixels - the
image looks identical and every alpha is preserved, but the RGBA array is not
the one that went in. **8 of 200** sampled derived files changed that way, and
each of those is a `variants.signature` hash (`pix_sha`, `shape_sha`) that
would have silently moved, i.e. a copy family that quietly stops being one.
With `exact=True` it is 0 of 200, at **no cost in bytes or time** (13.7 MB
either way, 68.1 ms against 68.3). libwebp's own ceiling is 16383 px a side;
639 derived images are over it and stay PNG.

**And 105,495 originals were the same bytes twice.** 143,871 `sha256` groups
have more than one live row, and every group was on its own inode (200/200
sampled). That is not `pad dupes --apply`'s question: no row moves and no
judgement is made, the paths simply share an inode, which is what they already
were. **107.9 GB.** The row count is a third of the 301,755 surplus rows the
query predicted and the byte total is within 5% of it, which is the same fact
twice: two thirds of the duplicated *rows* live inside a zip
(`...zip!member.png`), where there is no file to link and the members are small
- the bytes were always in the 105k standalone files. It is safe because nothing here writes an original in place, and it makes
`purge.files` more correct rather than less - a rejected path's bytes go when
the last live row lets go of them. `purge.links` compares the **files**, not
the stored `sha256`: a wrong hash would overwrite one image with another, and
that is the one operation in this store with no way back. Backups need
`rsync -H`.

**Result: `derived/` 460 GB -> 52 GB, `data/` 880 GB -> 780 GB, the disk
2.3 TB used -> 1.8 TB.** 518 GB, and not one of them was a judgement about an
image: 326.5 GB of files that were copies of files we had, 83.7 GB of the wrong
container, 107.9 GB of the same inode written twice. The per-image cost of the
corpus fell from ~370 KB to ~225 KB, which is what decides how many more of
them fit.

| pass | files | freed |
|---|---|---|
| `--copies` | 2,661,329 | **326.5 GB** |
| `--recompress` | 881,452 | **83.7 GB** |
| `--link` | 105,495 | **107.9 GB** |

Repro:

```bash
env -u PYTHONPATH .venv/bin/python -m pad purge --copies --recompress --link --apply
```


## 14du. The pipeline's five-minute OOM loop was one matrix read three times (2026-09-17)

`pad-pipeline` had been killed at `MemoryMax=64G` twenty-one times in twenty-four
hours, every one of them inside `suspects._iso`. The `ponytail:` comment on that
function quoted its own ceiling — "the corpus matrix is read once per process
(~104s, 3.2 GB)" — and the corpus had passed it: **3,150,189 vectors x 1152
float32 is 13.8 GB**, and nothing in the function was sized for that.

It was three separate copies of one matrix, and the fix was to stop having a
second implementation at all. `outliers.isolation` computes the same axis over
the same table, through `dupes.vectors` and `dupes.chunk_sim`, which carry every
guard `_iso` was missing: fp16, a card that falls back to the CPU, and `then=`
so the `topk` runs inside the guard rather than one line outside it. `_iso` had
its own numpy loader and its own `@ cv.T`. `pend` already requires an
`emb_image` row, so those ids *are* rows of that matrix and `chunk_sim` can take
them by index — one `hasattr(i, "__len__")` in the slice it was already doing.

Three things were wrong and only the first was the one being looked for:

* **`np.stack` over a list of 3.15M `frombuffer` views** held the views and the
  stacked copy at once: 27.6 GB before anything was computed.
* **`dupes.vectors` was worse, and it is the shared loader.** `fetchall()` held
  the blobs (14.5 GB), `b"".join` their concatenation (another 14.5), and
  `.copy()` a float32 matrix (13.8) — **41 GB for a return value that was always
  fp16.** Filling one preallocated fp16 array from the cursor is 7.3 GB.
* **`ORDER BY image_id` on the embedding column made SQLite materialise every
  blob in its sorter**, and `temp_store=MEMORY` (db.py) means in ours. That was
  14.5 GB that no profile of the Python side would ever show: measured, the
  rewritten loader still peaked at **21.1 GB** for a 7.3 GB array. Ordering the
  *ids* costs nothing, and the second scan then knows each row's slot before it
  reads it. A row retired between the two scans leaves its slot as zeros, which
  is cosine 0 to everything — a non-neighbour — where `np.empty` would have been
  a wrong `emb_iso` for whoever it landed beside.

The fourth was a constant. `chunk=1024` was written against 690k rows, where a
chunk x N fp16 matrix is 1.4 GB; at 3.15M it is 6.1 GB, and `chunk_sim`'s
fallback buys nothing because the CPU has no more room for it than the card.
`dupes.sim_rows(n)` sizes it from a byte budget instead — 359 rows at today's
corpus — and both callers use it. `sim.float()` before the `topk` went with it:
the matmul already ran in fp16, so up-casting the whole chunk bought no
precision and doubled it. `.values.float()` after is the same number.

Measured on the live store, `PAD_DEVICE=cpu`, peak RSS:

| | corpus load | one chunk | topk |
|---|---|---|---|
| before | 21.1 GB | 21.1 | 21.1 |
| after | **7.9 GB** | 9.5 | **10.5** |

...against ~40 GB on top of torch for the original, which is the number that met
the 64 GB cap. Only the 7.9 GB still scales with the corpus, and it is the matrix
itself; everything above it is now a budget.

`emb_iso` recomputed on 400 rows that already had one differs by a mean of
**-0.0008** and at most 0.026, which is drift and not arithmetic: those values
were written by the corpus-wide pass at a smaller corpus, and more neighbours is
exactly a slightly *less* isolated image. `_iso` now agrees with
`outliers.isolation` where it used to disagree with it — both are fp16 through
the same loader.

**Result: 279/279 tests pass, the pipeline has been up through two 16,384-row
`suspects` chunks with a 3,156,497-vector load in each, peak RSS 19.4 GB of
64 GB, no kill.** The lesson is the one the entry's own stale comment already
told: a `ponytail:` ceiling quoted in a comment is a claim with a date on it, and
this one had been false for a million images.


## 14dv. No single frame represents an animation, and GIF is 48% of our bytes (2026-09-17)

`GIF` is **211,643 live images and 478.8 GB** — 5.6% of the corpus by row and
**48% of it by byte**, at 2.26 MB per file against 0.12 MB for a PNG. Every
stage in this repo opens a path with `Image.open` and never seeks, so all of it
— `features.extract`, `clean.restore`, `variants.signature`, `groups.cells`,
`embed._open`, `caption.prepare` — reads **frame 0 and nothing else**.

Sampled 600 GIFs (`probes/gif_frames.py`): **97.5% are animated**, median 14
frames, mean 54.4, p90 137, max 1478. That is roughly **11.2M frames** the
corpus has paid for on disk and never looked at. Frame 0 is at least a whole
picture — Pillow composites onto the canvas, so 0.0% are empty and 0.2%
half-drawn; the blank-intro pathology does not exist here.

It is not a *representative* picture, which is the question that matters.
SigLIP2 cosine from frame 0 to five other frames, evenly spaced, 200 animated
GIFs (`probes/gif_frame0.py`), against the scale this repo already calibrated —
`dupes.VETO` 0.99 is where a pair is a recolour of one drawing, and two images
drawn at random from this corpus sit at p50 **0.6208**, p90 0.7438, p99 0.8473:

| | p10 | p50 | p90 |
|---|---|---|---|
| mean cos to frame 0 | 0.8053 | 0.9690 | 0.9974 |
| **worst frame** | **0.7123** | 0.9457 | 0.9952 |

**53% of animated GIFs have a frame below 0.95 from frame 0, 34.5% below 0.90,
and 21% below 0.80** — below the 95th percentile of two *unrelated* corpus
images. For a fifth of them, at least one frame is about as unlike what we
indexed as a randomly chosen other drawing.

**The kill-gate says a better single frame is not the fix.** Re-picking each
GIF's representative as the medoid frame — the one closest to all the others —
is worth **+0.0172** mean cosine (0.9317 -> 0.9488), and frame 0 is already the
medoid 20.5% of the time. That is 5.5% of the 0.31 gap between frame 0 and a
random image, against the ±0.005 band the llama.cpp swap was cleared in
(throughput.md § 14s): real, and not what a 1.7M-image pass (k=6 over every
GIF, 7.6 h of card at 61.5 img/s) is for. Even the medoid sits at 0.9488, so it
misses the 0.71 frames exactly as frame 0 does. **The spread is the finding, not
the offset.** An animation is several pictures and no one of them is it.

Nothing in the store knows which images these are. `groups.frames()` counts
frames from the container header and `cmd_group` would write an `animation`
group row, but **it has never been run: 0 animation rows** against 137,298
`copy`, 192,190 `sheet` and 58,555 `variant`. As written it cannot be: it
filters `group_id IS NULL`, and `group_id` is one slot already spent on the
copy/variant grouping for most of the corpus. There is no frame-count column.

Nothing was changed here. The measurement is the deliverable, and it reframes
the storage question § 14dt left open — those 478.8 GB do not re-encode smaller
(Pillow's lossless animated WebP was 0.999x on a 144 MB sample, and `gif2webp`
is not installed), but they are not dead weight either: they are 11.2M frames
already bought and not yet indexed.

## 14dw. Every pending set that is an anti-join scans the corpus, and the corpus is now 6.60M (2026-09-18)

The scrapers' 10k/min pass took `images` from 689,529 live rows to **6,595,032**
rows, and the scheduler's probes moved with it. `_at_least` asks each stage
whether it has work; for a stage whose pending set is an anti-join against a
side table there is no index that can answer it, so sqlite scans `images` from
id 1 through every row that is already done. That prefix is the corpus:
`min(id)` of the `stats` pending set is **5,673,349** of 9,270,301, so 5.67M
rows of `SCAN i` + a primary-key probe into `stats` are walked before the first
pending row is reached.

Measured with the pipeline stopped (`probes/pending_plans.py`, `EXPLAIN QUERY PLAN`
plus the probe at LIMIT 64):

| stage | plan | probe |
|---|---|---|
| clean | `SCAN images USING INDEX idx_unclean` | **0.00s** |
| sign | `SEARCH images USING INDEX idx_shape_sha` | 0.01s |
| frames | `SCAN i USING INDEX idx_uncounted` | 0.00s |
| artist-focus | `SCAN i USING INDEX idx_unfocused` | 0.06s |
| medium | vec0 scan + list subquery | 3.20s |
| pixels | `SCAN i` + correlated `stats` | 3.49s |
| stats | `SCAN i` + correlated `stats` | 3.80s |
| split | `SEARCH images` + `SCAN emb_image` | 4.15s |
| align | `SCAN emb_image` + correlated | 5.10s |
| arrival | `SCAN emb_image` + correlated | 5.75s |
| suspects | `SCAN emb_image` + correlated | 7.91s |
| embed-image | `SCAN images` + `SCAN emb_image` | **8.33s** |

The four stages with a **partial index on a NULL marker** cost nothing at the
same corpus size; every stage without one costs seconds and will cost more
tomorrow. This is the same lesson as § 13c (`pad variants` spent 4h47m on a
694k-row scan apiece) at ten times the scale.

Two rewrites were tried and are ruled out. `EXCEPT` in place of the correlated
`NOT EXISTS` is **worse** - 8.75s against 5.42s for `stats`, 10.44s against
9.78s for `embed-image` - because it materialises the whole right side before
answering. `ORDER BY id DESC` is 0.41s against 3.57s, since the pending rows are
the newest ids, but it inverts `dupes.last` and would starve every re-pended
old row, which is the starvation rule.

**What was changed: the chunk multipliers, because the select is flat in LIMIT**
(`stats` 4.92s at 2048 rows against 5.42s at 64 - it is the prefix walk, not the
rows). Standalone stage rates with the pipeline stopped and 14 pool workers
(`probes/lane_rates.py`, 90s a stage):

| stage | rows/s | chunk was | select share | chunk now |
|---|---|---|---|---|
| clean | 41.9 (107 on a second run) | 8 x 256 | 1.2s of `dupes.last` ordering | 8 (unchanged) |
| stats | 64.8 | 8 x 256 | 13% | **32** |
| sign | 157.0 | 8 x 256 | indexed | 8 (unchanged) |
| pixels | 185.7 | 8 x 256 | **24%** | **32** |
| split | 23.2 | 256 | **27%** | **8** |
| arrival | 42.6 | 8 x 256 | 11% | **16** |
| embed-image | 61.5 (§ 14v) | 8 x 256 | **20%** | **32** |

That buys back 10-25% of five stages for one line apiece and buys nothing
permanent: the select grows with the corpus and the multiplier does not. The
fix with a bound is a marker column per stage with the partial index `clean`
already has - TODO entry 70.

**And the pool is not the problem.** `clean` is the binding CPU stage at
~37-44ms of single-core work an image (`probes/clean_cost.py`: 200 rows in
runner order, 1,085 KiB mean file, 54% noop; `pixel_scale` 20%, the block median
16%, `_unique_hash` 15%, WebP encode 11%, decode 8%). The pool's curve over the
same 400 rows (`probes/clean_scaling.py`) is 22.5 rows/s at 1 worker, 76.6 at 4,
107.7 at 8, **120.7 at 14 and 120.4 at 20** - it saturates at about 8, on memory
bandwidth rather than cores, so the 14 in `run-all.sh` is right and 20 would buy
nothing. Per-row `UPDATE` + `commit` in the parent is 0.01ms and is not worth
batching.

## 14dx. The web viewer's cost is `images` being 5.5 GB wide, and every filter it offers is a full scan of it (2026-09-18)

`images` is 42 columns and **828 bytes a row** on the last 20,000 rows (`meta`
328, `palette` 176, `path` 127, `sha256` 64), so at 6,656,273 rows the table is
**5.5 GB** against a 128 MB page cache. That one number explains every figure
below: SQLite either walks an index of a few hundred MB or it reads 5.5 GB off
an nvme that is 79% full and shared with the pipeline. `SELECT count(*) FROM
images` is 0.05s because it goes through an index; every question the filter
bar asks does not.

Measured with `probes/browse_cost.py` against the live store with the pipeline
running, which is the condition the viewer is used in:

| call | cost | why |
|---|---|---|
| grid page 0, no filter | 0.16s | `ORDER BY id DESC LIMIT 60` on the pk |
| grid page 100 | 0.16s | OFFSET is not the problem it looks like |
| `srcs_list()` — **on every grid render** | **22.4s** | `GROUP BY source`, no index on `source` |
| grid `?src=` | 3.8s | same missing index |
| grid `?sort=big` | 4.5s | `ORDER BY width*height` is an expression; `idx_dims` can only cover it when nothing else is selected (0.55s for `id` alone) |
| grid `?sort=colours` | 4.5s | no index on `n_colors` |
| grid `?q=knight` | 8.4-11.6s | the documented LIKE scan, now over 8x the corpus it was written for |
| `/rejects` page 1 | 45.2s | `SELECT * FROM rejects ORDER BY at DESC`, no index on `at`, and `SELECT *` so no index could cover it |
| `reject_kinds()` | 5.2s | `GROUP BY` an expression over 1.5M rejects |
| `scoring()` | 43.0s | `outliers.scores()` over every `stats` row — the docstring still says "393k rows x 20 axes ... about a second of numpy" |
| `dash_rows()` | 43.5s | six corpus-wide `GROUP BY`s |
| `label_rows()` | 32.9s | |
| `palette_top()` | 23.3s | `json_each` over 6.66M rows |
| `timeline()` | 16.4s | |
| `totals()` | 11.8s | |
| `pending_counts()` | **169.5s** | `pipeline.pending()`, i.e. § 14dw's anti-joins, once each |
| `/i/<id>` detail | 0.00s | |
| `/dupes`, `/groups` | 0.48s, 0.26s | indexed, and the shape everything else should have |

Two of these were uncached and rendered per request, which is why the gallery
got slower than the dashboards it feeds: **`srcs_list()` and the rejects
dropdown are now `lru_cache(maxsize=1)`** and join `clear_caches()`, so
`?refresh=1` still picks up a new source. That is 22.4s off every grid page and
5.2s off every rejects page for two decorators, and it is the whole of what
could be fixed without DDL — everything left in the table is a missing index
(entry 71) or a corpus-wide aggregate that no longer fits the shape it was
written in (entry 72).

`pending_counts()` is the same defect as § 14dw seen from the other end: the
dashboard's single largest cost is the pipeline's, and entry 70 retires both.

## 14dy. PCA to 256 dims is not a neighbour set: recall@16 0.734 against a 0.98 gate (2026-09-18)

`docs/redesign.md` § 6 offered pgvector two shapes: `halfvec(1152)` indexed
directly, or a 256-dim projection indexed instead, with the full vectors kept
as a column for re-ranking. The second halves the HNSW build and quarters the
index, so it was worth asking - but only ahead of the build, which is the
kill-gate rule, so the yardstick was written into `probes/pca_gate.py` before
the run: **recall@16 >= 0.98** against the exact fp32 neighbours over 500
queries, and **|cos_pca - cos_full| <= 0.01** on each query's nearest pair,
the number `dupes` and `variants` actually cut on.

On 200,000 vectors sampled across the whole insertion history:

| | measured | gate |
|---|---|---|
| explained variance (256 of 1152) | 0.8805 | — |
| recall@16 | **0.7339** | >= 0.98 |
| \|dcos\|, nearest pair, p50 / p99 / max | **0.0942** / 0.3046 / 0.3715 | <= 0.01 |

Not close on either, and the second is the one that decides it: a p50 error of
0.0942 is nine times the tolerance, on a threshold (`dupes.VETO = 0.99`) whose
entire working range is 0.001 either side of 0.99. A projection that moves the
median pair by 0.09 has no cut left to make.

So `halfvec(1152)` alone, which is what `pad/pg.py` already builds, and § 6's
alternative is closed rather than pending. The cost of being wrong here was an
HNSW build over 5.6M vectors and a re-index afterwards; the cost of asking was
three minutes on a sample.

**What this does not show.** PCA centres before it projects, and cosine is not
invariant under a translation of the origin - so some of that 0.0942 is the
mean subtraction rather than the 896 discarded dimensions. An uncentred
projection (a truncated SVD of the raw matrix) is the honest retry and was not
run: it gates nothing right now, because 1152-dim `halfvec` is the design
either way. It becomes worth an hour only if the HNSW index turns out to be
the thing that does not fit.

**And the probe's first run was 40 minutes of the wrong work.** It called
`dupes.vectors(d)`, which loads the corpus - 5,625,803 blobs, 26 GB of fp32 -
and then sampled 200,000 of them in memory. `dupes.vectors` now takes a
`where=` predicate over `image_id` and the probe passes a stride, so the sample
is drawn in SQL. Same rule as § 14dw, one level down: the corpus is a budget
now, and a probe that reads all of it to use 3.6% of it is a probe nobody will
run twice.

## 14dz. The Postgres redesign against its own yardsticks: two of five pass, and the re-measure found five broken views and two dead sequences (2026-09-19)

`docs/redesign.md` closed its window without re-reading the numbers the window
was spent on. This is that read, with the pipeline stopped, on a corpus of
**8,679,885** rows.

**The pending probes (§ 14dw's yardstick: under 0.1s, no `Seq Scan on
images`).** `probes/pending_plans_pg.py`, LIMIT 64 with `EXPLAIN (ANALYZE,
BUFFERS)`. Against SQLite's 3.2-8.3s a probe:

| stage | probe | | stage | probe |
|---|---|---|---|---|
| clean | 0.4ms | | caption-florence2 | **39.1ms, Seq Scan** |
| measure | 0.3ms | | caption-wd-tagger | **35.5ms, Seq Scan** |
| sign | 0.1ms | | align | 0.2ms |
| embed-image | 0.1ms | | embed-text | 0.2ms |
| split | 0.2ms | | artist-focus | 4.5ms |
| arrival | 0.1ms | | neighbours | 0.4ms |
| suspects | 0.1ms | | attrs | 29.9ms |
| medium | 0.1ms | | | |

**The clock passes everywhere - 39ms against a 100ms gate - and the plan does
not, on the three gated stages.** `idx_pend_caption_*` covers the stage's own
predicate and nothing in `pg.GATE`, so the planner takes four parallel workers
over `images` instead: 25,895 buffers for 64 rows. It is 39ms today because
the gate admits a large share of the corpus; it is the § 14dw shape again the
moment it does not, and § 14dw is what says a scan is a plan to fix while it is
still cheap. The fix is one partial index per gated stage over
`(pending predicate AND gate)`, which is DDL and an Alembic revision.

**And the probe measured the wrong predicate until this pass.** It carried
`GATE, PASS = 0.5, ["train"]` as a literal copy of `medium.GATE` and
`suspects.PASS`; `medium.GATE` is **0.05**, and `pending()`'s signature had
since become one `gate=(conf, tiers)` pair, so the probe raised rather than
answering. It imports both constants now.

**The viewer (§ 14dx's yardstick: under 0.5s).** `probes/browse_cost.py`
needed no porting; the views under it did, and running it is what found that.
Five view functions raised rather than rendering:

| view | what it was still saying | |
|---|---|---|
| `scoring()`, and `/i/<id>` through it | `1.0 * i.width / i.height` | Postgres raises on /0 where sqlite returned NULL, and **1,767,851 rows have a 0 dimension**. `NULLIF` on both divisor axes |
| `similar()` | `WHERE embedding MATCH ... AND k = ?` | sqlite-vec syntax; now `ORDER BY v <=> ?` on the HNSW index, `state = 'live'` in place of `emb_retired` |
| `dupes_view()` | `FROM dupes`, `pair_verdicts` joined by path | the table merged into `dupe_edges` (`origin`, `a_id`/`b_id`) in § 1 |
| `groups_view()` | `WHERE 1`, `groups.size`, `images.group_id` | `TRUE`; the size is `membership`'s own count, which cannot go stale |
| `dupe_calibration()` | `count(*) FROM dupes` | same table |

Nothing had been rendered since the cutover, so the whole review half of the
viewer - `/dupes`, `/groups`, `/outliers`, every detail page - was a 500. The
port's test suite is offline by construction and these five are the views that
need the store, which is exactly the gap `probes/browse_cost.py` closes.

With those fixed, against the 0.5s gate:

| call | now | was (sqlite, § 14dx) |
|---|---|---|
| grid page 0 / page 100 | 0.26s / 0.19s | 0.16s |
| `srcs_list()` | 0.01s | 22.4s |
| grid `?src=` | 0.50s | 3.8s |
| grid `?sort=big` / `?sort=colours` | 0.81s / 0.81s | 4.5s |
| grid `?q=knight` | **12.05s** | 8.4-11.6s |
| `/rejects` page 1 | 0.17s | 45.2s |
| `/i/<id>` detail | 0.29s | 0.00s |
| `/similar` | **0.03s** | 14s idle, 280s loaded |
| `/dupes` / `/groups` | 0.23s / 0.13s | 0.48s / 0.26s |
| `scoring()`, once per process | **66.2s** | 43.0s |
| `dash_rows()` | 2.78s | 43.5s |
| `pending_counts()` | 2.79s | 169.5s |
| `label_rows()` / `totals()` / `palette_top()` / `timeline()` | 1.08s / 0.84s / 0.05s / 0.01s | 32.9s / 11.8s / 23.3s / 16.4s |

Three misses, and they are three different questions. `?q=knight` is the
documented LIKE scan over `captions`, `image_facts` and `meta->>` - the one
thing here that wants a GIN trigram index rather than a b-tree, and it is DDL.
`scoring()` is not a page cost (one `lru_cache(maxsize=1)` per process) but it
is **4,969,547 rows x 20 axes** of numpy now, against the 393k its docstring
still describes, and it is the first hit on `/outliers` *and* on any detail
page. `dash_rows()` and `pending_counts()` are the dashboard's own floor and
are TODO entry 73's open item, not this one.

**The lanes (yardstick: `probes/lane_rates.py` unchanged or better on every
stage).** 60s a stage, pipeline stopped, `pipeline.CHUNK` and the current
multipliers - the same probe § 14dw ran at 90s a stage on SQLite:

| stage | now | § 14dw (SQLite) | |
|---|---|---|---|
| clean | 6.4 / 11.8 / 21.2 / 15.5 over four 256-row chunks | 41.9 (107 on a second run) | **confounded, see below** |
| sign | 131.6 | 157.0 | -16% |
| `measure` | 50.8 | `stats` 64.8 + `pixels` 185.7 | see the merge verdict |
| split | 43.4 | 23.2 | **+87%** |
| arrival | 47.4 | 42.6 | +11% |
| medium | 1335.1 | no baseline | 81,920 rows in 61.4s |
| suspects | 13.4 | no baseline | one 16,384-row chunk, **on the CPU fallback** |

**`clean`'s row is not a comparison and should not be read as one.** § 14dw's
41.9/107 was measured on a 694k corpus; this one is 8.68M rows, and the corpus
composition moved with it - `clean` is 37-44ms of single-core work *per image*
(§ 14dw) and its rate is set by the file mix it happens to draw, which is why
four consecutive chunks span 6.4 to 21.2 here and why § 14dw's own two runs
spanned 41.9 to 107. Separating the store change from the corpus change needs
the same file set through both, which is not something this pass can do. The
other four stages are per-row constant work and do compare.

**`medium` and `suspects` have no § 14dw row**, so neither can miss this
yardstick; they are recorded for the next comparison. `suspects` is the one
worth naming: 16,384 rows took **1223.5s in a single chunk**, because
`suspects.tiers` builds `outliers.robust`'s corpus reference first and
`dupes.vectors` found the card full - llama-swap still had it - and fell back
to the CPU, as § 14du's loader is built to. 13.4 rows/s is therefore a floor on
a contended box, not the stage's rate, and re-reading it wants the card free.

**The merged `measure` stage (yardstick: at or above 1.08x the pair it
replaces).** § 8 merged `stats` and `pixels` on the argument that they decode
the same file twice. Serially the pair costs 1/64.8 + 1/185.7 = **20.8ms a
row**, or 48.0 rows/s; `measure` is 50.8 rows/s, **19.7ms a row - 1.06x**. The
gate is 1.08x and this is a **miss by 2%**, on a number whose two halves were
measured on a different store and a corpus twelve times smaller. The merge is
not *wrong* - one decode is one decode - but the speedup it was booked for is
inside the noise of the comparison available, and the honest reading is that
the yardstick cannot be settled without re-running `stats` and `pixels`
separately on Postgres, which the merge deleted the code to do.
