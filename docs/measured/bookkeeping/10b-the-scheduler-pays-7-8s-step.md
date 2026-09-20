# § 10b. The scheduler pays 7.8s a step to be told nothing changed (2026-09-03)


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
