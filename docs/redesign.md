# The Postgres redesign

Status: **the window is closed. 2026-09-19.** The store is PostgreSQL 17 +
pgvector on `/dev/nvme0n1p1`, every module reads it, and § 8's stage changes
landed in the same pass. It supersedes TODO entries 70, 71, 72 and 41, which
are the four symptoms it was the treatment for.

**One design section is one file under [redesign/](redesign/).** The numbers are cited from the code and from
`docs/measured/`, so they are permanent.

The SQLite file is untouched at `<store>/library.db` and is the rollback until
it is deleted deliberately. Nothing writes it. `backup-db.sh` dumps Postgres
now (`pg_dump -Fc -Z3`) and the nightly timer runs it unchanged.

The offline suite is **254 passed** (2026-09-19), against 158 when the port
started. Twelve of those failures were defects rather than stale tests, and
they are the reason the suite was ported rather than retired: `dupes.last()`
matched `b_id` and so worked every *original* last (entry 16 exactly
backwards); `artist-focus` pended rows its runner would not take; a deck draw
overwrote the snapshot an answer was given against; `ingest.restore` lost a
recolour's arm and brought back one row of three; `medium` used `pg` without
importing it; and seven were columns the type system caught - `ok` is BOOLEAN
and four `at` columns are timestamptz, where sqlite took 0/1 and an epoch
float.

What was done, in order: `setup-postgres.sh` (root, once); `pad/pg.py` (the
schema and every pending predicate over it); `pad/etl.py` + `pad etl` (the
one-shot load, resumable and verified; deleted 2026-09-28 once the load was
settled - `git show daefd0c:pad/etl.py`); `alembic/` (baseline `0001`, plus
`0002` for a defect the day-3 pass found); `probes/pca_gate.py` (the gate that
failed, § 6), `probes/retired_ids.py` (the id recovery below) and
`probes/hnsw_recall.py` (what `ef_search` has to be, § 6).

## Why

Measured on the live store, 2026-09-18 (`probes/browse_cost.py`,
`probes/pending_plans.py`, `dbstat`):

| | size | |
|---|---|---|
| `emb_image` chunks | 31.0 GB | 6.6M x 1152 fp32, no ANN index |
| `images` | 9.5 GB | 42 columns, 828 B a row |
| `emb_text` chunks | 7.8 GB | |
| `rejects` | 5.0 GB | 1.5M rows, no index on `at` |
| `emb_retired` | 4.6 GB | a table that exists only because retire destroys ids |
| everything else | 2.4 GB | |
| **total** | **60.3 GB** | |

Three defects, one cause each:

1. **Every filter the viewer offers is a full scan of a 9.5 GB table.** The
   source dropdown was 22.4s *on every grid render*; `/rejects` page 1 is
   45.2s; a cold dashboard is ~340s (§ 14dx). Cause: no index for anything the
   filter bar can produce, and a row too wide for any cache to hold.
2. **Every anti-join pending set scans `images` from id 1.** 3.2-8.3s a call
   and rising with every ingest (§ 14dw). Cause: a pending set stated as
   `NOT IN (SELECT ...)` over a side table has no index that can answer it.
3. **72% of the store is vectors with no index over them.** `/similar` is a
   brute-force scan, 14s idle and 280s with both lanes up; `dupes.vectors`
   pulls 7.3 GB into RAM to matmul.

Underneath all three: one writer, one thread, one file. Indexing fixes 1 and
2 and cannot fix the ceiling. That is what this redesign buys.

## Decisions

Taken by the owner, 2026-09-18. Recorded so a later reader does not re-argue
them.

| | choice |
|---|---|
| Engine | PostgreSQL + pgvector, native apt package |
| Data directory | the freed 1.8 TB Samsung 980 PRO, a *second* NVMe |
| Access layer | SQLAlchemy Core + Alembic |
| Identity | one `images` table, `state` column; ids are immutable and forever |
| Facts | narrow core + typed side tables |
| Pending sets | partial indexes on the state predicate |
| Vectors | `halfvec` (fp16); HNSW on image vectors only |
| PCA | a gate, and it **failed** (§ 6, 2026-09-18): `halfvec(1152)` indexed directly |
| Similarity | approximate is fine (owner, revised) |
| Dashboards | approximate, up to an hour stale |
| Cutover | one-shot ETL, verified, then swap. SQLite kept as the rollback |
| Downtime budget | 3 days |
| Stages | `frames` into ingest, `stats`+`pixels` merged, `attrs` facet half deleted; `arrival`+`suspects` left apart |
| Scope | + viewer on materialized views, + `seen`, + backups to the HDD, + consolidation including merging or dropping stages |

## The design

* [1. Identity: one row, one id, forever](redesign/1-identity-row-id-forever.md)
* [2. Shape: a narrow core](redesign/2-shape-narrow-core.md)
* [3. Facts: typed side tables, not EAV](redesign/3-facts-typed-side-tables-eav.md)
* [4. Relations: two shapes, not six](redesign/4-relations-two-shapes-six.md)
* [5. Pending sets: partial indexes](redesign/5-pending-sets-partial-indexes.md)
* [6. Vectors](redesign/6-vectors.md)
* [7. The viewer](redesign/7-viewer.md)
* [8. Stages merged or dropped](redesign/8-stages-merged-or-dropped.md)
* [9. Operations](redesign/9-operations.md)

## The window

Three days, pipeline and scrapers stopped. Resumable at every step; the
SQLite file is never written and is the rollback at all times.

1. **Before the window, no downtime:** install and tune Postgres on the new
   disk; write the SQLAlchemy schema and Alembic baseline; run the **PCA
   gate**; write the ETL and rehearse it on a `VACUUM INTO` copy so the real
   run has no surprises. Port `probes/pending_plans.py` and
   `probes/browse_cost.py` so the yardsticks are measurable on day one.
   `browse_cost` is the one that cannot be ported ahead of the window: it calls
   the view functions, and those are day 3.

   **The ids a `rejects` row never had.** The ETL mints one per rejected path,
   and the vector in `emb_retired` is filed under the id the row had *before*
   retirement - a number `rejects` does not store. `ingest.retire` writes both
   rows inside one call, so a monotone merge on `at` recovers the pairing:
   **979,479 of 984,922 vectors (99.4%), gap p50 0.3ms / p99 87ms, every id
   distinct, and zero collisions with a live `images.id`**
   (`probes/retired_ids.py`, 2026-09-18). Zero collisions over a million
   matches is what makes this a measurement rather than a plausible story - an
   alignment off by one row would collide constantly. The 0.6% unmatched
   predate `emb_retired` and take a minted id, losing nothing that is not
   already lost. A first attempt refused any match with another retirement
   within tolerance and recovered 494 vectors (0.1%): retires happen in bulk
   passes milliseconds apart, so the ambiguity that guard feared is exactly
   what the ordering resolves.
2. **Day 1:** stop everything, `./backup-db.sh`, bulk `COPY` the core,
   captions, facts, stats and relations. Verify: row counts per table, and
   sampled-value equality on 10,000 random ids for every migrated column.
3. **Day 2:** vectors — 6.6M halfvec rows and the HNSW build, the longest
   single step and the reason the window is three days and not one. Verify
   recall against the SQLite brute-force answers on the same 500 queries the
   gate used.
4. **Day 3:** switch the code over and land § 8's stage changes in the same
   pass — `n_frames` into `features.extract`, `stats`+`pixels` merged behind
   one predicate, the `attrs` facet half deleted. Run the suite, run one lane
   of the pipeline on a bounded chunk, re-measure both probes against the
   yardsticks below, then start everything.

**Yardsticks the window is judged on:**

* every row of § 14dx's table under **0.5s**, `/dupes`' 0.48s being the
  standard — and no sequential scan of `images` in any `EXPLAIN` of them
* every pending probe in § 14dw's table under **0.1s**
* `probes/lane_rates.py` unchanged or better on every stage, and the merged
  `measure` stage at or above the **1.08x** `probes/stats_pixels_decode.py`
  predicts for the pair it replaces
* `frames` gone from `STAGES`, with `n_frames` NOT NULL on every new row
* `/similar` under **100ms**, recall@16 >= 0.98 against exact
* a cold dashboard under **1s** (it is now a view read, not a computation)
* row counts identical per table; 10,000 sampled ids identical per column
* the full suite passing, with `-m 'not store'` still offline

## What this does not do

* It does not make the corpus smaller or the models better. Every number above
  is about getting out of the pipeline's way.
* It does not remove the need for entry 16's judgement about duplicates, or
  entry 41's question about what a fact *is*. It gives both a shape to live in.
* It is not reversible after day 3 except by rolling back to the SQLite file
  and losing whatever the pipeline wrote since. That is the risk the three-day
  window and the sampled verification are spent buying down.
