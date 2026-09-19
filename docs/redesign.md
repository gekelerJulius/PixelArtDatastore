# The Postgres redesign

Status: **the window is closed. 2026-09-19.** The store is PostgreSQL 17 +
pgvector on `/dev/nvme0n1p1`, every module reads it, and § 8's stage changes
landed in the same pass. It supersedes TODO entries 70, 71, 72 and 41, which
are the four symptoms it was the treatment for.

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
one-shot load, resumable and verified); `alembic/` (baseline `0001`, plus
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

### 1. Identity: one row, one id, forever

The single most load-bearing change, and the one that deletes the most code.

Today `ingest.retire` moves a row from `images` to `rejects`, **destroying the
id**. Everything downstream is a workaround for that: `dupe_edges` and
`pair_verdicts` are keyed by *path* because there is no id to key by;
`emb_retired` exists as a whole separate 4.6 GB table because `embed.forget`
would otherwise destroy the only copy of a reject classifier's positive class;
`ingest.restore` re-adds under a new id and lost 12,930 edges doing it
(§ 14ca); and retire hand-deletes from seven tables because no foreign key
cascade exists.

    state  IN ('live', 'rejected', 'unusable')

Retire becomes `UPDATE images SET state='rejected', reason=..., retired_at=...`.
Restore is the same statement backwards. Nothing moves, nothing is deleted, no
id is ever reused. `rejects` and `emb_retired` both disappear as tables —
9.6 GB of the store is structural duplication caused by one missing column.

This makes CLAUDE.md's **"never delete an image or a row"** structural rather
than a convention seventeen call sites have to remember. Every `WHERE` that
means "live images" becomes `WHERE state='live'`, carried by a partial index.

*Verification this is safe:* the rule to preserve is that a retired row keeps
everything needed to reverse it. It keeps strictly more here — today retire
deletes the stats, captions, align and text-embedding rows; under this design
it can keep them, and restore stops being a re-derivation.

### 2. Shape: a narrow core

`images` becomes the hot columns only — everything fixed-width, everything
that a filter or a sort or a pending predicate names:

    id, path, sha256, source, state, added_at,
    width, height, pixel_scale, n_colors, has_alpha, alpha_ratio,
    format, bytes, phash, dhash, n_frames, sheet,
    clean_path, native_w, native_h, true_colors, was_lossy,
    pix_sha, shape_sha

That is ~25 narrow columns instead of 42 wide ones. Out of the core and into
typed side tables:

* `palette`, `true_palette`, `meta`, `artist_text` — wide TEXT/JSON, read only
  on a detail page. `meta` becomes **JSONB**, so `json_extract(meta,'$.sheet_of')`
  and its hand-built index become a GIN index and a real operator.
* the ten paused `attrs` facet columns (`style`, `medium`, `perspective`,
  `time_of_day`, `setting`, `mood`, `objects`, `characters`, `items`,
  `scenery`) — the facet half of `attrs` has been paused since § 12d and these
  are dead weight in every scan of the table. They do not come back in any
  form: § 8 deletes that half, and the 1,991 rows it had answered land in
  `image_facts` with `source='attrs'`.

The win is arithmetic: a narrow core over 6.6M rows is well under a gigabyte,
and Postgres will hold it in `shared_buffers`. Combined with index-only scans
this is where the viewer's 3.8-45s numbers go to die.

### 3. Facts: typed side tables, not EAV

Today "what is true about this image" lives in four shapes (entry 41): paused
columns on `images`, wide `stats`, tall `attributes`, tall `image_probes`.
Entry 41 proposed collapsing all of it into one EAV table. That was the right
diagnosis and, on reflection, the wrong cure — an untyped
`(image_id, attr, value TEXT)` makes every read a pivot and every number a
cast, and CLAUDE.md is explicit that `stats`' twelve axes must stay one vector
because the robust z-scores read them together.

So: **three typed tables, by what the fact *is*, not by who wrote it.**

* `image_stats` — the measurement vector. Stays wide and typed, as today. One
  row per image, `REAL` columns. This is the one shape that was already right.
* `image_facts` — categorical claims: `(image_id, attr, value, conf, source, at)`
  where `source` distinguishes `'human'` | `'probe:siglip2'` | `'attrs'` |
  `'wd-tagger'`. Absorbs `attributes`, `image_probes` and the paused columns.
  A declined answer stays an absent row, as `image_probes` already
  decided. **This is the tall table, and it is tall because these facts really
  are (image, attr, source) triples** — a human answer and a probe's answer to
  the same question have to coexist and be scored against each other, which is
  exactly what a column cannot express.
* `captions` — unchanged in shape, `(image_id, model, text)`. Already correct.
* `image_tags` — `(image_id, tag, source, at)`. wd-tagger's tags stop being a
  comma list inside a caption row, which is what makes `/label`'s draw able to
  `GROUP BY` them at all.

**Tags were meant to live in `image_facts` and cannot** (2026-09-18, found by
the ETL's first real run). They collide on its `(image_id, attr, source)` key:
a fact is *one* value per triple and a tag set is 19.1 of them. Measured on the
store, that is **14,216,670 tag rows over 746,155 images, against 10,401,000
actual facts** — more than every other fact combined, each carrying an
always-NULL `conf`. Widening the key to include `value` would admit them, but
then a re-run of a single-valued fact like `suspects:tier` inserts a second row
instead of replacing the first, so every writer in every GPU stage would have
to `DELETE` before `INSERT` or silently accumulate contradictory answers. One
narrow table instead, and `image_facts` keeps the upsert its 10.4M rows want.

### 4. Relations: two shapes, not six

Today "these two are related" is said six ways: `pix_sha`/`shape_sha`,
`variant_id`, `group_id`, `images.sheet`, `meta.$.sheet_of`, and `dupe_edges`.

* `membership (image_id, group_id)` with `groups(id, kind, rep)` — takes
  `group_id`, `variant_id`, sheet parentage and animation sequences. An image
  can be in several groups of different kinds, which is the thing two columns
  could not express and which forced `variant_id` to exist beside `group_id`.
  `meta.$.sheet_of` and its index are deleted.
* `dupe_edges (a_id, b_id, relation, cos, origin, at)` — **keyed by id now**,
  because ids survive retirement. A suspicion is a pair, not a membership;
  CLAUDE.md is right that these are different and they stay different.
* `pair_verdicts` — same, re-keyed to ids.

`pix_sha`/`shape_sha` stay columns on the core: they are *facts about the
pixels*, and the families come out of a `GROUP BY` on them, which is the
cheapest correct thing and should not be touched.

`dupes` (42M rows, the hash/cosine candidate pairs) merges into `dupe_edges`
with `origin` naming the method. Two tables saying "these two might be the
same" is one table.

### 5. Pending sets: partial indexes

Every stage's pending set becomes a predicate with a partial index over
exactly it — what `idx_unclean` already proves works, and what entry 70's
marker columns were a manual simulation of:

    CREATE INDEX ON images (id) WHERE state='live' AND clean_path IS NULL;

For the anti-join stages the predicate moves onto the core as a `NOT NULL`
column the stage itself writes (`embedded_at`, `stats_at`, ...) — **not** as a
separate marker that can drift, but as the timestamp the stage writes anyway.
This is entry 70's design with its own objection answered: entry 70 worried
that a missed clearing site is a row that never pends again, and the answer is
that the column is written in the same statement as the output, so there is no
second site to miss.

Yardstick: every probe in § 14dw's table under **0.1s**, re-measured with
`probes/pending_plans.py` ported.

### 6. Vectors

One table per model, `halfvec(1152)`, HNSW on the image vectors only:

    CREATE TABLE emb_image (image_id BIGINT PRIMARY KEY REFERENCES images(id),
                            v halfvec(1152) NOT NULL, at TIMESTAMPTZ NOT NULL);
    CREATE INDEX ON emb_image USING hnsw (v halfvec_cosine_ops);

fp16 halves 31 GB to ~15.5 GB. `emb_retired` is gone — a retired image keeps
its row and its vector, and `WHERE state='live'` is what excludes it from
`/similar`, which is a predicate rather than a second table plus the careful
dance in `ingest.retire` that a comment has to explain.

`dupes.vectors` reads `halfvec` out in bulk as it does today. `/similar`
becomes an HNSW query: milliseconds instead of 14s.

**The PCA gate.** Before the window, on a few hundred pairs, per CLAUDE.md's
kill-gate rule: does a PCA to 256 dims preserve the neighbour sets that
`dupes`, `notpix` and `/similar` act on? Yardstick: recall@16 against the
exact full-precision neighbours **>= 0.98**, measured on 500 sampled query
images, and the reduced space's cosine within +-0.01 of the full one on the
pairs `variants.relation` calls `copy` and `recolour`. If it passes, HNSW
indexes the reduced vectors and the full ones stay stored — a bad projection
is then one `REINDEX`, and nothing is lost. If it fails, `halfvec` alone.

**It failed, 2026-09-18, and the question is closed** (`probes/pca_gate.py`,
docs/measured/bookkeeping.md § 14dy). On 200,000 vectors: recall@16 **0.7339**
against the 0.98 gate, and |dcos| on each query's nearest pair **p50 0.0942**
against the 0.01 tolerance - nine times over, on a threshold whose entire
working range is 0.001 either side of `dupes.VETO`. 256 components carry 0.8805
of the variance and none of the cut. So `halfvec(1152)` indexed directly, which
is what `pad/pg.py` builds; there is no reduced table and no re-rank step.

### 7. The viewer

Every corpus-wide aggregate becomes a materialized view refreshed hourly — the
owner's choice of approximate and up to an hour stale is
what makes this a three-line answer instead of the counter tables entry 72
was weighing:

    CREATE MATERIALIZED VIEW dash_sources AS SELECT source, count(*) ... ;
    REFRESH MATERIALIZED VIEW CONCURRENTLY dash_sources;   -- hourly, no lock

`srcs_list`, `reject_kinds`, `totals`, `timeline`, `palette_top`, `dash_rows`,
`label_rows`, `scoring` all become selects over a view with a handful of rows.

**What the port got wrong here, found 2026-09-19.** "A pipeline phase" was
never written: `pg.refresh_matviews` had no caller anywhere, so all four views
held whatever the `CREATE MATERIALIZED VIEW` populated them with on an empty
schema — nothing. The dashboard read 0 sources, 0 rejects and an empty facet
cloud for the whole window and none of it looked like an error. It is a
`run-all.sh` job now (`pad dashviews`, hourly), beside the scraper walks,
because "an hour has passed" is not a pending set and so cannot be a stage.
Three more views (`dash_tags`, `dash_meta`, `dash_palette`) took the clouds
the port had left as per-load scans: the cold page was **14.5s** against its 1s
gate and is **6.8s**. `pending_counts()` is live on purpose and was ~6s of
that; it runs its fifteen counts on fifteen connections now, so it costs the
slowest one rather than their sum and the page is **3.8s**. One connection
could not do it - psycopg runs one statement at a time on it - so the fan-out
is connections, and `pending_iter()` stays serial because `pad status` prints
each stage as its count lands. The 1s gate is still unmet and the floor is
`attrs`' own pending query, 2.08s, which every other count now finishes
waiting on.
The `lru_cache` decorators, `clear_caches()` and `?refresh=1` all disappear;
so does the rule that `./restart-browse.sh` costs 340s of recomputation.

`pending_counts()` is the exception and stays live — once pending sets are
partial indexes it is a handful of near-empty index lookups, and pipeline
progress is the one number that must not be an hour old.

Retires TODO 71 and 72 entirely.

### 8. Stages merged or dropped

You asked for this explicitly, and there is precedent: `embed-naflex`,
`notpix` and `caption-joycaption` were each retired into something else in the
last fortnight and the pipeline got simpler and faster each time.

**Decided by the owner, 2026-09-18, on the two measurements below.** 17 live
stages become 15.

* **`frames` folds into `features.extract`.** `groups.frames` is
  `getattr(im, "n_frames", 1)` on an image `extract` already holds open
  (`pad/features.py:136`), so the whole stage is one line inside a decode that
  is already paid: **+0.49ms on a GIF, and nothing measurable on PNG or WebP**
  (|difference| < 0.1ms over 300 files of each, `probes/frames_in_extract.py`).
  GIF is 5.6% of the corpus, so corpus-wide this is **0.027 ms an image at
  ingest** — against a stage whose *ordering* SELECT alone is ~6.5s a call,
  which is why its chunk multiplier had to be 128. The stage, its runner, its
  multiplier and its scan all go; `n_frames` becomes NOT NULL from birth and is
  a core column in § 2 rather than a nullable one. The cost lands on the
  scraper's worker threads, where `extract` already runs: ~5s a minute at the
  measured 10k/min arrival rate, spread over the pool.

* **`stats` and `pixels` become one `measure` stage.** Both open
  `COALESCE(clean_path, path)` and both write columns of the *same* `stats`
  row; `outliers.measure` wants `fit()`+RGBA and `pixels._job` wants RGB capped
  at 1200 and 512, which one open serves — `fit`'s in-place `thumbnail` simply
  runs second. The decode is **16.30ms paid twice against 10.47ms paid once,
  1.56x** (`probes/stats_pixels_decode.py`, n=400 uniform live images), and the
  decode is 21% of the pair, so the merge is **1.08x on the combined stage**
  (78.99 ms/img single-threaded, ~73.1 derived) plus one of the two pending
  scans (3.8s + 3.5s, § 14dw). At 6.6M rows that is roughly 2.9h of CPU lane a
  full pass. This is the `dither`+`aa` merge one level up, and it takes the same
  shape: **one** pending predicate — "missing any column of `image_stats`" —
  written once and read by both the scheduler and the runner. The cost of that
  single predicate is that adding a stats column re-pends the decode for
  `dither`/`aa` too; that decode is one the column addition was paying anyway.

* **The paused facet half of `attrs` is deleted.** `FIELDS_FULL`, the
  `--facets` flag and the ten facet columns go. It has not written a column
  since § 12d and had answered **1,991 rows of 6,716,808** — 0.03%. Those 1,991
  are not dropped on the floor: the ETL carries them into `image_facts` as
  19,910 rows with `source='attrs'`, which costs nothing because § 3 is building
  that table regardless, and reviving the half later is then a write to an
  existing table instead of a migration. The code is recoverable from git if it
  is ever wanted back.

* **`embed-text`'s pending set** (`captions` GROUP BY anti-join) is one of the
  scan class this whole document is about; § 5 makes it a predicate. No stage
  change, and no separate decision — it falls out of the design already agreed.

**Rejected: merging `arrival` and `suspects`.** Their pending sets differ by
exactly one clause — `suspects` also requires a `stats` row — so merging gates
the stage that *retires proved copies* behind the measure lane. `arrival` had
770,792 rows pending against `stats`' 2,492,691 on 2026-09-18. The saving would
have been two scans of 5.8s and 7.9s, which § 5's partial indexes take to ~0
anyway. Declined by the owner on that reading.

Not touched: `clean`, `sign`, `embed-image`, `split`, `medium`, both
captioners, `align`, `artist-focus`, `neighbours`, `attrs`' caption half. Each
has a documented reason to exist in its own place in `STAGES`.

### 9. Operations

* **Data directory on `/dev/nvme0n1p2`**, reformatted ext4 — a second NVMe, so
  the database stops sharing a spindle with 1.34 TB of image files that four
  scrapers write to continuously. This is a throughput win the current design
  cannot have at all.
* **Tuning**, for 93 GB RAM / 20 cores: `shared_buffers=24GB`,
  `effective_cache_size=64GB`, `work_mem` sized per-connection not globally,
  `max_parallel_workers_per_gather=4`, `maintenance_work_mem=8GB` for the
  index builds. Autovacuum tuned *up* for `images` — 6.6M rows under constant
  UPDATE is exactly the workload that bloats if it is left at defaults.
* **Backups to the 3.6 TB Toshiba**: `pg_basebackup` + WAL archiving, so
  backups stop living on the disk they protect against. `backup-db.sh` is
  rewritten, not ported.
* **Alembic** replaces `pad migrate` / `db.StaleSchema` / the hand-rolled
  `ADDED_COLUMNS` list and its schema hash.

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
