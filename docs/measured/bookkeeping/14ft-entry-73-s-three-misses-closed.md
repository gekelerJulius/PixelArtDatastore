# § 14ft. Entry 73's three misses, closed: the gate goes in the index predicate, `?q=` gets trigrams, and `scoring()` stops reading the corpus to describe it (2026-09-21)

*Was issued as § 14eh, an id the captioners log had already used; renumbered 2026-10-02.*

§ 14dz read the Postgres cutover against its own five yardsticks and three
missed. This is the fix for each, measured the same way, on **10,522,732**
rows - a fifth again on § 14dz's 8.68M. The two that passed were not re-tested.

## 1. The gated pending sets: the gate has to be *in* the index predicate

`idx_pend_caption_florence2`, `_caption_wd_tagger`, `_artist_focus` and
`_attrs` covered the stage's own predicate and nothing in `pg.GATE`.

**The plan had already changed since § 14dz, and not for the better reason.**
At 10.5M rows the planner no longer takes a `Seq Scan`: it takes a *Parallel
Index Scan* on the pending index with the four gate columns as a `Filter`,
four workers, 27ms. The clock passes (27ms against 100ms) and the buffer count
passes (85-227 against § 14dz's 25,895), so on § 14dz's stated yardstick this
miss had silently become a pass - by moving from one wrong plan to another.
**The filter is the durable half**: `Rows Removed by Filter` is 13-47 per 64
today only because the backlog is enormous, and it grows without bound as the
backlog drains, which is exactly when a pending probe has to be cheap.

Revision 0003 puts the gate in the predicate. `probes/pending_plans_pg.py`,
LIMIT 64, `EXPLAIN (ANALYZE, BUFFERS)`:

| stage | before | after |
|---|---|---|
| caption-florence2 | 27ms, 125 buffers, 4 workers, filter | **0.3ms, 8 buffers** |
| caption-wd-tagger | 27ms, 126 buffers, 4 workers, filter | **0.3ms, 8 buffers** |
| artist-focus | 25ms, 227 buffers, 3 workers, filter | **0.5ms, 38 buffers** |
| attrs | 27ms, 85 buffers, 3 workers, filter | **0.3ms, 10 buffers** |

All fifteen stages are now 0.1-0.5ms at 2-124 buffers, no `Seq Scan`, no
parallel worker and no filter. Most of the 27ms was never the scan at all - it
was JIT compiling the filter expression (17-21ms of `Emission` per probe, on a
query returning 64 ids). A predicate an index answers is a query with no
expression to compile.

**The probe now checks buffers too**, at 1,000, because that is the half that
moved first and § 14dz's two-part yardstick would have called this fixed.

**The gate's two literals are frozen into DDL, so they are now copied.**
`pg.GATE_CONF` / `pg.GATE_TIERS` beside `pg.GATE`, rather than imported from
`medium.GATE` and `suspects.PASS` - `pad/pg.py` has to stay importable without
torch, and an index predicate cannot read a constant anyway. A copy that drifts
is silent: the four stages keep returning the right rows off an index the
planner stops matching, and nothing says so. `tests/test_pg_gate.py` asserts
the two agree character for character, so moving either is a test failure and a
new revision rather than a stage that got slow for no reason anybody finds.

## 2. `?q=` is five unanchored LIKEs, and only a trigram index serves one

12.05s for `?q=knight` (§ 14dz). `LIKE '%term%'` cannot use a btree at all, so
there was no index on any of the five: `image_facts.value`, `images.path`,
three `image_side.meta->>` keys and `captions.text`. pg_trgm's GIN is the one
index that answers an infix match. No FTS and no tsvector column: stemming
would have to be explained every time a search for one word missed its plural,
and this is a debug tool.

**The indexes are not the whole of it: the query has to be a shape they can
serve.** With all six built, `?q=knight` was **4.52s** - and 4.17s of it was a
`Seq Scan on images` evaluating `path ~~ '%knight%'` per row, with
`idx_path_trgm` never opened and the other four subplans costing 170ms
*between* them. `EXISTS(...) OR path LIKE ? OR id IN (...)` gives the planner
nothing to bitmap together: one branch is a predicate on the scanned table and
the rest are id-lists. As `id IN (branch UNION ALL branch ...)` every branch is
its own Bitmap Index Scan and the outer query is an id lookup.

| `?q=knight` | § 14dz | trigram only | + the union rewrite |
|---|---|---|---|
| the page | 12.05s | 4.52s | **0.62s** |
| `count(*)` alone | | 4.17s | 0.25s |
| rows for one page alone | | | 0.26s |

32,344 hits either way. **This misses the 0.5s yardstick by 0.12s** and is 19x
what it was. What is left is two evaluations of the same union - one to count
and one to page - each already at 0.25s, and both are mostly the trigram
index's heap recheck (`captions` 26,269 heap blocks, `image_side` 18,747),
which is what `LIKE` over a GIN of trigrams costs. Counting with
`count(*) OVER ()` would make it one evaluation and was not taken: on an
*unfiltered* grid page the count terminates early off `images_pkey` and the
window function would force all 10.5M rows through it instead.

## 3. `scoring()` read 4,969,547 rows to compute twenty medians

66.2s, once per process, and paid on the first hit of `/outliers` **and of
every detail page** - the outlier panel on `/i/<id>` indexed the corpus-wide
matrix to read one row out of it. Two separate mistakes wearing one number.

**The panel wants a row, not a ranking.** `outliers.scores` already took a
`where` and a `ref`, so scoring one image against medians taken elsewhere was
a call it could already make; what was missing was somewhere to get `ref`
from. `outliers.corpus` is that - the robust scale *and* the raw medians the
panel prints, off one read - and the panel falls back to a one-row `scores`
when the id is outside the sample. **0.007s against 66.2s**, and
`tests/test_outliers.py` asserts the one-row z-scores equal the whole-corpus
ones rather than asserting that it is fast.

**The ranking wants a sample.** What the corpus contributes to a z-score is a
median per axis, and a median's standard error on 33k rows is under a
hundredth of the MAD it is divided by. `/outliers` therefore ranks every 200th
id - 33,791 rows, 560 pages of a queue nobody pages past the first ten of.

| | before | after |
|---|---|---|
| the read | 4,969,547 x 20 | 33,791 x 20 |
| `scoring()` first hit | 66.2s | **0.50s** |
| `/i/<id>` outlier panel, first hit | 66.2s | **0.007s** |

**A sample at 1-in-20 was not enough on its own**, and neither was sampling by
id. The first version kept the dashboard's `DASH_SAMPLE` and read 337,481
rows: 4.7s for `scoring` and 5.1s more for `corpus_ref`, because they were two
reads of the same matrix. The fetch is the whole cost and the numpy is not -
`outliers.matrix` is public now, and one cached read feeds both.

Then **`WHERE i.id % 200 = 0` is itself a full scan**: no index answers it and
none can, so it read all 10,522,732 rows to return 33,791, at 0.92s against
0.18s of numpy on the result. `TABLESAMPLE SYSTEM (0.5)` on `image_stats` is
the same ~34k rows for **0.28s**, and it does not grow with the corpus.
SYSTEM draws whole pages, so its rows are clustered by insertion order; 0.5%
of `image_stats` is ~2,900 pages, which is far more independent draws than a
median needs.

**The same scan was four of `dash_rows`'s six panels.** `id % 20 = 0` for the
source, size, format and scale panels: 0.73-0.92s each, five scans of `images`
in one call. By page instead, `dash_rows` is **2.13s against 4.34s** - at a
corpus a fifth larger than the 2.78s § 14dz measured. The remainder is `caps`
(0.86s), which is not a sample but a real corpus-wide GROUP BY over
`cap_wd_at`/`cap_florence2_at`; it belongs in `pg.MATVIEWS` with the rest of
the hourly aggregates and that is a revision of its own, not this one.

## What the fixes cost, and the one that nearly cost more

`idx_path_trgm`, `idx_cap_text_trgm`, `idx_facts_value_trgm` and three
`idx_meta_*_trgm` are build time and disk, no card and no pass.

**The first draft of revision 0003 stopped the whole store for twelve
minutes.** It replaced each gated index with a plain `DROP INDEX` before
building the new one. `DROP INDEX` takes ACCESS EXCLUSIVE on `images`; it
queued behind a running `medium` pass, and every reader and writer of the
corpus then queued behind *it* - seventeen backends at 700s and climbing,
including the probe measuring the thing. Cancelled, nothing dropped, nothing
lost. The revision is CONCURRENTLY on **every** statement now, and it builds
the replacements under a new name (`idx_pend_*_gated`) and drops the old ones
after, so no stage is ever a minute without an index and a failed build leaves
the previous one serving.

**And `CREATE INDEX CONCURRENTLY` waits out every transaction that was open
when it started** - which is how it came out that `db.connect()` left its
connection `idle in transaction` from the moment it opened. `SET
hnsw.ef_search = 400` is the first statement and nothing committed it, so
`pad browse` held an open snapshot for the life of the process: five hours on
the one seen here. That pins autovacuum as well as blocking every concurrent
index build. One `conn.commit()` after the SET, which a session-level SET
survives.

## The method lesson

**A yardstick with two clauses passes when the plan moves to a third bad
shape.** § 14dz's was "under 0.1s and no `Seq Scan`", and 18 days later the
same four stages read 25,895 buffers under a plan with neither. Buffers was
the clause that would have caught it, and it is in the probe now.
