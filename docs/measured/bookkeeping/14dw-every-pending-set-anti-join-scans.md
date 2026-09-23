# § 14dw. Every pending set that is an anti-join scans the corpus, and the corpus is now 6.60M (2026-09-18)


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
