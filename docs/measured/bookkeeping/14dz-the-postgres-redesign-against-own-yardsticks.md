# § 14dz. The Postgres redesign against its own yardsticks: two of five pass, and the re-measure found five broken views and two dead sequences (2026-09-19)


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
