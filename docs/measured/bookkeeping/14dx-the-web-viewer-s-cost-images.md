# § 14dx. The web viewer's cost is `images` being 5.5 GB wide, and every filter it offers is a full scan of it (2026-09-18)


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
