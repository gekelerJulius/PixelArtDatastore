# § 14gs. `/` is 0.68s: every panel but pending work is a read of an hourly view (2026-10-04)

TODO entry 85. By the time the work started, `/` was **6.1-6.4s warm**, not
the 3.8s the entry quoted, because the corpus had grown to 7.87M live and
16M rows in all. The bar was § 14dx's 1s, with `pending_counts` still
live. The figures below are one call of the real view function against the
live store with the pipeline running (`probes/browse_cost.py`, which now
times `dash()` and `labels_view()` whole), plus three `curl`s of the running
server.

| | before | after |
|---|---|---|
| `totals()` | 3.37s | 0.08s |
| `dash_rows()` | 4.10s | 0.15-0.17s |
| `dash()` warm, the whole of `/` | 6.10s, 6.39s | **0.67s, 0.74s** |
| `GET /` over HTTP, warm | - | **0.68s, 0.69s** |
| `sample()` cold, once per process | 12.97s | 9.23-11.84s |

**Every number on `/` was already allowed to be an hour stale** (the owner's
call in `pg.MATVIEWS`). The time went on three things that did not use that
allowance:

* `totals()` re-scanned live `images` for eight counters, and `dash_rows`'
  captioned-per-source scanned it a second time. Both now ride on
  `dash_sources`' own hourly scan as extra columns, together with the exact
  mean area and colour count per source. That makes the source table's
  counts **exact**: they used to be a page sample x 20. The refresh got
  **2.5s** an hour slower.
* sizes, formats and pixel scales were three `TABLESAMPLE` reads of the
  16M-row table, 0.4-0.7s each. They now come from `dash_shape`, which takes
  the same 5% page sample once an hour (1.5s). These panels count every
  state, as they always have. A NULL now shows as `?`, because the view's
  unique key cannot hold a NULL.
* the per-captioner caption stats, and the caption total on `/`, were a
  GROUP BY over all 7.0M captions, 1.65s. That is now `dash_captions` (1.6s an
  hour).

`pending_counts()` is unchanged at 3.7-5.0s. It is not part of `/`'s render:
the page fetches it from `/pending.json` after paint, so pipeline progress is
still live.

**The cold first hit is still ~10s**, and it is `sample()`. Moving it from
`id % 20` to `TABLESAMPLE` (`outliers.matrix(sample=5)`) saved only 1-3s. The
rest is Python building the ~400k-row score matrix, which is per-process and
cached until `?refresh=1`. Only `./restart-browse.sh` pays it again.

**`/labels` is 3.6s and was not the yardstick.** Its caption-length histogram
now samples `captions` by page instead of scanning it for `image_id % 7`.
`label_rows()` measured 0.80-3.39s across runs with the pipeline writing, so
that number is noise-bound. A `dash_captions`-style histogram view is how to
take it under a second if anyone asks.

Migration `0010` drops and rebuilds the three views. `pad dashviews`
refreshes them with the rest.
