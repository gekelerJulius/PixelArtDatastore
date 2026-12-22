# § 14gs. `/` is 0.4s and every review page under a second: hourly views, one shared sample, three indexes (2026-10-04)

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

## Follow-up, same day: the cold hit, `/labels` and `/label`

The owner's bar for the second pass: every page under 3s in any case, and
usually much less, including the first hit after `./restart-browse.sh`. The
figures are `probes/browse_cost.py` (one call each, pipeline running) and
`curl` against a server restarted a moment before.

| | before | after |
|---|---|---|
| first `GET /` after a restart | 10.6s | **1.9-2.2s** if hit at once, 0.39s once warm-up finishes |
| `dash()` warm | 0.67-0.74s | **0.38s** |
| `labels_view()` warm (`GET /labels`) | 1.0-3.6s | **0.35-0.45s** |
| first `/label/queue.json` after a restart | 6.9-8.2s | **0.25-0.44s** |
| `/label/stats.json` (polled every five answers) | 5.2-7.2s | **0.54-0.94s** |

* **`/` reads `/outliers`' sample.** Its own 1-in-20 `sample()` was a second
  numpy matrix of ~400k rows. `/` only draws a histogram and a median per
  axis from it, and `browse_util._sample`'s 1 in 200 (~40k rows) does both.
  That matrix is 0.83s cold. `serve()` now builds it on a thread at startup,
  beside the deck warm-up, so a first `/` either finds it ready or waits for
  the rest of it.
* **`/labels`' caption-length histogram** read 350k lengths (2.9s of a 3s
  page). It now reads 35k, at the same 1 in 200.
* **`/label`'s card decks** read their cards by `attr` alone. Card values are
  JSON up to 8k characters, which is outside `idx_facts_attr`'s
  `length(value) <= 200` bound, so every deck was a parallel scan of 71M
  facts, ~1s. The first fetch after a restart walked six of them before one
  had cards. The fix is `idx_facts_attr_only (attr text_pattern_ops)`: 481 MB,
  built in 16s. The `text_pattern_ops` is for `LIKE 'reask:%'` under the
  store's `en_US` collation.
* **`/label`'s tally** had three costs:
  * the human-facts GROUP BY was a 71M-row scan. It is now
    `idx_facts_human` (970ms -> 19ms), and the query carries that index's
    length bound; no human answer is longer than 200 characters.
  * `human_medium` was a 16M-row scan for 5.5k rows. `idx_human_medium` fixes
    it, and `medium.tally` now drives from that index (0.8s -> 0.03s).
  * `util.ci` was 2.5ms a call through `binomtest`, ~800 calls a poll. It now
    calls the same `beta.ppf` quantiles directly, 0.05ms. That matches
    `binomtest` within 1e-14 over n in 1..5000.

  What remains is `suspects.tally`, 0.27-0.33s, mostly `pad_json` parsing 17k
  cards.

**And a connection leak.** A query with a list parameter (`= ANY(?)`) leaves
psycopg's connection in a reference cycle. A dropped `db.connect()` then
survived until the cyclic GC ran, idle in transaction the whole time. One
`/label` poll held a snapshot for 10+ minutes, and revision 0011's
`CREATE INDEX CONCURRENTLY` waited on it. `db.Conn.__del__` now closes the
connection: the wrapper is outside the cycle, so it dies on its refcount, and
a client-side cursor keeps its rows after the close. This was in every
process, not just browse. `pad-scrape-pixilart` (up three days) is on the old code until its
next restart.

Revision `0011` adds the three indexes. No row was touched.
