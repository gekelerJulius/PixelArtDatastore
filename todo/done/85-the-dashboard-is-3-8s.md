## 85. The dashboard is 3.8s a load, and none of it is per-request

* **Status quo** - `/` is **3.8s warm** against § 14dx's 1s gate, and warm is
  the only state it has: `dash_rows`, `label_rows`, `totals` and
  `pending_counts` are not cached, so every load pays them again. § 14ft took
  `dash_rows` 4.34s -> 2.13s by sampling its four `id % 20 = 0` panels by page
  instead, which is where the cheap half went. What is left is three real
  whole-corpus aggregates - `dash_rows.caps` (0.86s, a GROUP BY over
  `cap_wd_at`/`cap_florence2_at`), `totals` (1.36s) and `label_rows` (1.32s) -
  plus `browse_dash.sample()`, which is still `i.id % 20 = 0` over 10,522,732
  rows for the distributions, cached once per process. `pending_counts` (1.32s)
  stays live by design and is the one number that may not be an hour old.
* **Improvement** - `pg.MATVIEWS` already exists for exactly this and `pad
  dashviews` already refreshes it hourly; `caps`, `totals` and `label_rows`'s
  remaining scans are three more entries in it, and `sample()` takes the
  `TABLESAMPLE SYSTEM` that `outliers.matrix` grew in § 14ft. Yardstick: `/`
  under 1s in `probes/browse_cost.py`, with `pending_counts` still live.
* **Code ready** - partial. The matview machinery, its refresh job and the
  sampling argument all exist; the DDL and one Alembic revision do not.
* **Time** - ~2h, no card.

**2026-10-04 - done (§ 14gs).** `/` had grown to 6.1-6.4s warm and is now
**0.68s** over HTTP, with `pending_counts` still live through `/pending.json`.
`totals` and the captioned-per-source counts are columns of `dash_sources`.
`dash_shape` and `dash_captions` are new views (migration `0010`), and
`sample()` samples by page. The cold first hit is still ~10s, because
`sample()` builds its numpy matrix once per process.
