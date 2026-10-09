## 135. `dupe_edges.relation` holds a float inside a category (low priority)

* **Status quo** — beside `copy` (1,429,354) and `different canvas`
  (11,037) the column holds hundreds of distinct strings of the form
  `moved 0.017`, one per thousandth, on ~150k edges. A query for "moved by
  less than x" is a string parse, and a `GROUP BY relation` is 300 rows.
* **Improvement** — `relation = 'moved'` and the distance in a numeric
  column (`score` if it is free on those rows, else a new one), by one
  Alembic revision; every reader and writer of the string changes in the same
  edit. Yardstick: `SELECT DISTINCT relation` is under ten values, the
  per-distance counts match before and after, and `tests/test_dupes*` plus
  `-m store` pass.
* **Code ready** — no.
* **Time** — ~1.5h. No consumer is asking, so it waits for the next
  `dupe_edges` migration.
