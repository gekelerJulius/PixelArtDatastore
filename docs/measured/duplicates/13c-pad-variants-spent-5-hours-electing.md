# § 13c. `pad variants` spent 5 hours electing representatives (2026-09-03)


The signing half of the pass wrote 287,675 signatures and finished. The
grouping half then ran for **4h47m** without printing anything, and the reason
is one query:

```sql
SELECT id FROM images WHERE variant_id=? ORDER BY ... LIMIT 1   -- 999.3 ms
SELECT id FROM images WHERE shape_sha=? AND variant_id=? ...    --   0.4 ms
```

**Nothing indexes `images.variant_id`.** `group()` runs this once per family to
elect the representative, so each one is a scan of 694k rows - and `REP_ORDER`
opens with `coalesce((SELECT max(cos) FROM align a WHERE a.image_id =
images.id), -2)`, a correlated lookup into `align` for every row scanned. Over
the 18,906 `copy` and `variant` families that is **5.25 hours**; with the
signature in the predicate it is **8 seconds**, a factor of 2,500.

The fix is the predicate, not an index. The rows are the same set either way -
the `UPDATE` immediately above the query has just written this `gid` onto
exactly the rows carrying this signature - and `idx_shape_sha` / `idx_pix_sha`
already exist, so it costs no DDL, no migration and no exclusive lock on 694k
rows. `_attach_one` had the same query for the same reason and is fixed with
it; there it is per *arriving image*, in the `sign` pipeline stage, so a
scraped image that formed a new family paid a second of scan inside a stage
budgeted at 1.0ms.

Two general readings, both of which have bitten this file before:

* **A column added by `ALTER TABLE` gets no index by default.** `variant_id`
  arrived with entry 16 and every query on it was written to be correct, not
  fast. `EXPLAIN QUERY PLAN` on the queries a new column introduces is a
  three-minute check that would have caught this before the pass ran.
* **A phase that prints nothing is a phase nobody measures.** `fill()` reports
  every 2,000 rows and was known to be fine; `group()` reports one dict at the
  end, and five hours of it looked identical to a lock wait from outside.
