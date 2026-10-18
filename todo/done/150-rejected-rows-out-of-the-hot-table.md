## 150. Rejected rows out of the hot table

* **Status quo** — `images` is 14 GB of heap and 27 GB of index (DB 267 GB,
  2026-10-17); 17,885,597 of its 24.2M rows are `rejected` against 6,356,315
  `live`. Every index without a `state` predicate, every vacuum and every
  seq scan pays ~3.8x for rows no stage reads.
* **Improvement** — LIST-partition `images` on `state` (live / rejected /
  unusable), so `pg.LIVE` prunes to one partition, `ingest.retire` and
  `pad restore` stay one UPDATE (a row moves partitions), and ids, vectors
  and edges stay put - "never delete a row" holds. Yardsticks: index bytes on
  the live partition, autovacuum duration on `images`, and `EXPLAIN` of the
  stage pending queries (no worse). A cheaper first read: how many of the 27 GB
  of indexes are not already partial on `state = 'live'`.
* **Code ready** — no. A partitioned table needs the PK to include `state`
  (or a global id sequence and per-partition PKs), and every FK onto
  `images.id` has to be re-thought; an Alembic revision plus a copy-and-swap
  with the pipeline stopped.
* **Time** — ~1 day of work, a few hours of downtime; nothing on the card.

**Closed 2026-10-17 on its cheaper first read, not booked** (docs/measured/bookkeeping.md
§ 14jh). Every pending index is already partial on live. The indexes that span
rejects are the dedupe keys, and they span them on purpose. A partitioned
table cannot enforce `UNIQUE (path)` without `state` in the key. The one waste
was `idx_path_trgm`, 7.5 GB with 4 scans for a live-only search, and 0024
makes it partial on live.
