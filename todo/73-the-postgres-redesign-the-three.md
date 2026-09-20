## 73. The Postgres redesign: the three yardsticks that missed

* **Status quo** - the re-measure is **done** (`docs/measured/bookkeeping.md`
  § 14dz, 2026-09-19): five yardsticks, **two pass, three miss**, and running
  the probes is what found two bugs the offline suite cannot see. The pending
  probes' clock passes everywhere (0.1ms-39.1ms against a 100ms gate, where
  SQLite was 3.2-8.3s) but the **plan fails on the three gated stages** -
  `idx_pend_caption_florence2`, `_wd_tagger` and `attrs` cover the stage's own
  predicate and nothing in `pg.GATE`, so the planner takes four parallel
  workers over `images`: 25,895 buffers for 64 rows. The viewer is under 0.5s
  on everything except `?q=knight` (**12.05s**, the documented LIKE scan over
  `captions`/`image_facts`/`meta->>`) and `scoring()` (**66.2s** once per
  process, 4,969,547 rows x 20 axes, and the first hit on `/outliers` *and*
  every detail page). `/similar` is **0.03s** against 14s idle and 280s loaded.
  The dashboard is 3.8s warm against a 1s gate, held up by `dash_rows` 2.78s
  and `pending_counts` 2.79s. The merged `measure` is 50.8 rows/s against the
  pair's 48.0, **1.06x against a 1.08x gate**, on a baseline measured on
  another store and a corpus twelve times smaller - a miss that cannot be
  settled without the code the merge deleted. Two bugs fixed on the way: five
  view functions raised rather than rendering (`scoring`, `similar`,
  `dupes_view`, `groups_view`, `dupe_calibration`), so the entire review half
  of the viewer had been a 500 since the cutover, and the ETL's COPY never
  advanced the identity sequences, so the first `INSERT ... RETURNING id`
  after it died on `groups_pkey` - `pg.sync_sequences` now runs after the
  vectors stage.
* **Improvement** - the three that missed, cheapest first. One partial index
  per gated stage over `(pending predicate AND gate)`, yardstick: no
  `Seq Scan on images` in `probes/pending_plans_pg.py` and the buffer count
  under 1,000. A GIN trigram index for `?q=`, yardstick: under 0.5s. Then
  `scoring()`, which wants a sample or a materialized view rather than 20 axes
  over five million rows, yardstick: under 1s on first hit. `dash_rows` and
  `pending_counts` fall out of the first of those.
* **Code ready** - all three are DDL plus an Alembic revision; the probes that
  score them all exist and run (`probes/pending_plans_pg.py`,
  `probes/browse_cost.py`, `probes/lane_rates.py`).
* **Time** - half a day, no card.
