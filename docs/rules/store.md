# The store: rows, gates, duplicates, schema

Read before writing a query, a stage, a migration or anything that changes `images`. The short form is in
[CLAUDE.md](../../CLAUDE.md).

**A duplicate is a relation, not a surplus image.** Copies, recolours and
animation frames all sit at cos p50 0.98980 (docs/measured/duplicates.md
§ 13), so no threshold decides. `variants.py` proves `copy` and `recolour`
and groups them; `/pairs` asks a person about the rest. A recolour is kept
(colour conditioning, the fine-tune's best positive pair, `variants.parts`);
its over-weighting is a sampling problem. A suspicion is a `dupe_edges` row
between two ids, worked last through `dupes.last()` - an ORDER BY, never a
WHERE. `pad dupes --apply` retires proved copies only: equal `sha256`, or
equal `pix_sha` whose *original* files decode equal (161 `clean` outputs were
equal and their originals were not, § 14cj). A cutoff once retired 417,268
and a third were not copies (§ 14by). A person's reject takes the file's byte
copies with it (`ingest.retire_family`).

**A label deck or a training set draws only from images past both gates:**
`state = 'live' AND {pg.gate_sql()}`. The medium half is `human_medium` /
`pix_conf`; the reject half is `state = 'live'` itself, since the `reject`
stage retires rows over its cut. Suspects' `tier = 'reject'` is history, not a
gate: nothing writes it since 2026-10-09 and `gate_sql()` does not read it
(§ 14ii). A train tier is a low cut on `reject_p`, certified when a generator
needs one. Apply the gate to the deal, the deck's serving query and the
training rows, because each is filtered separately. The exceptions are the
decks that grade the gates (medium, suspects/holdout/rejectlike, readgate) and
a reason stated in a comment. Count the gated pool before dealing; if it is
short, widen the slice (`objects.deal(width=)`), do not drop the gate.

**Never delete an image or a row.** Rejection is `ingest.retire`: the same row
with `state = 'rejected'` and a `reason`, everything else untouched, and
`pad restore` is one UPDATE back. So every query over `images` names its state
(`pg.LIVE`; `pg.pending()` adds it). The one exception is a rejected file's
bytes, through `pad purge` only: the row, its `meta` url and its vector are
what make a rejection reversible (1.47M copies were 130 GB, § 14ds).
`derived/` is one `clean` re-run. A *live* image's file is never touched.

**A derived file that would copy the original is not written.** `clean` writes
one only when it changed the pixels; otherwise `clean_path = path`. The rest
is lossless WebP, 0.34x the PNG and faster to read (§ 14dt; 518 GB of a
1.34 TB store freed with `pad purge --link`). Two rules from that pass:
`exact=True` on every WebP write, or libwebp zeroes RGB under alpha=0 and 4%
of `variants` hashes move; and `images.width` is post-`fit`, so code deciding
whether a path is safe for `variants.signature` (which opens it without `fit`)
asks `Image.open(path).size`, not the row. Byte-identical originals share an
inode; `rsync -H` keeps it.

**Every stage is resumable and never starves the ones below it.** "Pending" is
pure SQL over columns the stage writes. A row that fails permanently leaves the
pending set (heal it, or `ingest.unusable`), because the scheduler runs the
cheapest stage with work and one immortal failure stalls everything cheaper.

**Keep transactions short.** The scrapers, four pipeline lanes (`run-all.sh`,
§ 14hp) and the browser share one database. Commit per row or small batch: an
open transaction pins autovacuum and blocks `CREATE INDEX CONCURRENTLY`
(`pad browse` held one five hours; `db.connect` commits its own `SET`s), and
lanes updating the same rows deadlock (`db.commit_retry` redoes them).

* **Facets are read through `image_facets`, never off `images`.** `attrs` ran
  once per variant family (retired 2026-10-16, facts kept) and members inherit
  `pg.FACETS` less `pg.COLOURED` through the view. An `attrs` fact means "what
  attrs computed for *this* image"; copying it into members would make a
  re-run untargetable. `content_tags` is built on the view.
* **`pad/pg.py` holds the whole schema; Alembic moves it.** A new column,
  index or view goes in `pg.py` *and* a revision under `alembic/versions/`,
  applied with `alembic upgrade head` (`pad migrate` only prints the
  revision). `pad/db.py` is the connection only. An index on `images` is
  `CREATE INDEX CONCURRENTLY`; stop the pipeline or it waits behind a pass.
* **A stage's pending set is its predicate in `pg.PENDING` and the partial
  index built from it**; "done" is a `*_at` stamp written in the same
  statement as the result. A pass that rewrites a stored input clears every
  stamp computed from it (`clean` clears `measured_at` and `aligned_at`; every
  caption writer clears `aligned_at`): `notpix` was stale on 28.5% of rows
  (§ 14de).
* **Facts are tall, not wide.** A categorical claim is an `image_facts` row
  `(image_id, attr, source, value, conf)` via `pg.FACT`, with `source`
  `human`, `probe:<model>` or `attrs`; a float axis is an `image_stats`
  column; a scalar the gate reads per row (`pix_conf`, `tier`,
  `human_medium`, `reject_p`) is on `images`.
* **A new column has no index, and `EXPLAIN` is the three-minute check.** Run
  the plan over a new column's queries before the pass; no sequential scan of
  `images` is the bar. `pad variants` spent 4h47m on 999 ms scans that an
  existing index did in 0.4 ms (docs/measured/duplicates.md § 13c). The fix is
  usually a predicate.
* **A vector table does not fit in memory by accident.** Order the *ids* in
  one statement, read vectors through a named (server-side) cursor, and place
  each in its id's slot. `dupes.vectors` is the one loader and
  `dupes.topk_sim` the one matmul (fp16, CPU fallback, streamed in column
  blocks because 6.2M vectors are 14 GB). The retired `suspects._iso` had its
  own and was oom-killed 21 times in a day; through them it peaked at 10.5 GB
  (docs/measured/bookkeeping.md § 14du).
* **A shared job has one helper; reach for it first.** `db.utcnow()` for
  every `*_at` stamp; `util.device()`; `util.cores()` / `ram_gb()` /
  `vram_mb()` for what the machine has left (§ 14hp); `util.ci(k, n)` for any
  proportion; `pg.FACT` / `pg.CAPTION` for upserts; `attrs.ask` for llama-swap;
  `ingest.images_under` for a walk; `dupes.vectors` + `dupes.topk_sim`;
  `pref.data` / `model` / `weights` for taste; `gen.evaluate` for every
  generator eval. `pad/` imports nothing from `probes/`. A probe's bootstrap
  keeps its own seed on purpose, because its number is cited.
