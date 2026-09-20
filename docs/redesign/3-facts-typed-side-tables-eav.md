# 3. Facts: typed side tables, not EAV


Today "what is true about this image" lives in four shapes (entry 41): paused
columns on `images`, wide `stats`, tall `attributes`, tall `image_probes`.
Entry 41 proposed collapsing all of it into one EAV table. That was the right
diagnosis and, on reflection, the wrong cure — an untyped
`(image_id, attr, value TEXT)` makes every read a pivot and every number a
cast, and CLAUDE.md is explicit that `stats`' twelve axes must stay one vector
because the robust z-scores read them together.

So: **three typed tables, by what the fact *is*, not by who wrote it.**

* `image_stats` — the measurement vector. Stays wide and typed, as today. One
  row per image, `REAL` columns. This is the one shape that was already right.
* `image_facts` — categorical claims: `(image_id, attr, value, conf, source, at)`
  where `source` distinguishes `'human'` | `'probe:siglip2'` | `'attrs'` |
  `'wd-tagger'`. Absorbs `attributes`, `image_probes` and the paused columns.
  A declined answer stays an absent row, as `image_probes` already
  decided. **This is the tall table, and it is tall because these facts really
  are (image, attr, source) triples** — a human answer and a probe's answer to
  the same question have to coexist and be scored against each other, which is
  exactly what a column cannot express.
* `captions` — unchanged in shape, `(image_id, model, text)`. Already correct.
* `image_tags` — `(image_id, tag, source, at)`. wd-tagger's tags stop being a
  comma list inside a caption row, which is what makes `/label`'s draw able to
  `GROUP BY` them at all.

**Tags were meant to live in `image_facts` and cannot** (2026-09-18, found by
the ETL's first real run). They collide on its `(image_id, attr, source)` key:
a fact is *one* value per triple and a tag set is 19.1 of them. Measured on the
store, that is **14,216,670 tag rows over 746,155 images, against 10,401,000
actual facts** — more than every other fact combined, each carrying an
always-NULL `conf`. Widening the key to include `value` would admit them, but
then a re-run of a single-valued fact like `suspects:tier` inserts a second row
instead of replacing the first, so every writer in every GPU stage would have
to `DELETE` before `INSERT` or silently accumulate contradictory answers. One
narrow table instead, and `image_facts` keeps the upsert its 10.4M rows want.
