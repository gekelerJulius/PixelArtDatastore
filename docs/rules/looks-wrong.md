# Things that look wrong and are not

Read before "fixing" something odd in `features`, `db`, `images` or a stage's ORDER BY. The short form is in
[CLAUDE.md](../../CLAUDE.md).

* `pixel_scale` in `features.py` is exact; `detect_scale` in `clean.py` is
  tolerant, on purpose.
* `db.connect()` hands back sqlite3's surface (`?` placeholders, `r["path"]`,
  `r[0]`) over psycopg, which held several hundred call sites still. The SQL
  is Postgres.
* `images` holds rejected rows too. `state = 'live'` is not optional.
* Every stage runner's first `ORDER BY` key is `dupes.last()`. It looks like a
  no-op on a caught-up corpus; it keeps suspected duplicates behind originals,
  and as a WHERE it would strand them. `tests/test_pipeline.py` enforces it.
* `emb_image` is SigLIP2's table; the name predates the registry. Changing the
  `siglip2` repo silently invalidates every stored vector, so bench a
  challenger under a new name.
* The GPU stages all require `clean_path IS NOT NULL`, which stops an image
  being embedded from its JPEG-damaged original while lanes run concurrently.
