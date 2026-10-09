## 131. `content_tags` reads a table nothing writes

* **Status quo** — the view's `kind = 'tag'` branch is `SELECT ... FROM
  image_tags` (`pad/pg.py`), and no stage has written `image_tags` since
  2026-09-15: it covers 746,146 images and its highest id is 3,210,238.
  `captions` holds a `wd-tagger` row for 3,372,925 live images (2026-10-09),
  so a tag query through the documented path silently misses about four in
  five tagged images, and every image scraped in the last three weeks.
  `docs/dataset.md` says the table is stale and the view still reads it.
* **Improvement** — one source of truth for a wd tag. Either `caption`'s
  wd-tagger writer upserts `image_tags` in the same statement as the caption
  (plus one backfill from the comma lists), or the table is dropped and the
  view unnests `captions`. The first keeps `idx_tag`; price the second with
  `EXPLAIN` before choosing, because an unnest over 3.4M rows per query is the
  sequential scan the redesign's yardsticks forbid. Yardstick: distinct
  images under `kind = 'tag'` equals live `wd-tagger` caption rows with a
  non-empty list, and `WHERE tag = 'robot'` plans with no scan of `captions`
  or `images`. A writer that retires a caption (`retire-captions`) takes its
  tags with it.
* **Code ready** — no. The backfill is one INSERT ... SELECT with
  `string_to_array`.
* **Time** — ~1.5h with the migration. No card.
