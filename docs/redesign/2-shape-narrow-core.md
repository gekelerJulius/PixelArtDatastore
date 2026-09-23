# 2. Shape: a narrow core


`images` becomes the hot columns only — everything fixed-width, everything
that a filter or a sort or a pending predicate names:

    id, path, sha256, source, state, added_at,
    width, height, pixel_scale, n_colors, has_alpha, alpha_ratio,
    format, bytes, phash, dhash, n_frames, sheet,
    clean_path, native_w, native_h, true_colors, was_lossy,
    pix_sha, shape_sha

That is ~25 narrow columns instead of 42 wide ones. Out of the core and into
typed side tables:

* `palette`, `true_palette`, `meta`, `artist_text` — wide TEXT/JSON, read only
  on a detail page. `meta` becomes **JSONB**, so `json_extract(meta,'$.sheet_of')`
  and its hand-built index become a GIN index and a real operator.
* the ten paused `attrs` facet columns (`style`, `medium`, `perspective`,
  `time_of_day`, `setting`, `mood`, `objects`, `characters`, `items`,
  `scenery`) — the facet half of `attrs` has been paused since § 12d and these
  are dead weight in every scan of the table. They do not come back in any
  form: § 8 deletes that half, and the 1,991 rows it had answered land in
  `image_facts` with `source='attrs'`.

The win is arithmetic: a narrow core over 6.6M rows is well under a gigabyte,
and Postgres will hold it in `shared_buffers`. Combined with index-only scans
this is where the viewer's 3.8-45s numbers go to die.
