## 133. Four documents describe a store that has moved

* **Status quo** — (1) `TODO.md`'s "Where this stands" is dated 2026-10-05:
  it says the reject tier "only skips the captioners", which 2026-10-07
  reversed (`tier` gates nothing), and quotes 7,866,274 live against
  8,925,027. (2) `README.md`'s stage diagram still lists `embed-text`,
  retired 2026-10-05. (3) `pyproject.toml` describes "one SQLite store" and
  depends on `sqlite-vec`, which only comments mention. (4)
  `docs/generation/data-selection.md`'s query sketch reads `i.caption`,
  `i.style`, `i.perspective`, `i.group_id` and a `stats` table with a
  `notpix` cutoff - none of which is the schema - and it is the one a
  generator's first loader would be copied from. `docs/dataset.md`'s scale
  section is dated 2026-10-02 and is fine as a dated count.
* **Improvement** — fix the four in place; rewrite the sketch against
  `image_facets`, `captions`, `membership` and `pg.gate_sql()` and run it.
  Yardstick: the sketch executes as written and `EXPLAIN` shows no
  sequential scan of `images`; `uv sync` and the offline suite pass without
  `sqlite-vec`; no `embed-text` outside "stages that left the list".
* **Code ready** — n/a, prose and one dependency line.
* **Time** — an hour.
