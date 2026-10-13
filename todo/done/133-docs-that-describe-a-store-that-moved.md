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

**Done 2026-10-13.** All four fixed in place; the sketch is
`probes/anneal_sketch.py` and its numbers are in `data-selection.md`. One
line of the yardstick was not met on purpose: `sqlite-vec` stays, because the
premise that only comments mention it was wrong - `probes/medium_gate.py`,
`medium_features.py` and `medium_kinds.py` import it to read the retired
SQLite file (now a symlink to cold storage), and § 4f cites their numbers.
The dependency line says so.
