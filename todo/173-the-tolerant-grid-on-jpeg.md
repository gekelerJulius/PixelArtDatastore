# 173. Re-clean the live JPEGs whose grid the lattice test changes

* **Status quo** - `clean._detect` asks the luma lattice test of every k and
  phase before any flatness test since 2026-10-22 (docs/measured/pixels-and-sheets.md
  § 14jz). That fixes both faults this entry was opened for: the (0, 0) search
  that read a smooth photo's flatness as a grid (9 of 30 by eye, a cat photo
  at k 32), and the 4:2:0 miss (80 of 80 synthetic upscales now share 1.00).
  Arrivals get it. The stored rows were cleaned by the old detector, and on
  the first 120,000 of 143,577 live JPEGs (scan stopped there on the owner's
  word, 2026-10-22) **54,930 change k**: 46,645 k > 1 -> 1, 4,593 1 -> k > 1,
  3,472 to another k. The ids are in `logs/jpeg_grid_ids.txt` (`id was k`).
* **Improvement** - every live JPEG stored on the grid today's `_detect`
  gives it. Yardstick: § 14jz's eyeball arms already passed (0 integer grids
  lost of 29, [0, 0.119]; 28 of 28 gains faithful); on this pass, `pad clean`'s
  "cleaned N, M rewritten, F failed" with F ~ 0, and 40 re-cleaned rows by
  eye.
* **Code ready** - yes. Finish the scan (it resumes after the file's last
  id, ~24k rows, ~35 min on 12 cores):
  `./gpu-job.sh jpeg-phase taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/jpeg_phase.py`;
  then re-clean only those ids:
  `./gpu-job.sh jpeg-redo taskset -c 8-19 env -u PYTHONPATH .venv/bin/python -m pad clean --redo --ids
  logs/jpeg_grid_ids.txt`;
  then replace § 14jz's `RESULT-PENDING` with the scan's final lines (and the
  3 unreadable of the first part, which a resumed run cannot see) and the
  redo's counts.
* **Time** - ~35 min of CPU for the scan, a few hours of CPU for ~65k
  re-cleans. Then card the redo hands on: every re-cleaned row loses its
  vector, stats, align rows and its reject/medium scores (`clean.run`), so
  ~65k rows are re-embedded and re-scored by the gpu and vec lanes.

Not covered: a row whose k is unchanged but whose phase moved; lossy WebP,
which the scan does not read; and the captions - a rewrite keeps them, so a
caption written off a false 36 px thumbnail outlives it. Whether that costs
anything is entry 172's ruler asked of these rows, not assumed.
