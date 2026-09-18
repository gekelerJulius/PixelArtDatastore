"""Where a `clean` row's CPU goes, in one process (no pool).

`pad clean` is the pipeline's binding stage (41.9 rows/s on 14 workers,
2026-09-18), so its per-image cost decides whether the scrape can be kept up
with at all. This runs restore() over N pending rows under cProfile and prints
the cumulative time of the phases, plus the lossy/noop split.

    PYTHONPATH=. .venv/bin/python -m probes.clean_cost [n]
"""
import cProfile
import pstats
import sys
import time

from pad import clean
from pad.db import connect

n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
rows = connect().execute(
    "SELECT id, path FROM images WHERE clean_path IS NULL LIMIT ?", (n,)).fetchall()

kinds = {"noop": 0, "lossy": 0, "scaled": 0, "err": 0}
t0 = time.monotonic()
pr = cProfile.Profile()
pr.enable()
for r in rows:
    try:
        _img, info = clean.restore(r["path"])
    except Exception:
        kinds["err"] += 1
        continue
    kinds["noop" if info["noop"] else ("lossy" if info["was_lossy"] else "scaled")] += 1
pr.disable()
dt = time.monotonic() - t0
print(f"{len(rows)} rows, {dt:.1f}s, {dt / len(rows) * 1000:.0f} ms/row (1 core)", kinds)
pstats.Stats(pr).sort_stats("cumulative").print_stats(18)

# ...and the same rows through the worker job itself, which additionally writes
# the derived file. The pool's wall cost per row was 5x restore()'s CPU
# (2026-09-18), so the difference is the encode and the write.
import os
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    jobs = [(r["id"], r["path"], os.path.join(tmp, str(r["id"]))) for r in rows]
    t0 = time.monotonic()
    pr = cProfile.Profile(); pr.enable()
    wrote = sum(1 for _ in map(clean._restore_to, jobs))
    pr.disable()
    dt = time.monotonic() - t0
    print(f"\n_restore_to: {len(jobs)} rows, {dt:.1f}s, {dt / len(jobs) * 1000:.0f} ms/row")
    pstats.Stats(pr).sort_stats("tottime").print_stats(12)
