"""How many rows/s `clean`'s worker pool delivers at W workers.

One core does ~27 rows/s (probes/clean_cost.py, 2026-09-18) and the 14-worker
pool delivered 41.9 (probes/lane_rates.py), so the pool is worth 1.55x and not
14x. This measures the curve directly: the same rows, no db writes, a fresh
process per W.

    PYTHONPATH=. .venv/bin/python -m probes.clean_scaling <W> [n]
"""
import os
import sys
import tempfile
import time

W = sys.argv[1]
os.environ["PAD_CLEAN_WORKERS"] = W
n = int(sys.argv[2]) if len(sys.argv) > 2 else 400

from pad import clean, dupes, util          # noqa: E402  (after the env var)
from pad.db import connect

rows = connect().execute(
    "SELECT id, path FROM images WHERE clean_path IS NULL"
    f" ORDER BY {dupes.last('images.path')} LIMIT ?", (n,)).fetchall()
with tempfile.TemporaryDirectory() as tmp:
    jobs = [(r["id"], r["path"], os.path.join(tmp, str(r["id"]))) for r in rows]
    list(util.imap(clean._restore_to, jobs[:8]))      # warm the pool
    t0 = time.monotonic()
    got = sum(1 for _ in util.imap(clean._restore_to, jobs))
    dt = time.monotonic() - t0
print(f"workers={util.WORKERS:3d}  {got} rows in {dt:5.1f}s  {got/dt:6.1f} rows/s"
      f"  {dt/got*1000:5.0f} ms/row wall", flush=True)
