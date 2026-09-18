"""Standalone rate of each CPU-lane stage, with the pipeline stopped.

CLAUDE.md: "a slow stage is guilty until the scheduler is cleared". This runs
each runner's own chunk loop with nothing around it and prints rows/s plus what
that implies for the stage's current backlog.

    .venv/bin/python -m probes.lane_rates [seconds-per-stage]
"""
import sys
import time

from pad import pipeline
from pad.db import connect

SECS = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
ONLY = sys.argv[2:]

db = connect()
for name, lane, pending, run in pipeline.STAGES:
    if lane == pipeline.GPU or (ONLY and name not in ONLY):
        continue
    t0 = time.monotonic()
    sel = time.monotonic()
    n = 0
    first = None
    while time.monotonic() - t0 < SECS:
        c0 = time.monotonic()
        got = run(db, pipeline.CHUNK)
        if first is None:
            first = time.monotonic() - c0
        if not got:
            break
        n += got
    dt = time.monotonic() - t0
    rate = n / dt if dt else 0
    print(f"{name:10s} {n:7d} rows in {dt:6.1f}s  {rate:8.1f} rows/s"
          f"  first chunk {first:5.1f}s", flush=True)
