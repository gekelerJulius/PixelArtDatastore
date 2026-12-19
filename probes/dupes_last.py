"""Entry 16's yardstick, asked instead of read off the stage logs (§ 14ce).

Per stage: how many pending rows `dupes.last()` sorts last, and how many
originals are still waiting. If the ordering works, a stage the pipeline is in
the middle of has no originals left while its suspects drain. Part 1 of the
entry is the cross-stage half: an original pending in a lower stage of a lane
while a stage above it in the same lane has nothing but suspects left - the
`lane` column of the output says which stages can block which.

Each count is one aggregate over a stage's pending statement; read-only, so
the pipeline can stay up.

    env PYTHONPATH=. .venv/bin/python -u probes/dupes_last.py [--total]
"""
import sys
import time

from pad import db, dupes, pipeline

d = db.connect()
L = dupes.last()
if "--total" in sys.argv:     # the headline count, without the stages
    raise SystemExit(print("suspects {:,} of {:,} live images".format(*d.execute(
        f"SELECT count(*) FILTER (WHERE {L}), count(*) FROM images i"
        " WHERE i.state = 'live'").fetchone())))
for name, lane, sql, _ in pipeline.STAGES:
    t = time.time()
    n, sus = d.execute(f"SELECT count(*), count(*) FILTER (WHERE {L})"
                       f" FROM ({sql}) q JOIN images i ON i.id = q.id").fetchone()
    print(f"{name:18} {lane:8} pending {n:>8}  suspects {sus:>8}"
          f"  originals {n - sus:>8}  ({time.time() - t:.1f}s)", flush=True)
