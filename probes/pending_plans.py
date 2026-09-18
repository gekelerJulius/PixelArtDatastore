"""What each stage's pending query costs, and the plan sqlite picks for it.

The table in docs/measured/bookkeeping.md § 14dw. A stage that pends on a NULL
column of `images` has a partial index and answers instantly; one that pends on
an anti-join against a side table scans the whole done prefix of the corpus, so
this is the number to re-read after an ingest burst - and the yardstick for
TODO entry 73 - and the successor probe is `probes/pending_plans_pg.py`.

    PYTHONPATH=. .venv/bin/python -m probes.pending_plans
"""
import time

from pad import pipeline
from pad.db import connect

db = connect()
for name, lane, pending, _run in pipeline.STAGES:
    print(f"=== {name} ({lane})")
    for r in db.execute("EXPLAIN QUERY PLAN " + pending):
        print("   ", r[-1])
    t = time.monotonic()
    db.execute(f"SELECT count(*) FROM ({pending} LIMIT 64)").fetchone()
    print(f"    probe@64: {time.monotonic() - t:.2f}s", flush=True)
