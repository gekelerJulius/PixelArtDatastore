"""What each stage's pending query costs on Postgres, and the plan it picks.

The successor to probes/pending_plans.py and the yardstick docs/redesign.md § 5
is judged on: **every probe under 0.1s, and no sequential scan of `images` in
any plan**. Both halves matter - a 0.05s scan today is a 5s scan at 60M rows,
so the plan is the durable half of the measurement and the clock is the one
that gets quoted.

    PYTHONPATH=. .venv/bin/python -m probes.pending_plans_pg
"""
import time

import sqlalchemy as sa

from pad import pg

# the live constants, not a copy: pending()'s gate is (medium.GATE, suspects.PASS)
# and a stale literal here measures a predicate the pipeline does not run.
from pad import medium, suspects

GATE = (medium.GATE, suspects.PASS)

bad = []
with pg.engine().connect() as c:
    for stage in pg.PENDING:
        where = pg.pending(stage, gate=GATE)
        sql = f"SELECT id FROM images WHERE {where} LIMIT 64"
        plan = "\n".join(r[0] for r in c.execute(
            sa.text("EXPLAIN (ANALYZE, BUFFERS) " + sql)))
        t = time.monotonic()
        n = len(c.execute(sa.text(sql)).fetchall())
        dt = time.monotonic() - t
        scan = "Seq Scan on images" in plan
        flag = "  SEQ SCAN" if scan else ("  SLOW" if dt > 0.1 else "")
        print(f"{stage:20} {dt * 1000:7.1f}ms  {n:3} rows{flag}")
        if scan or dt > 0.1:
            bad.append(stage)
            print("\n".join("    " + l for l in plan.splitlines()[:6]))
print(f"\n{len(pg.PENDING) - len(bad)}/{len(pg.PENDING)} within the yardstick")
