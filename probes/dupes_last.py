"""Entry 16's yardstick, asked instead of read off the stage logs (§ 14ce).

Per stage: how many pending rows `dupes.last()` sorts last, and how many
originals are still waiting. If the ordering works, a stage the pipeline is in
the middle of has no originals left while its suspects drain. Pending ids are
copied to a temp table first: nesting `dupes.last()` inside a stage's own
pending query ran past 15 minutes without finishing a single stage.

    env PYTHONPATH=. .venv/bin/python -u probes/dupes_last.py [--total]
"""
import time

from pad import db, dupes, pipeline
from pad.db import vec_table

d = db.connect()
for t, n in (("emb_image", 1152), ("emb_naflex", 1152), ("emb_text", 1024)):
    vec_table(d, t, n)
L = dupes.last()
if "--total" in __import__("sys").argv:     # the headline count, without the stages
    raise SystemExit(print("suspects {:,} of {:,} images".format(*d.execute(
        f"SELECT coalesce(sum({dupes.last('i.path')}), 0), count(*) FROM images i").fetchone())))
for name, _, sql, _ in pipeline.STAGES:
    t = time.time()
    d.execute("DROP TABLE IF EXISTS temp.p")
    first = d.execute(f"SELECT * FROM ({sql}) LIMIT 0").description[0][0]
    d.execute(f"CREATE TEMP TABLE p AS SELECT {first} AS id FROM ({sql})")
    sus, n = d.execute(f"SELECT coalesce(sum({L}), 0), count(*) FROM temp.p q"
                       " JOIN images i ON i.id = q.id").fetchone()
    print(f"{name:18} pending {n:>7}  suspects {sus:>7}  originals {n - sus:>7}"
          f"  ({time.time() - t:.1f}s)", flush=True)
