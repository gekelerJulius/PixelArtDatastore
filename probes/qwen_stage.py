"""docs/measured/captioners.md § 14hv: the caption-qwen3-vl stage's pending count, plan and standalone rate."""
import sys, time
from pad import bench, pipeline, pg
from pad import db as dbmod
db = dbmod.connect()
st = {s[0]: s for s in pipeline.STAGES}["caption-qwen3-vl"]
print("version", db.execute("SELECT version_num FROM alembic_version").fetchone()[0],
      "| index valid", db.execute("SELECT indisvalid, pg_size_pretty(pg_relation_size(indexrelid)) FROM pg_index"
                                  " WHERE indexrelid = 'idx_pend_caption_qwen3_vl_gate2_sc'::regclass").fetchone()[:])
t = time.time(); n = db.execute(f"SELECT count(*) FROM ({st[2]}) q").fetchone()[0]
print(f"pending {n:,} ({time.time() - t:.1f}s to count)")
from pad import dupes
sql = dupes.first("SELECT id FROM images i", f"({pg.pending('caption-qwen3-vl')} AND {pipeline.GATE})", 256, order=pipeline.BY_SCENE)
for r in db.execute("EXPLAIN (ANALYZE, BUFFERS) " + sql).fetchall():
    if any(k in r[0] for k in ("Scan", "Sort", "Execution")):
        print(" ", r[0].strip()[:150])
db.rollback()
if sys.argv[1:] == ["run"]:
    with bench.card() as smi:
        t = time.time(); got = sum(st[3](db, 256) for _ in range(3)); s = time.time() - t
    print(f"{got} rows in {s:.0f}s = {got / s * 60:.0f} img/min | card {smi.get('util', 0):.0f}% util, {smi.get('watts', 0):.0f}W"
          f" | {n:,} pending = {n / (got / s) / 86400:.1f} days")
