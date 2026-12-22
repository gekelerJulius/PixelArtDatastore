"""docs/measured/captioners.md § 14hv: re-merge the `merged` captions written with a gt-% label in the prompt."""
import sys, time
from pad import attrs, bench
from pad import db as dbmod
W = ("EXISTS (SELECT 1 FROM captions m JOIN captions g ON g.image_id = m.image_id AND g.model LIKE 'gt-%%'"
     " WHERE m.image_id = i.id AND m.model = 'merged' AND m.created_at > g.created_at)")
db = dbmod.connect()
if sys.argv[1:] == ["count"]:
    print(db.execute(f"SELECT count(*), count(*) FILTER (WHERE i.state='live' AND i.cap_wd_at IS NOT NULL) FROM images i WHERE {W.replace('%%','%')}").fetchone()[:])
    sys.exit()
ok = bad = 0
with bench.card() as smi:
    t0 = time.time()
    for id_, a, err in attrs.run(db, where=W.replace('%%', '%'), redo=True):
        ok += err is None; bad += err is not None
        if (ok + bad) % 100 == 0:
            print(f"{ok + bad} done, {bad} failed", flush=True)
    s = time.time() - t0
print(f"{ok} re-merged, {bad} failed, {(ok + bad) / s * 60:.0f} rows/min | card {smi.get('util', 0):.0f}% util, {smi.get('watts', 0):.0f}W")
