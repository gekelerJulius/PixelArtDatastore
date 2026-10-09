"""`caption.run` for wd-tagger with the main thread's time off the card split
out: the pending select, the write, and the wait for the first row
(docs/measured/throughput.md § 14hq). Does the stage's real work.

    systemctl --user stop pad-pipeline.scope
    .venv/bin/python -m probes.wd_run 2 some-label     # 2 calls of 2,048 rows
"""
import subprocess, sys, threading, time
from pad import caption, pg, pipeline, ingest
from pad.db import connect
db = connect()
W = pg.pending("caption-wd-tagger") + " AND " + pipeline.GATE
T = {}
def timed(mod, name):
    f = getattr(mod, name)
    def g(*a, **k):
        t = time.monotonic()
        try: return f(*a, **k)
        finally: T[name] = T.get(name, 0) + time.monotonic() - t
    setattr(mod, name, g)
for m, n in ((caption, "_write"), (caption, "prompt_for"), (ingest, "unusable")): timed(m, n)
def smi():
    return [float(x) for x in subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw",
        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split(",")]
def go(n):
    t = time.monotonic(); k = 0
    for _ in caption.run(db, "wd-tagger", limit=n, where=W, order=pipeline.BY_PIXEL + ", i.id"):
        if not k: T["first row"] = T.get("first row", 0) + time.monotonic() - t
        k += 1
    return k
class DB:
    def __getattr__(self, a): return getattr(db0, a)
    def execute(self, q, *a):
        t = time.monotonic()
        try: return db0.execute(q, *a)
        finally:
            if "image_side" in q: T["select"] = T.get("select", 0) + time.monotonic() - t
db0, db = db, DB()
go(32); T.clear()
g, stop = [], threading.Event()
threading.Thread(target=lambda: [g.append(smi()) for _ in iter(lambda: stop.wait(1), True)], daemon=True).start()
t0 = time.monotonic(); got = 0
for _ in range(int(sys.argv[1])):
    got += go(2048)
dt = time.monotonic() - t0; stop.set()
print(f"wd-tagger run {sys.argv[2:]} | {got} rows {got/dt:6.1f}/s | gpu {sum(x[0] for x in g)/len(g):3.0f}% {sum(x[1] for x in g)/len(g):3.0f}W | "
      + " ".join(f"{k} {v:.1f}s" for k, v in T.items()) + f" of {dt:.1f}s", flush=True)
