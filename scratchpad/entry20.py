"""Entry 20: does the end-of-chunk unload cost a reload, and how much?

A/B on real pending `attrs` rows with the pipeline stopped, because the
scheduler will not reach `attrs` for ~3h (artist-focus is cheaper and has
370k rows) and the unload only ever lived in `attrs.run`.  Chunks of 64 rather
than the scheduler's 256: the reload is a fixed per-chunk cost, so a small
chunk measures it in a quarter of the card time and the 256-row fraction is
then arithmetic.
"""
import re, subprocess, sys, time
from pad import db as padb, attrs

LOG = "/home/juli/Projects/locag/logs/llama-server.log"
N, CHUNKS = 64, 4

def loads():
    return int(subprocess.run(["grep", "-c", "load_model: loading model", LOG],
                              capture_output=True, text=True).stdout or 0)

d = padb.connect()
out = {}
for unload in (True, False):
    times, l0 = [], loads()
    for c in range(CHUNKS):
        t = time.time()
        done = sum(1 for _ in attrs.run(d, limit=N, unload_after=unload))
        times.append(time.time() - t)
        print(f"  unload={unload} chunk {c}: {done} rows in {times[-1]:.1f}s",
              flush=True)
    out[unload] = (times, loads() - l0)

for unload, (times, n) in out.items():
    per = sum(times) / len(times)
    print(f"unload={unload}: {per:.1f}s/chunk mean, {min(times):.1f}-{max(times):.1f}, "
          f"{n} model loads, {per/N:.3f}s/row")
a, b = out[True], out[False]
gap = sum(a[0])/len(a[0]) - sum(b[0])/len(b[0])
print(f"\nreload costs {gap:.1f}s per chunk ({a[1]-b[1]} extra loads over {CHUNKS})")
print(f"at the scheduler's 256-row chunk that is {gap/(256*0.96)*100:.1f}% of the stage")
