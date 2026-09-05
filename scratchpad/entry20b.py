"""Entry 20, with a bound. The first pass ran four chunks of each arm back to
back and got 4.0s +- 4.4 - a difference inside its own spread, and the two arms
were also confounded with time (the unload arm ran first, cold).  Interleaved
A/B/A/B, six pairs, paired difference, so the drift cancels within each pair.

Loads are counted from a byte offset rather than `grep -c` over the whole file:
llama-server.log rotates, and the first pass reported -13 loads because of it.
"""
import os, time
import numpy as np
from pad import db as padb, attrs

LOG = "/home/juli/Projects/locag/logs/llama-server.log"
N, PAIRS = 64, 6

def loads_since(off):
    with open(LOG, "rb") as f:
        f.seek(min(off, os.path.getsize(LOG)))
        return f.read().count(b"load_model: loading model"), os.path.getsize(LOG)

d = padb.connect()
pairs, ld = [], []
_, off = loads_since(0)
for p in range(PAIRS):
    t = []
    for unload in (True, False):
        t0 = time.time()
        done = sum(1 for _ in attrs.run(d, limit=N, unload_after=unload))
        t.append(time.time() - t0)
        n, off = loads_since(off)
        ld.append((unload, n))
        print(f"  pair {p} unload={unload}: {done} rows in {t[-1]:.1f}s, "
              f"{n} loads", flush=True)
    pairs.append(t[0] - t[1])

dif = np.array(pairs)
se = dif.std(ddof=1) / np.sqrt(len(dif))
lo, hi = dif.mean() - 1.96 * se, dif.mean() + 1.96 * se
chunk = 256 * 0.92                     # the scheduler's chunk at the measured rate
print(f"\npaired difference {dif.mean():+.2f}s per chunk  [{lo:+.2f}, {hi:+.2f}]"
      f"  (n={len(dif)} pairs)")
print(f"loads: unload arm {sum(n for u, n in ld if u)}, "
      f"kept arm {sum(n for u, n in ld if not u)}")
print(f"as a fraction of a 256-row chunk ({chunk:.0f}s): "
      f"{dif.mean()/chunk*100:.2f}%  [{lo/chunk*100:.2f}, {hi/chunk*100:.2f}]")
