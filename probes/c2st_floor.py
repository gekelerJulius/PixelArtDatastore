"""Real-vs-real floor for the matched bench: 64 other gated reals, each the
nearest canvas size to one bench real, scored by both critics as if fakes
(docs/measured/pixels-and-sheets.md § 14jx). Writes scratchpad/realctl/, or
$BENCH/realctl/ for probes/bench256.py's 256."""
import json
import os
import pickle
import random

import numpy as np

from pad import db, dupes

with open("scratchpad/iris_caption/data.pkl", "rb") as fh:
    d = pickle.load(fh)
BENCH = os.environ.get("BENCH")
OUT = f"{BENCH}/realctl" if BENCH else "scratchpad/realctl"
os.makedirs(OUT, exist_ok=True)
with open(f"{BENCH or 'scratchpad/matched'}/real_ids.json") as fh:
    want = json.load(fh)
by = {r[0]: r for r in d}
pool = [r for r in d if r[0] not in set(want)]
random.Random(1).shuffle(pool)
used, ctl = set(), []
for i in want:
    h, w = by[i][1].shape[:2]
    j = min((k for k in range(len(pool)) if k not in used), key=lambda k: abs(pool[k][1].shape[0] - h) + abs(pool[k][1].shape[1] - w))
    used.add(j); ctl.append(pool[j])
ids = [r[0] for r in ctl]
np.savez(f"{OUT}/samples.npz", ctl=np.array([r[1] for r in ctl] + [None], dtype=object)[:-1])
got, V = dupes.vectors(db.connect(), device="cpu", where=f"image_id IN ({','.join(map(str, ids))})")
np.savez(f"{OUT}/vecs.npz", ctl=V.float().numpy())
print(len(ids), len(got))
