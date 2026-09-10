"""An embedder challenger's gate: the difference in top-1, and its bound.

`pad bench embed` prints cat@1 per model, and on the 154-sprite asset set two
encoders three images apart look different when they are not. Same rule as
probes/capgate.py, one slot up: resample *items*, because both encoders are
scored on the same sprites.

The concatenation is scored the same way, since that is the shape that has
twice looked like a free win (siglip2+naflex was better on one set and worse
on the other, § 2b) - a stack that costs a second full-corpus pass has to
clear the incumbent by more than the interval to be worth booking.

  probes/embgate.py siglip2 wemm --set ~/Projects/TheKnownWorld/assets
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pad import bench, db as padb, embed

REF = sys.argv[1] if len(sys.argv) > 1 else "siglip2"
NAMES = (sys.argv[2] if len(sys.argv) > 2 else "wemm").split(",")
N = int(sys.argv[sys.argv.index("-n") + 1]) if "-n" in sys.argv else bench.EVAL_N
SET = sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "pixelgpt"

d = padb.connect()
_, paths, _, _, cat = bench.evalset(d, N, source=SET)
vs = {m: embed.images(paths, model_name=m) for m in [REF] + NAMES}


def paired(a, b, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(a), size=(n, len(a)))
    dif = (a - b)[idx].mean(1)
    return float((a - b).mean()), tuple(np.percentile(dif, [2.5, 97.5]))


ref = bench.retrieval_hits(vs[REF], cat)[0]
print(f"{len(paths)} items from '{SET}', cat@1 paired over items")
print(f"{'model':20}{'cat@1':>8}{'d vs ' + REF:>14}{'95% CI':>20}")
print(f"{REF:20}{ref.mean():8.3f}")
for m in NAMES + ["+".join([REF] + NAMES)]:
    if "+" in m:
        # unit vectors scaled by 1/sqrt(n), so the stack's cosine is the plain
        # mean of the models' - the same stacking `pad bench embed` reports.
        parts = m.split("+")
        v = np.hstack([vs[p] for p in parts]) / np.sqrt(len(parts))
    else:
        v = vs[m]
    h = bench.retrieval_hits(v, cat)[0]
    dif, (lo, hi) = paired(h, ref)
    print(f"{m:20}{h.mean():8.3f}{dif:+14.3f}     [{lo:+.3f}, {hi:+.3f}]")
