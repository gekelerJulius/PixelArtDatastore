# TODO 196's gate (2026-11-12): does a flow over palette colours, snapped to the palette at the end, invent in-between
# tones? MSE predicts the mean of the plausible colours, so a cell torn between two can snap to a third palette
# colour between them. Per 128 crop: the share of pixel triples along a row or column, all three colours distinct,
# whose middle's Oklab L lies strictly between its neighbours'. Shading ramps put such triples in real pixel art too,
# so only an excess over the reals counts. Per-image means, bootstrap 95% over images.
#   python probes/inbetween.py   (CPU, seconds)
import json, pickle, sys
import numpy as np
import torch
sys.path[:0] = [".", "scratchpad"]
import g2_index as G
from pad.gen.colour import oklab

G.CROP = 128


def rate(a):
    a = np.ascontiguousarray(a[..., :3])
    key = (a.astype(np.int64) * [65536, 256, 1]).sum(-1)
    L = oklab(torch.from_numpy(a).float() / 127.5 - 1)[..., 0].numpy()
    out = []
    for k, l in ((key, L), (key.T, L.T)):
        p, m, n = k[:, :-2], k[:, 1:-1], k[:, 2:]
        lp, lm, ln = l[:, :-2], l[:, 1:-1], l[:, 2:]
        d = (p != m) & (m != n) & (p != n)
        out.append(d & (lm > np.minimum(lp, ln)) & (lm < np.maximum(lp, ln)))
    return float(np.mean([o.mean() for o in out]))


def boot(v, rng=np.random.default_rng(0)):
    v = np.asarray(v)
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
    return v.mean(), *np.percentile(b, [2.5, 97.5])


want = json.load(open(G.BENCH_IDS))
data = {r[0]: r[1] for r in pickle.load(open("scratchpad/scene128/data.pkl", "rb"))}
arms = {"real": [G.centre(data[i]) for i in want]}
for run in ("g10b", "g10c", "g10f"):
    for k, v in pickle.load(open(f"scratchpad/{run}/bench.pkl", "rb")).items():
        arms[f"{run.upper()} cfg {k}"] = v
arms["Iris (no G10)"] = [G.centre(a) for a in np.load("scratchpad/iris_palsample/s128_gen33_25h_retr_c3s6/samples.npz",
                                                          allow_pickle=True)["pal"]]
for name, ims in arms.items():
    m, lo, hi = boot([rate(a) for a in ims])
    print(f"{name:16s} in-between {m:.4f} [{lo:.4f}, {hi:.4f}]  n {len(ims)}", flush=True)

# the excess over the reals, bootstrapped over the 128 bench rows (draw j is drawn from real j's caption)
r = {n: np.array([rate(a) for a in ims]) for n, ims in arms.items()}
rng = np.random.default_rng(1)
for name in list(arms)[1:]:
    d = r[name] - r["real"]
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    print(f"{name:16s} excess {d.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}] "
          f"= {d.mean() / r['real'].mean():+.0%} of the reals' rate", flush=True)
