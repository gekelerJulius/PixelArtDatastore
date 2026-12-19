"""Run-length structure, held reals vs draws: share of horizontal runs of length 1..6+, and the share of even-length
runs starting on an even column (a half-kept 2x grid shows up as excess of both)."""
import json, sys
import numpy as np
from pad.gen import config, data
t = config.load("pad/gen/recipes/duo6.toml", config.Train)
hold = set(json.load(open(t.hold)))
held = [r[1][..., :3] for r in data.load(t.min_side, t.max_side, t.pref) if r[0] in hold][:128]
draws = [np.asarray(a)[..., :3] for a in np.load(f"{sys.argv[1]}/samples.npz", allow_pickle=True)["pal"]][:128]
def runs(a):
    L, S = [], []
    for img in (a, a.transpose(1, 0, 2)):
        ch = np.ones(img.shape[:2], bool); ch[:, 1:] = (img[:, 1:] != img[:, :-1]).any(-1)
        for row in ch:
            st = np.flatnonzero(row); ln = np.diff(np.append(st, len(row)))
            L.append(ln); S.append(st)
    return np.concatenate(L), np.concatenate(S)
for k, ims in (("held", held), ("draw", draws)):
    h = np.zeros(7); ev = []; edge = []
    for a in ims:
        L, S = runs(a)
        h += np.bincount(np.minimum(L, 6), minlength=7)
        m = (L % 2 == 0) & (L < 12)
        ev.append(((S[m] % 2) == 0).mean() if m.any() else np.nan)
        edge.append((L == 1).mean())
    h = h[1:] / h[1:].sum()
    print(k, "run len 1..6+:", " ".join(f"{v:.3f}" for v in h), f"| even runs on even start {np.nanmean(ev):.3f} | img p50 len1 {np.median(edge):.3f}")
