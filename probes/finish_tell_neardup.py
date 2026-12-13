"""Draws vs held reals: global colours, near-duplicate colour pairs (RGB L2 < d), and local colours per 64px crop."""
import json, sys
import numpy as np
from scipy.spatial.distance import pdist
from pad.gen import config, data
t = config.load("pad/gen/recipes/duo6.toml", config.Train)
hold = set(json.load(open(t.hold)))
held = [r[1][..., :3] for r in data.load(t.min_side, t.max_side, t.pref) if r[0] in hold][:128]
draws = [np.asarray(a)[..., :3] for a in np.load(f"{sys.argv[1]}/samples.npz", allow_pickle=True)["pal"]][:128]
def m(a):
    cols, cnt = np.unique(a.reshape(-1, 3), axis=0, return_counts=True)
    d = pdist(cols.astype(float)) if len(cols) > 1 else np.zeros(1)
    loc = [len(np.unique(a[y:y+64, x:x+64].reshape(-1, 3), axis=0)) for y in range(0, a.shape[0]-63, 64) for x in range(0, a.shape[1]-63, 64)] or [len(cols)]
    rare = (cnt / cnt.sum() < 0.001).mean()
    return len(cols), (d < 12).sum() / len(cols), (d < 24).sum() / len(cols), np.mean(loc), rare
for k, ims in (("held", held), ("draw", draws)):
    M = np.array([m(a) for a in ims])
    print(f"{k}: ncol p50 {np.median(M[:,0]):.0f}  near<12 /col {M[:,1].mean():.2f}  near<24 /col {M[:,2].mean():.2f}  local64 {M[:,3].mean():.1f} (p50 {np.median(M[:,3]):.1f})  rare<0.1% {M[:,4].mean():.2f}")
