import sys; sys.argv += ["--smoke", "--eomt"]; sys.path.insert(0, "."); sys.path.insert(0, "probes")
import numpy as np, objects_bank as ob
rng = np.random.default_rng(1); R = []
for _ in range(400):
    x, lab = ob.composite(rng, 0)
    fg = lab > 0; ar = [(lab == k).sum() for k in range(1, lab.max() + 1)]
    big = [a for a in ar if a >= .02 * fg.sum()]
    H, W = lab.shape
    R.append((max(W, H) / min(W, H), len(big), min(big) * 640 * 640 / (H * W) / 256 if big else 0, max(W, H)))
R = np.array(R)
print("aspect >=1.05: %.2f  >=1.5: %.2f  >=3: %.2f" % tuple((R[:, 0] >= t).mean() for t in (1.05, 1.5, 3)))
print("pieces 1: %.2f  2-3: %.2f  4+: %.2f" % ((R[:, 1] == 1).mean(), ((R[:, 1] >= 2) & (R[:, 1] <= 3)).mean(), (R[:, 1] >= 4).mean()))
print("smallest <4 tok: %.2f  <16: %.2f  <64: %.2f" % tuple((R[:, 2] < t).mean() for t in (4, 16, 64)))
print("native max side pct", np.percentile(R[:, 3], [10, 25, 50, 75, 90]))
print("type of x", type(x), getattr(x, "shape", getattr(x, "size", None)))
