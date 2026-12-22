# Test 2 of the plan-resolution question (docs .../8-any-vs-raster/12-model-state-and-options.md): how much of a window's
# detail density (regions per inside pixel, 4 link kinds) can be read from its DINO plan alone? Ridge from the plan's
# mean/std pooled code vectors, fit on train windows, scored by held-out R^2, against a baseline of inside pixels and
# colours used. If the plan predicts density well, A has the information and fails to use it; if not, the plan lacks it.
# CPU: scratchpad/plan_density.sh (the mdm_diag env), N windows each for fit and test.
import os, sys
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

os.environ.setdefault("LINKS", "0")
sys.path[:0] = [".", "scratchpad", "probes/palette"]
import mdm_diag
from mdm import OUTT, PK, G

OFFS = [(0, 1), (1, 0), (1, 1), (1, -1)]


def density(m):
    ins = m != OUTT
    idx = np.arange(G * G).reshape(G, G)
    a, b = [], []
    for dy, dx in OFFS:
        ys, xs = np.mgrid[0:G - dy, max(0, -dx):G - max(0, dx)]
        same = (m[ys, xs] == m[ys + dy, xs + dx]) & ins[ys, xs] & ins[ys + dy, xs + dx]
        a.append(idx[ys, xs][same]); b.append(idx[ys + dy, xs + dx][same])
    a, b = np.concatenate(a), np.concatenate(b)
    _, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (G * G, G * G)), directed=False)
    return len(np.unique(lab[ins.ravel()])) / ins.sum()


def feats(batches, KC):
    X, B, y = [], [], []
    for m, pv, pl in batches:
        m, pl = m.cpu(), pl.cpu()
        for k in range(len(m)):
            mk = m[k].numpy()
            c = pl[k].flatten().numpy(); c = c[c != PK]
            v = KC[c]
            X.append(np.concatenate([v.mean(0), v.std(0)]))
            ins = mk != OUTT
            B.append([np.log(ins.sum()), len(np.unique(mk[ins]))])
            y.append(np.log(density(mk)))
    return np.array(X), np.array(B), np.array(y)


def r2(Xa, ya, Xb, yb, lam):
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
    A, Bm = (Xa - mu) / sd, (Xb - mu) / sd
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (ya - ya.mean()))
    p = Bm @ w + ya.mean()
    return 1 - ((yb - p) ** 2).sum() / ((yb - yb.mean()) ** 2).sum()


held, train, _ = mdm_diag.data()
KC = np.load(os.environ["PLAN_K"]).astype(np.float32)
Xa, Ba, ya = feats(train, KC)
Xb, Bb, yb = feats(held, KC)
np.savez('scratchpad/plan_density_feats.npz', Xa=Xa, Ba=Ba, ya=ya, Xb=Xb, Bb=Bb, yb=yb)  # reuse for other ridge grids
print(f"fit {len(ya)} windows, test {len(yb)}; log-density sd {yb.std():.3f}", flush=True)
for lam in (10, 100, 1000, 3000, 10000, 30000):
    print(f"lam {lam:5d}  size only {r2(Ba[:, :1], ya, Bb[:, :1], yb, lam):+.3f}  colours only {r2(Ba[:, 1:], ya, Bb[:, 1:], yb, lam):+.3f}  both {r2(Ba, ya, Bb, yb, lam):+.3f}   "
          f"plan {r2(Xa, ya, Xb, yb, lam):+.3f}   plan+size+colours {r2(np.hstack([Xa, Ba]), ya, np.hstack([Xb, Bb]), yb, lam):+.3f}", flush=True)
    continue
    print(f"lam {lam:5d}  baseline(size,colours) R2 {r2(Ba, ya, Bb, yb, lam):+.3f}   plan R2 {r2(Xa, ya, Xb, yb, lam):+.3f}   "
          f"both {r2(np.hstack([Xa, Ba]), ya, np.hstack([Xb, Bb]), yb, lam):+.3f}", flush=True)
