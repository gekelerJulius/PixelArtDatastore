"""How much line information would a per-cell contour channel add to A's plan, and could a prior learn it?

On held-out s64b windows (real data only, CPU): for every inside 4x4 plan cell, a contour class c =
(boundary-share bin 0..3) x (holds a 1-px stroke pixel). Report H(c), H(c | the cell's DINO plan code), and
H(c | code + its 4 neighbours' codes) as held-out cross-entropy (fit on half the windows, read on the other),
in bits a cell and bits a window, beside A's 1,419 bits a window (idea-survey 08, T1) and the prior's 280 plan bits.
usage: python -m probes.palette.contour_info [n_windows]  (run from the repo root; 943 held windows exist)"""
import sys

import numpy as np
import torch

from pad.gen.edgecol import data as D, nets as N

torch.set_num_threads(4)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
root = "scratchpad/s64b"
maps, (held, _) = D.Maps(root), D.split(root)
idx = np.sort(np.random.default_rng(1).choice(held, min(n, len(held)), replace=False))
PV = np.load(f"{root}/pals.npy", mmap_mode="r")
plan = D.Planner("scratchpad/plan_k1024_s64.npy", "cpu")
rng = np.random.default_rng(2)

feats, ys, wins, strokes = [], [], [], []
for s in range(0, len(idx), 32):
    ii = idx[s:s + 32]
    tk, ins, _ = D.canvas([maps[i] for i in ii], rng)
    pv = torch.from_numpy(np.stack([PV[i][..., 1:] for i in ii]).astype(np.float32))
    codes = plan(torch.from_numpy(tk), torch.from_numpy(ins), pv).numpy()          # (b, 16, 16), 1024 = outside
    for j in range(len(ii)):
        a, m = tk[j], ins[j]
        h = np.zeros_like(m); v = np.zeros_like(m)
        h[:, 1:] = (a[:, 1:] != a[:, :-1]) & m[:, 1:] & m[:, :-1]                    # cut to the left
        v[1:, :] = (a[1:, :] != a[:-1, :]) & m[1:, :] & m[:-1, :]                    # cut above
        thin = np.zeros_like(m)                                                       # differs from both sides on an axis
        thin[:, 1:-1] |= (a[:, 1:-1] != a[:, :-2]) & (a[:, 1:-1] != a[:, 2:]) & m[:, :-2] & m[:, 2:]
        thin[1:-1, :] |= (a[1:-1, :] != a[:-2, :]) & (a[1:-1, :] != a[2:, :]) & m[:-2, :] & m[2:, :]
        thin &= m
        strokes.append(thin[m].mean())
        cut = (h.astype(np.float32) + v).reshape(16, 4, 16, 4).sum((1, 3)) / 32.0     # ~32 links a cell
        st = thin.reshape(16, 4, 16, 4).any((1, 3))
        c = np.digitize(cut, [1e-9, 0.25, 0.5]) * 2 + st
        cd = codes[j]; P = np.pad(cd, 1, constant_values=1024)
        nb = np.stack([cd, P[:-2, 1:-1], P[2:, 1:-1], P[1:-1, :-2], P[1:-1, 2:]], -1)  # self, up, down, left, right
        ok = cd < 1024
        feats.append(nb[ok]); ys.append(c[ok]); wins.append(np.full(ok.sum(), s + j))
    print(f"{s + len(ii)}/{len(idx)}", file=sys.stderr, flush=True)

X, y, w = np.concatenate(feats), np.concatenate(ys), np.concatenate(wins)
tr = w % 2 == 0; te = ~tr
K = 8
def ce(p): return float(-np.log2(np.clip(p, 1e-12, 1)).mean())
prior = (np.bincount(y[tr], minlength=K) + 1) / (tr.sum() + K)
h0 = ce(prior[y[te]])
cnt = np.ones((1025, K)) * prior * 2                                                  # smoothed toward the marginal
np.add.at(cnt, (X[tr, 0], y[tr]), 1)
h1 = ce((cnt / cnt.sum(1, keepdims=True))[X[te, 0], y[te]])
from scipy import sparse
from sklearn.linear_model import LogisticRegression
def onehot(Z): return sparse.csr_matrix((np.ones(Z.size), (np.repeat(np.arange(len(Z)), 5), (Z + np.arange(5) * 1025).ravel())), shape=(len(Z), 5 * 1025))
lr = LogisticRegression(max_iter=300, C=0.3).fit(onehot(X[tr]), y[tr])
pp = np.full((te.sum(), K), 1e-6); pp[:, lr.classes_] = lr.predict_proba(onehot(X[te]))
h2 = ce(pp[np.arange(te.sum()), y[te]])
cells = len(y) / len(set(w.tolist()))
print(f"windows {len(set(w.tolist()))}, inside cells a window {cells:.0f}, stroke-pixel share (reals) {np.mean(strokes):.3f}")
print("contour class shares", np.round(np.bincount(y, minlength=K) / len(y), 3).tolist())
for name, hh in [("H(c)", h0), ("H(c | code)", h1), ("H(c | code + 4 neighbours)", h2)]:
    print(f"{name:28s} {hh:.3f} bits a cell = {hh * cells:6.1f} bits a window")
print(f"share of the contour channel the plan already explains: code {1 - h1 / h0:.2f}, with neighbours {1 - h2 / h0:.2f}")
print(f"new bits a contour channel would hand the prior: ~{h2 * cells:.0f} a window, against A's 1,419 and the prior's 280 plan bits")
