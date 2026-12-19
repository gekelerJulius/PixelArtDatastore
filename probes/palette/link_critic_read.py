# Can a critic tell A's drawn links from real ones, and on what? (2026-11-21) The goal asks that no statistic or learned
# critic separates generated from real; the chain's biggest gap is A's (A+B DINO about 7 against B on real links 2.8).
# This reads the trainer's own saved eval draws (links_<step>_sq.npz: 256 bench windows, real plan and count, 512 steps),
# so it costs no draws. Links are read after closure (two pixels join when they share a component, as B paints them),
# so a critic cannot win on raw link inconsistency, which B's region fill erases; the raw inconsistency share is
# printed beside it.
#   1. per-window statistics (link density per kind, region count, 1 px share, largest region share, mean region size):
#      AUC of each alone, and of a logistic fit on all, 5-fold CV split by window (a window's draw and real stay
#      in one fold);
#   2. a small CNN on the closed link maps, same folds.
# usage: taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python probes/palette/link_critic_read.py \
#        scratchpad/linksrp3/links_45852_sq.npz [...]
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from links_reg import OFF, _sl, labels  # noqa: E402

G = 64


def inside(v):
    """(b, G, G, 4) valid links -> (b, G, G) window pixels; a pixel whose links all point out of the window is in"""
    ins = v.any(-1)
    for ch, (dy, dx) in enumerate(OFF):
        sa, sb = _sl(dy, dx)
        ins[sb] |= v[..., ch][sa]
    return ins


def closure(lab, ins):
    o = torch.zeros(*lab.shape, len(OFF), dtype=torch.bool)
    for ch, (dy, dx) in enumerate(OFF):
        sa, sb = _sl(dy, dx)
        o[..., ch][sa] = (lab[sa] == lab[sb]) & ins[sa] & ins[sb]
    return o


def stats(lk, lab, ins, v):
    rows = []
    for i in range(len(lk)):
        sz = torch.bincount(lab[i][ins[i]].flatten(), minlength=G * G)
        sz = sz[sz > 0].float()
        n = ins[i].sum().float()
        rows.append([*(lk[i][..., c][v[i][..., c]].float().mean() for c in range(lk.shape[-1])), sz.numel() / n,
                     (sz == 1).float().mean(), sz.max() / n, sz.log().mean(), (sz <= 3).float().mean()])
    return np.array(rows, dtype=np.float64)


NAMES = [f"link density {c}" for c in range(4)] + ["regions / px", "1 px share", "largest region share",
                                                    "mean log region size", "<=3 px share"]


def cnn_auc(x, y, folds, seed=0):
    torch.manual_seed(seed)
    p = np.zeros(len(y))
    for tr, te in folds:
        net = nn.Sequential(nn.Conv2d(x.shape[1], 32, 3, 1, 1), nn.GELU(), nn.Conv2d(32, 64, 4, 2, 1), nn.GELU(),
                            nn.Conv2d(64, 64, 4, 2, 1), nn.GELU(), nn.Conv2d(64, 64, 4, 2, 1), nn.GELU(),
                            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1))
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
        xt, yt = x[tr], torch.from_numpy(y[tr]).float()
        for _ in range(40):
            for b in torch.randperm(len(tr)).split(32):
                loss = nn.functional.binary_cross_entropy_with_logits(net(xt[b])[:, 0], yt[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            p[te] = net(x[te])[:, 0].numpy()
    return roc_auc_score(y, p)


def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "12")))
    for path in sys.argv[1:]:
        z = np.load(path)
        v = torch.from_numpy(z["valid"])
        ins = inside(v)
        d, r = torch.from_numpy(z["drawn"]) & v, torch.from_numpy(z["real"]) & v
        ld, lr = labels(d, ins), labels(r, ins)
        cd, cr = closure(ld, ins), closure(lr, ins)
        assert torch.equal(cr, r), "real links are not their own closure"
        print(f"{path}: {len(d)} windows; drawn links not in their closure "
              f"{float((cd & ~d).sum() / d.sum()):.4f} of drawn links (raw inconsistency, erased by B)", flush=True)
        n = len(d)
        xs = np.concatenate([stats(cd, ld, ins, v), stats(cr, lr, ins, v)])
        y = np.r_[np.ones(n), np.zeros(n)]
        win = np.r_[np.arange(n), np.arange(n)]
        folds = [(np.flatnonzero(np.isin(win, a)), np.flatnonzero(np.isin(win, b)))
                 for a, b in KFold(5, shuffle=True, random_state=0).split(np.arange(n))]
        for j, name in enumerate(NAMES):
            a = roc_auc_score(y, xs[:, j])
            print(f"  {name:22s} drawn {xs[:n, j].mean():.4f} real {xs[n:, j].mean():.4f}  AUC {a:.3f}")
        p = np.zeros(2 * n)
        for tr, te in folds:
            p[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(xs[tr], y[tr]).decision_function(xs[te])
        print(f"  logistic on all statistics, CV AUC {roc_auc_score(y, p):.3f}", flush=True)
        x = torch.cat([cd, cr]).permute(0, 3, 1, 2).float()
        x = torch.cat([x, torch.cat([ins, ins])[:, None].float()], 1)
        aucs = [cnn_auc(x, y, folds, s) for s in range(3)]
        print(f"  CNN on closed links, CV AUC {np.mean(aucs):.3f} (seeds {', '.join(f'{a:.3f}' for a in aucs)})", flush=True)


if __name__ == "__main__":
    main()
