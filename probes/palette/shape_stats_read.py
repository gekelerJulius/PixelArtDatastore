# Can local edge-shape statistics name A's tell? (2026-11-21) A's region maps read dino_probe 0.80 against real, but
# pixelated to the plan's 4 px cells they read the null, and 8 px tile shuffles cut them to 0.61 (part 19): the tell
# is pixel-level region shape read in context. Here each window is a histogram of its 3x3 boundary patterns (a pixel
# is boundary when a 4-neighbour inside the window has another region label; 512 patterns, centre on boundary), plus
# the 2x2 partition histogram (15 ways four pixels split into regions). A logistic fit, 5-fold CV split by window.
# High: the tell is local edge shape (jaggies, corners, stubs) a small rule could read; low: it needs the context.
# usage: taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python probes/palette/shape_stats_read.py \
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

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from link_critic_read import inside  # noqa: E402
from links_reg import labels  # noqa: E402


def part2(a, b, c, d):
    """the partition of a 2x2 block (a b / c d) as a code: each pixel's first equal earlier pixel"""
    f = lambda x, ys: sum(((x == y) & np.all([x != z for z in ys[:k]], 0)) * (k + 1) for k, y in enumerate(ys))  # noqa: E731
    return f(b, [a]) + 2 * f(c, [a, b]) + 6 * f(d, [a, b, c])


def feats(lab, ins):
    lab = np.where(ins, lab, -1)
    p = np.pad(lab, 1, constant_values=-1)
    bd = np.zeros_like(ins)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        nb = p[1 + dy:65 + dy, 1 + dx:65 + dx]
        bd |= (nb != lab) & (nb != -1)
    bd &= ins
    q = np.pad(bd, 1)
    code = sum(q[1 + dy:65 + dy, 1 + dx:65 + dx].astype(int) << k
               for k, (dy, dx) in enumerate((a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)))
    h3 = np.bincount(code[bd], minlength=512) / max(bd.sum(), 1)
    blk = ins[:-1, :-1] & ins[:-1, 1:] & ins[1:, :-1] & ins[1:, 1:]
    c2 = part2(lab[:-1, :-1], lab[:-1, 1:], lab[1:, :-1], lab[1:, 1:])[blk]
    h2 = np.bincount(c2, minlength=24) / max(blk.sum(), 1)
    return np.r_[np.sqrt(h3), np.sqrt(h2), bd.sum() / ins.sum()]


def corners(path):
    """CORNERS=1: the raw links' 2x2 patterns (no closure): the share of blocks where one pixel is cut from three
    joined ones (an L corner), drawn over real, and of patterns real links never have (inconsistent)"""
    z = np.load(path)
    v = z["valid"]

    def pats(lk):
        lk = lk & v
        a, b, c = (slice(None), slice(None, -1), slice(None, -1)), (slice(None), slice(None, -1), slice(1, None)), \
            (slice(None), slice(1, None), slice(None, -1))
        six = [(a, 0), (a, 1), (a, 2), (b, 3), (b, 1), (c, 0)]  # ab ac ad bc bd cd
        ok = np.all([v[s + (k,)] for s, k in six], 0)
        code = sum(lk[s + (k,)].astype(int) << i for i, (s, k) in enumerate(six))[ok]
        return np.bincount(code, minlength=64) / ok.sum()
    d, r = pats(z["drawn"]), pats(z["real"])
    cor = [1 + 2 + 8, 8 + 16 + 32, 2 + 4 + 32, 1 + 4 + 16]  # d, a, b, c cut off
    print(f"{path}: raw L corners drawn / real {d[cor].sum() / r[cor].sum():.3f}, inconsistent blocks "
          f"{d[r == 0].sum():.4f}", flush=True)


def colour_labels(ims):
    """a draws .pkl's images as region maps: each distinct colour is one label (same-colour regions merge)"""
    return [np.unique(im.reshape(-1, 3), axis=0, return_inverse=True)[1].reshape(im.shape[:2]) for im in ims]


def main():
    if os.environ.get("CORNERS"):
        return [corners(p) for p in sys.argv[1:]]
    for path in sys.argv[1:]:
        if path.endswith(".pkl"):  # finished A+B images: does the links' 2x2 tell reach the pixels?
            import pickle
            d = pickle.load(open(path, "rb"))
            n = len(d["real"])
            labs = colour_labels(d["draw"]) + colour_labels(d["real"])
            pad = lambda a: np.pad(a, [(0, 64 - s) for s in a.shape])  # noqa: E731 (smaller scenes: the rest is outside)
            x = np.stack([feats(pad(lab), pad(np.ones(lab.shape, bool))) for lab in labs])
            cor = [part2(*q) for q in ((0, 0, 0, 1), (0, 1, 1, 1), (0, 0, 1, 0), (0, 1, 0, 0))]
            share = (x[:, 512 + np.array(cor)] ** 2).sum(1)  # feats holds sqrt shares
            print(f"{path}: pixel L corners drawn / real {share[:n].mean() / share[n:].mean():.3f}")
        else:
            z = np.load(path)
            v = torch.from_numpy(z["valid"])
            ins = inside(v)
            n = len(v)
            x = np.stack([feats(lab, m) for k in ("drawn", "real")
                          for lab, m in zip(labels(torch.from_numpy(z[k]) & v, ins).numpy(), ins.numpy())])
        y, win = np.r_[np.ones(n), np.zeros(n)], np.r_[np.arange(n), np.arange(n)]
        folds = [(np.flatnonzero(np.isin(win, a)), np.flatnonzero(np.isin(win, b)))
                 for a, b in KFold(5, shuffle=True, random_state=0).split(np.arange(n))]
        for name, cols in (("3x3 boundary patterns", slice(0, 512)), ("2x2 partitions", slice(512, 536)),
                           ("all", slice(None))):
            for C in (0.01, 0.1):
                p = np.zeros(2 * n)
                for tr, te in folds:
                    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(x[tr][:, cols], y[tr])
                    p[te] = m.decision_function(x[te][:, cols])
                print(f"{path}: {name:22s} C {C}: CV AUC {roc_auc_score(y, p):.3f}", flush=True)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000)).fit(x[:, :512], y)
        w = m[-1].coef_[0]
        for k in np.argsort(-np.abs(w))[:6]:
            pat = "/".join("".join("#" if k >> (3 * r + c) & 1 else "." for c in range(3)) for r in range(3))
            print(f"  pattern {pat}: weight {w[k]:+.3f} (+ drawn), share drawn {x[:n, k].mean() ** 2:.4f} "
                  f"real {x[n:, k].mean() ** 2:.4f}")


if __name__ == "__main__":
    main()
