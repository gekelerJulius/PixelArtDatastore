"""Which tells separate a draw set from the bench's reals, and does a stronger head find more? Each feature family gets a
5-fold AUC from a linear probe and from a small MLP. A family with a high AUC is a tell; if no critic reads it, it is
a critic worth adding. If the MLP beats the linear probe by a wide margin, the critic on it needs more than a linear
head (TODO 184, "critics learn every tell": at parity the critics learn any tell they can see, so the question is
coverage, not patience).

    taskset -c 8-19 env PAD_DEVICE=cpu PYTHONPATH=. .venv/bin/python probes/tell_census.py scratchpad/student_bench/<arm> [...]

Families: col (sqrt 8^3 RGB histogram, what W_COL reads), lum (Oklab L histogram plus the histogram of L steps
between neighbours: value structure with the hue gone, the grayscale critic's question), stats (outliers.measure, the
15 colour and structure statistics the reject gate reads beside SigLIP), sig (SigLIP2 pooled), and sig+stats.
"""
import os
import pickle
import sys

import numpy as np

from probes.col_auc import BENCH, hist, load


def lum(a):
    import torch

    from probes.pixcolor import oklab
    L = oklab(torch.from_numpy(a[..., :3]).float() / 127.5 - 1)[..., 0].numpy()
    d = np.r_[np.abs(np.diff(L, axis=0)).ravel(), np.abs(np.diff(L, axis=1)).ravel()]
    return np.r_[np.histogram(L, 32, (0, 1))[0] / L.size, np.histogram(d, 16, (0, 0.5))[0] / d.size]


def stats(a):
    from PIL import Image

    from pad import outliers
    s = outliers.measure(None, Image.fromarray(np.ascontiguousarray(a[..., :3])))
    return np.array([float(v) for v in s.values()], dtype=float)


def sig(ims):
    import torch

    from pad import util
    from probes.pix_adv import Sig
    m = Sig(util.device())
    out = []
    with torch.no_grad():
        for i in range(0, len(ims), 16):
            out.append(m.feats([torch.from_numpy(a[..., :3]).float() / 127.5 - 1 for a in ims[i:i + 16]])[:, -1].float().cpu().numpy())
    return np.concatenate(out)


def aucs(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    X = np.nan_to_num(X)
    res = []
    for clf in (LogisticRegression(C=1, max_iter=5000),
                MLPClassifier((256, 256), alpha=1e-2, max_iter=2000, early_stopping=True, random_state=0)):
        p = cross_val_predict(make_pipeline(StandardScaler(), clf), X, y, cv=cv, method="predict_proba")[:, 1]
        res.append(roc_auc_score(y, p))
    return res


def main(arms):
    with open(f"{BENCH}/data.pkl", "rb") as fh:
        real = [a for _, a, _ in pickle.load(fh)]
    feats = {}

    def get(name, ims):
        if name not in feats:
            S, G = np.array([stats(a) for a in ims]), sig(ims)
            feats[name] = {"col": np.array([hist(a) for a in ims]), "lum": np.array([lum(a) for a in ims]),
                           "stats": S, "sig": G, "sig+stats": np.c_[G, S]}
        return feats[name]
    R = get("reals", real)
    print(f"{'arm':24s} " + " ".join(f"{k:>16s}" for k in R) + "   (linear / MLP AUC)", flush=True)
    for d in arms:
        F = get(d, load(d))
        y = np.r_[np.zeros(len(F["col"])), np.ones(len(R["col"]))]
        row = [aucs(np.r_[F[k], R[k]], y) for k in R]
        print(f"{os.path.basename(d):24s} " + " ".join(f"{a:7.3f} / {b:.3f}" for a, b in row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
