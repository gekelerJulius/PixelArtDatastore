"""TODO 170(c)'s reward: a linear head on frozen DINOv2-S features (dino_c2st.feats: hidden states 3/6/9/12,
mean-pooled patch tokens) fitted once on a sampler's fakes against reals off the bench, saved as one
(w, b) on the raw features with the scaler folded in, so iris_caption's DRL reads log-odds fake as f @ w + b.
Prints the head's cross-validated AUC first: a head the generator would train against should separate.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/dino_head.py FAKES_DIR ARM OUT.pt
"""
import sys

import numpy as np

from probes.dino_c2st import c2st, feats

REALS = "scratchpad/matched256/realctl/samples.npz"  # c2st_floor's reals: none is on drawn128


def fold(scaler, lr):
    """StandardScaler then LogisticRegression -> (w, b) on the raw features."""
    w = lr.coef_[0] / scaler.scale_
    return w, float(lr.intercept_[0] - scaler.mean_ @ w)


def main():
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    d, arm, out = sys.argv[1:4]
    fa = [a for a in np.load(f"{d}/samples.npz", allow_pickle=True)[arm]]
    ra = list(np.load(REALS, allow_pickle=True)["ctl"])
    X, lab = feats(fa + ra), np.r_[np.ones(len(fa)), np.zeros(len(ra))]
    print(f"{len(fa)} fakes, {len(ra)} reals; cross-validated AUC {roc_auc_score(lab, c2st(X, lab)):.3f}", flush=True)
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(max_iter=4000, C=0.1, class_weight="balanced").fit(sc.transform(X), lab)
    w, b = fold(sc, lr)
    torch.save({"w": torch.tensor(w, dtype=torch.float32), "b": torch.tensor(b)}, out)


if __name__ == "__main__":
    main()
