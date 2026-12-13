"""How much of the frozen-feature gap is a first moment? The bound on one DRL round (arXiv 2606.19162).

DRL tilts the base by exp(lambda * w.phi), with w a logistic head on frozen features, and at logistic regression's
optimum that tilt matches the mean of phi (the max-entropy dual). So one round can close what moving the fakes'
mean onto the reals' closes, and not more. A linear C2ST is blind to anything past the mean by construction, so
the shifted features are also judged by an RBF SVM and a kNN: what those still separate is the part a linear
reward cannot reach. The shift is fitted on the training folds only and applied to every fake.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 BENCH=scratchpad/scene128 \
        .venv/bin/python probes/feature_moments.py samples_dir [arm]
"""
import json
import os
import pickle
import sys

import numpy as np

BENCH = os.environ.get("BENCH", "scratchpad/scene128")


def clfs():
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    return {"linear": lambda: LogisticRegression(C=1.0, max_iter=4000, class_weight="balanced"),
            "rbf": lambda: SVC(C=1.0, gamma="scale", class_weight="balanced"),
            "knn": lambda: KNeighborsClassifier(10)}


def oof(X, lab, mode, make, seed=0):
    """Out-of-fold scores, the fakes (lab 1) moved onto the training reals' moments before the fit."""
    from sklearn.model_selection import StratifiedKFold
    s = np.zeros(len(lab))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, lab):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Z = (X - mu) / sd
        f, r = Z[tr][lab[tr] == 1], Z[tr][lab[tr] == 0]
        if mode != "raw":
            fm, rm = f.mean(0), r.mean(0)
            scale = r.std(0) / (f.std(0) + 1e-6) if mode == "mean+var" else 1.0
            Z = np.where((lab == 1)[:, None], (Z - fm) * scale + rm, Z)
        m = make().fit(Z[tr], lab[tr])
        s[te] = m.decision_function(Z[te]) if hasattr(m, "decision_function") else m.predict_proba(Z[te])[:, 1]
    return s


def main():
    from sklearn.metrics import roc_auc_score

    from pad import util
    from probes import dino_c2st
    d, arm = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "pal"
    fa = list(np.load(f"{d}/samples.npz", allow_pickle=True)[arm])
    want = set(json.load(open(f"{BENCH}/real_ids.json")))
    ra = [r[1] for r in pickle.load(open(f"{BENCH}/data.pkl", "rb")) if r[0] in want]
    sv = np.load(f"{BENCH}/bench_cache.npz")["sv"].astype(np.float32)
    spaces = {"siglip": (np.r_[np.load(f"{d}/vecs.npz")[arm].astype(np.float32), sv], len(sv)),
              "dinov2-s": (dino_c2st.feats(fa + ra), len(ra))}
    for name, (X, nr) in spaces.items():
        lab = np.r_[np.ones(len(X) - nr), np.zeros(nr)]
        for mode in ("raw", "mean", "mean+var"):
            cells = []
            for k, make in clfs().items():
                s = oof(X, lab, mode, make)
                lo, hi = util.boot(roc_auc_score, lab, s)
                cells.append(f"{k} {roc_auc_score(lab, s):.3f} [{lo:.3f}, {hi:.3f}]")
            print(f"{name:9s} {mode:9s} " + "   ".join(cells), flush=True)


if __name__ == "__main__":
    main()
