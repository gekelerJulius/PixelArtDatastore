"""The SigLIP2 real/fake head that `iris_palsample.py`'s GUIDE pushes on (2026-10-30).

Reals are T8's bench-banned training scenes (`scratchpad/t8/c*/reals.npz`), fakes are deploy draws of the
first chunk's prompts (`scratchpad/sguide/fakes_c00`), so no bench prompt or real is seen. Both sides go
through the same path, saved PNG -> `embed.images`, which is the bench's path for fakes. The head is a
logistic regression on unit vectors, positive = real, so its gradient is one fixed direction in SigLIP space.

    PYTHONPATH=. .venv/bin/python probes/siglip_head.py
"""
import glob
import os

import numpy as np

OUT = os.environ.get("SGUIDE", "scratchpad/sguide")
FAKES = os.environ.get("FAKES", f"{OUT}/fakes_c00")


def vecs(ims, tag):
    from PIL import Image

    from pad import embed
    d = f"{OUT}/png_{tag}"
    os.makedirs(d, exist_ok=True)
    paths = [f"{d}/{j:04d}.png" for j in range(len(ims))]
    for p, a in zip(paths, ims):
        Image.fromarray(np.ascontiguousarray(a[..., :3])).save(p)
    return embed.images(paths).astype(np.float32)


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    reals = [a for f in sorted(glob.glob("scratchpad/t8/c*/reals.npz")) for a in np.load(f, allow_pickle=True)["real"]]
    fakes = list(np.load(f"{FAKES}/samples.npz", allow_pickle=True)["pal"])
    R, F = vecs(reals, "reals"), vecs(fakes, "fakes")
    X = np.vstack([R, F])
    y = np.r_[np.ones(len(R)), np.zeros(len(F))]
    for C in (0.3, 1, 3, 10):
        clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced")
        p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function")
        print(f"C {C:<4} CV AUC real vs fake {roc_auc_score(y, p):.3f}  ({len(R)} reals, {len(F)} fakes)", flush=True)
    clf = LogisticRegression(C=float(os.environ.get("C", "3")), max_iter=5000, class_weight="balanced").fit(X, y)
    np.savez(f"{OUT}/head.npz", w=clf.coef_[0].astype(np.float32), b=np.float32(clf.intercept_[0]))
    print(f"wrote {OUT}/head.npz, |w| {np.linalg.norm(clf.coef_[0]):.1f}")


if __name__ == "__main__":
    main()
