"""Can a colour histogram alone tell a draw set from the bench's reals? A 5-fold logistic probe on the sqrt 8^3 RGB
histogram (pixeldit_duo.col_hist's features), plus the dominant-hue spread that showed the 8 h collapse (TODO 184).
    PYTHONPATH=. .venv/bin/python probes/col_auc.py scratchpad/student_bench/<arm> [...]
"""
import os
import pickle
import sys

import numpy as np

BENCH = os.environ.get("BENCH", "scratchpad/scene128")


def hist(a, bins=8):
    q = (a.reshape(-1, 3).astype(int) * bins // 256)
    h = np.bincount((q[:, 0] * bins + q[:, 1]) * bins + q[:, 2], minlength=bins ** 3) / len(q)
    return np.sqrt(h)


def hues(a):
    """The image's dominant hue in 16 bins, over pixels with some saturation (a grey image falls in bin 0)."""
    from PIL import Image
    hsv = np.asarray(Image.fromarray(a).convert("HSV")).reshape(-1, 3)
    s = hsv[hsv[:, 1] > 40]
    return int(np.bincount(s[:, 0] // 16, minlength=16).argmax()) if len(s) else 0, float(hsv[:, 1].mean())


def auc(fake, real):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    X = np.array([hist(a) for a in fake + real])
    y = np.r_[np.zeros(len(fake)), np.ones(len(real))]
    from sklearn.metrics import roc_auc_score
    p = cross_val_predict(LogisticRegression(C=10, max_iter=2000), X, y, cv=5, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def load(d):
    f = np.load(f"{d}/samples.npz", allow_pickle=True)
    return list(f["student" if "student" in f.files else "pal"])  # iris_palsample names its arm


def main(arms):
    with open(f"{BENCH}/data.pkl", "rb") as fh:
        real = [a for _, a, _ in pickle.load(fh)]
    for name, ims in [("reals", real)] + [(d, load(d)) for d in arms]:
        h = [hues(a) for a in ims]
        a = "" if name == "reals" else f"AUC {auc(ims, real):.3f}  "
        print(f"{os.path.basename(name):24s} {a}hues {np.bincount([x[0] for x in h], minlength=16).tolist()} "
              f"top-hue share {max(np.bincount([x[0] for x in h])) / len(h):.2f}  sat {np.mean([x[1] for x in h]):.0f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
