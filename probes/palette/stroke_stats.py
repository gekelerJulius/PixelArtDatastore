# Boundary-stroke statistics of drawn against real link maps (owner question 2026-11-22: are A's region borders
# jitterier than real ones, which a stroke-unit A would fix?). The features are pad.gen.judges.stroke_feats_links: per
# window, border edges per pixel, turns among pass-through corners, junctions, dangling ends, straight-run lengths,
# 1-1 zigzags. Then the paired gap per feature and a cross-validated logistic critic on all of them (real vs drawn, the
# same 256 bench windows, a window and its drawn twin in one fold).
#   .venv/bin/python probes/palette/stroke_stats.py A.npz [B.npz ...]     (links.npz: drawn / real / valid)
import sys

import numpy as np

sys.path.insert(0, ".")
from pad.gen.judges import STROKE, stroke_feats_links  # noqa: E402


def table(path):
    z = np.load(path)
    n = len(z["valid"])
    D = np.stack([stroke_feats_links(z["drawn"][j], z["valid"][j]) for j in range(n)])
    R = np.stack([stroke_feats_links(z["real"][j], z["valid"][j]) for j in range(n)])
    return D, R


def auc(D, R):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y = np.concatenate([R, D]), np.r_[np.zeros(len(R)), np.ones(len(D))]
    g = np.r_[np.arange(len(R)), np.arange(len(D))]
    return cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), X, y,
                           groups=g, cv=GroupKFold(8), scoring="roc_auc").mean()


if __name__ == "__main__":
    for p in sys.argv[1:]:
        D, R = table(p)
        print(f"== {p}: stroke critic AUC {auc(D, R):.3f} (8-fold, windows grouped)")
        rng = np.random.default_rng(0)
        for i, k in enumerate(STROKE):
            d = D[:, i] - R[:, i]
            lo, hi = np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)], [2.5, 97.5])
            iqr = max(np.subtract(*np.percentile(R[:, i], [75, 25])), 1e-9)
            print(f"  {k:10s} real {R[:, i].mean():.4f}  drawn {D[:, i].mean():.4f}  gap {d.mean():+.4f} "
                  f"[{lo:+.4f}, {hi:+.4f}]  gap/IQR {d.mean() / iqr:+.2f}", flush=True)
