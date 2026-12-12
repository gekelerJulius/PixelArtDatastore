# Which statistics give the A+B draws away? Per-image hand statistics of draws against the real bench windows: each one's
# AUC alone, then all of them together in a cross-validated classifier (how much of the probes' ~0.99 they explain).
# Input: the eval's draw dump (links_mdm5 writes draws_<step><TAG>.pkl: {"draw": [...], "real": [...]}, uint8 RGB).
# CPU: .venv/bin/python probes/palette/critic_tells.py <draws.pkl> [<draws.pkl> ...]
import pickle, sys
import numpy as np
from scipy.ndimage import label

BINS = (1, 2, 5, 17, 65, 256, 10 ** 9)


def feats(im):
    im = np.asarray(im)[..., :3].astype(np.int64)
    h, w = im.shape[:2]
    code = (im[..., 0] << 16) | (im[..., 1] << 8) | im[..., 2]
    cols, idx, area = np.unique(code, return_inverse=True, return_counts=True)
    idx = idx.reshape(h, w)
    f = {"ncol": len(cols), "top1": area.max() / (h * w), "top3": np.sort(area)[-3:].sum() / (h * w)}
    p = area / area.sum()
    f["col_entropy"] = float(-(p * np.log(p)).sum())
    dx, dy = idx[:, 1:] != idx[:, :-1], idx[1:] != idx[:-1]
    f["edge_density"] = (dx.sum() + dy.sum()) / (dx.size + dy.size)
    pad = np.pad(idx, 1, constant_values=-1)
    same = sum((pad[1 + a:h + 1 + a, 1 + b:w + 1 + b] == idx) for a, b in ((0, 1), (0, -1), (1, 0), (-1, 0)))
    f["lone"] = (same == 0).mean()
    a_, b_, c_, d_ = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    f["checker"] = ((a_ == d_) & (b_ == c_) & (a_ != b_)).mean()
    sizes = np.zeros(h * w)
    nreg = 0
    for k in range(len(cols)):
        lab, n = label(idx == k)
        if n:
            cnt = np.bincount(lab.ravel())
            sizes[lab.ravel() > 0] = cnt[lab.ravel()[lab.ravel() > 0]]
            nreg += n
    f["regions_per_px"] = nreg / (h * w)
    for lo, hi in zip(BINS, BINS[1:]):
        f[f"area_{lo}+"] = ((sizes >= lo) & (sizes < hi)).mean()
    lum = (im @ np.array([299, 587, 114])) / 1000.0
    f["lum_mean"], f["lum_std"] = lum.mean(), lum.std()
    mx, mn = im.max(-1), im.min(-1)
    f["sat_mean"] = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0).mean()
    dl = np.concatenate([np.abs(lum[:, 1:] - lum[:, :-1])[dx], np.abs(lum[1:] - lum[:-1])[dy]])
    f["edge_contrast"] = dl.mean() if len(dl) else 0.0
    pc = cols[:, None] >> np.array([16, 8, 0]) & 255
    f["palette_spread"] = float(np.linalg.norm(pc[:, None] - pc[None], axis=-1).mean()) if len(cols) > 1 else 0.0
    f["size"] = h * w
    return f


def main():
    from sklearn.metrics import roc_auc_score
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    for path in sys.argv[1:]:
        d = pickle.load(open(path, "rb"))
        R, D = [feats(x) for x in d["real"]], [feats(x) for x in d["draw"]]
        keys = list(R[0])
        X = np.array([[f[k] for k in keys] for f in R + D], float)
        y = np.r_[np.zeros(len(R)), np.ones(len(D))]
        print(f"== {path}: {len(R)} real, {len(D)} draws. Single statistics, AUC draw-vs-real (0.5 = no tell), real / draw mean")
        rows = sorted(((roc_auc_score(y, X[:, j]), k, X[y == 0, j].mean(), X[y == 1, j].mean()) for j, k in enumerate(keys)),
                      key=lambda r: -abs(r[0] - 0.5))
        for auc, k, mr, md in rows:
            print(f"  {k:16s} auc {auc:.3f}   real {mr:9.4f}   draw {md:9.4f}", flush=True)
        for name, clf in (("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                          ("boosted trees", HistGradientBoostingClassifier(max_iter=200))):
            p = cross_val_predict(clf, X, y, cv=5, method="predict_proba")[:, 1]
            print(f"  all statistics, {name}, 5-fold AUC {roc_auc_score(y, p):.3f}", flush=True)


if __name__ == "__main__":
    main()
