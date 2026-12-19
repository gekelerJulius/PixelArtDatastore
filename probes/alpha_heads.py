"""Do alpha-level features add to the medium and suspects heads?

The heads read the SigLIP vector (plus the outliers scalars for suspects), and
`convert("RGB")` drops alpha before the model sees the image, so how the
transparency is made is information neither head has. Per file, on the
original with no resample (`alpha_levels.stats`): the semi-transparent share of
visible pixels, the number of distinct semi levels, and the share of semi
pixels on the silhouette edge.

Rows are the labelled images that carry alpha *and* still have their file.
Purged files are nearly all rejects, so a row set that mixed them in (as NaN)
or the no-alpha images (as 0) would let "the file exists" stand in for the
label. Both arms train and test on these rows, with each head's own folds;
the difference is a paired bootstrap over the out-of-fold scores, averaged
over five fold seeds.

    env -u PYTHONPATH PYTHONPATH=. taskset -c 8-19 .venv/bin/python probes/alpha_heads.py
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from alpha_levels import stats  # noqa: E402

from pad import medium, suspects  # noqa: E402
from pad.db import connect  # noqa: E402

SEEDS = range(5)
# LightGBM's default n_jobs=-1 is 20 OpenMP threads on the 12 cores taskset
# leaves, shared with the pipeline's clean lane: one fit measured 241s there
# against 2.8s at 4 threads.
JOBS = 4


def alpha(db, ids):
    """{id: (semi frac, levels, edge share)} for ids with alpha and a file."""
    rows = db.execute("SELECT id, path FROM images WHERE id = ANY(?) AND has_alpha",
                      (list(map(int, ids)),)).fetchall()
    rows = [r for r in rows if os.path.exists(r["path"])]
    t = time.perf_counter()
    with ProcessPoolExecutor(12) as ex:
        got = list(ex.map(stats, [r["path"] for r in rows], chunksize=16))
    dt = time.perf_counter() - t
    print(f"  {len(rows)} files in {dt:.1f}s on 12 cores"
          f" = {dt / max(len(rows), 1) * 12 * 1e3:.1f} ms/file/core", flush=True)
    # stats() is None for a file whose alpha is all 255 (has_alpha is set by
    # the mode) - that is 1-bit, i.e. zeros, and not missing
    return {r["id"]: (g[1:] if g else (0.0, 0, 0.0)) for r, g in zip(rows, got)}


def boot(a, b, y, n=2000, seed=0):
    """AUC(a) - AUC(b) over a paired bootstrap of rows."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        k = rng.integers(0, len(y), len(y))
        if 0 < y[k].sum() < len(k):
            d.append(roc_auc_score(y[k], a[k]) - roc_auc_score(y[k], b[k]))
    return np.percentile(d, [2.5, 97.5])


def compare(name, X, A, y, oof, hard=None):
    from sklearn.metrics import roc_auc_score
    hard = np.ones(len(y), bool) if hard is None else hard
    yh = np.rint(y[hard]).astype(int)
    base, plus = [], []
    for s in SEEDS:
        t = time.perf_counter()
        base.append(oof(X, s)[hard])
        plus.append(oof(np.hstack([X, A]), s)[hard])
        print(f"  seed {s}: base {roc_auc_score(yh, base[-1]):.4f}"
              f" +alpha {roc_auc_score(yh, plus[-1]):.4f}"
              f" ({time.perf_counter() - t:.0f}s)", flush=True)
    a0, a1 = (np.mean([roc_auc_score(yh, p) for p in ps]) for ps in (base, plus))
    lo, hi = boot(np.mean(plus, 0), np.mean(base, 0), yh)
    alone = roc_auc_score(yh, -A[hard, 1])
    print(f"{name}: n={len(yh)} positive {yh.mean():.3f}  AUC base {a0:.4f}"
          f"  +alpha {a1:.4f}  diff {a1 - a0:+.4f} [{lo:+.4f}, {hi:+.4f}]"
          f"  (levels alone {max(alone, 1 - alone):.3f})", flush=True)


def med(db):
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedGroupKFold
    lab = medium.labels(db)
    A = alpha(db, lab)
    ids = sorted(A)
    vec = suspects.vectors(db, ids)
    ids = [i for i in ids if i in vec]
    m = medium.load(medium.models()[-1])
    X = medium._x(m, np.stack([vec[i] for i in ids]).astype(np.float32))
    y = np.array([lab[i][0] for i in ids])
    fam = dict(db.execute("SELECT id, shape_sha FROM images WHERE id = ANY(?)"
                          " AND shape_sha <> ''", (ids,)))
    g = np.array([fam.get(i) or str(i) for i in ids])

    def oof(X, seed):
        out = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
            out[te] = lgb.LGBMClassifier(**suspects.LGBM, n_jobs=JOBS).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        return out
    compare("medium (y = pixel art)", X, np.array([A[i] for i in ids], float), y, oof)


def sus(db):
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold
    X, y, ids, _ = suspects._training(db)
    A = alpha(db, ids)
    k = np.array([i in A for i in ids])
    X, y, ids = X[k], y[k], [i for i, kk in zip(ids, k) if kk]
    w = np.where(np.isin(ids, list(suspects._uniform(db))), suspects.UNIFORM_WEIGHT, 1.0)

    def oof(X, seed):
        out = np.empty(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, np.rint(2 * y)):
            out[te] = lgb.LGBMRegressor(**suspects.LGBM, objective="cross_entropy", n_jobs=JOBS).fit(
                X[tr], y[tr], sample_weight=w[tr]).predict(X[te])
        return out
    compare("suspects (y = rejected)", X, np.array([A[i] for i in ids], float), y, oof,
            hard=(y == 0) | (y == 1))


if __name__ == "__main__":
    db = connect()
    med(db)
    sus(db)
