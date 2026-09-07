"""Nested CV, because the C sweep chose on the same folds it reported.

Seven C values scored on one 5-fold split and the best one quoted is a held-out
number only by courtesy. The inner GridSearchCV picks C on the training folds
alone; the outer folds never see it. That costs 35x the compute of the sweep,
which at n=92 is seconds.
"""
import sys
import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold,
                                     cross_val_predict)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "scratchpad")
import probe
from pad import db as dbmod

GRID = {"logisticregression__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]}
db = dbmod.connect()
K_ALL = probe.key(db)
FAM = {r[0]: r[1] for r in db.execute(
    "SELECT id, variant_id FROM images WHERE variant_id IS NOT NULL")}
N = db.execute("SELECT COUNT(*) FROM images").fetchone()[0]

for attr in sys.argv[1:] or ["outline"]:
    K = K_ALL[attr]
    for model in ("naflex", "siglip2"):
        V = probe.vectors(db, sorted(K), model)
        ids = sorted(i for i in K if i in V)
        y = np.array([K[i] for i in ids])
        keep = np.isin(y, [v for v in set(y) if (y == v).sum() >= 5])
        ids = [i for i, k in zip(ids, keep) if k]
        y = y[keep]
        X = np.vstack([V[i] for i in ids]).astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        g = np.array([FAM.get(i, -i) for i in ids])
        inner = StratifiedGroupKFold(4, shuffle=True, random_state=1)
        m = GridSearchCV(make_pipeline(StandardScaler(),
                                       LogisticRegression(max_iter=5000)),
                         GRID, cv=inner, n_jobs=-1)
        P = cross_val_predict(m, X, y, groups=g, method="predict_proba",
                              cv=StratifiedGroupKFold(5, shuffle=True,
                                                      random_state=0),
                              params={"groups": g})
        pred, conf = np.array(sorted(set(y)))[P.argmax(1)], P.max(1)
        hit = pred == y
        maj = max((y == c).mean() for c in set(y))
        ci = binomtest(int(hit.sum()), len(y)).proportion_ci()
        b = int((hit & (y != max(set(y), key=lambda c: (y == c).sum()))).sum())
        c_ = int((~hit & (y == max(set(y), key=lambda c: (y == c).sum()))).sum())
        print(f"\n{attr} / {model}: n={len(y)} majority {maj:.3f}"
              f"  acc {hit.mean():.3f} [{ci.low:.3f}, {ci.high:.3f}]"
              + (f"  McNemar {b}/{c_} p={binomtest(b, b + c_).pvalue:.3f}"
                 if b + c_ else ""))
        for cov in (1.0, 0.75, 0.5, 0.25):
            k = max(5, int(round(cov * len(y))))
            thr = np.sort(conf)[::-1][k - 1]
            s = conf >= thr
            p = binomtest(int(hit[s].sum()), int(s.sum())).proportion_ci()
            print(f"    cov {s.mean():.2f} (thr {thr:.3f})  precision"
                  f" {hit[s].mean():.3f} [{p.low:.3f}, {p.high:.3f}]"
                  f"   {int(s.mean() * N):,d} rows")
