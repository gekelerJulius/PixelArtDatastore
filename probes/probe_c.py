"""C sweep. d=1152 against n=92 with C=1.0 is an unregularised fit in disguise:
every earlier number here used the sklearn default and nobody checked it."""
import sys
import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "scratchpad")
import probe
from pad import db as dbmod

ATTR = sys.argv[1] if len(sys.argv) > 1 else "outline"
db = dbmod.connect()
K = probe.key(db)[ATTR]
FAM = {r[0]: r[1] for r in db.execute(
    "SELECT id, variant_id FROM images WHERE variant_id IS NOT NULL")}
for model in sys.argv[2:] or ["naflex", "siglip2"]:
    V = probe.vectors(db, sorted(K), model)
    ids = sorted(i for i in K if i in V)
    y = np.array([K[i] for i in ids])
    keep = np.isin(y, [v for v in set(y) if (y == v).sum() >= 5])
    ids = [i for i, k in zip(ids, keep) if k]
    y = y[keep]
    X = np.vstack([V[i] for i in ids]).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    g = np.array([FAM.get(i, -i) for i in ids])
    maj = max((y == c).mean() for c in set(y))
    print(f"\n{ATTR} / {model}: n={len(y)} majority {maj:.3f}")
    for C in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=5000, C=C))
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
        P = cross_val_predict(m, X, y, cv=cv, groups=g, method="predict_proba")
        pred = np.array(sorted(set(y)))[P.argmax(1)]
        conf, hit = P.max(1), pred == y
        ci = binomtest(int(hit.sum()), len(y)).proportion_ci()
        # precision on the half it is surest of: the number that decides
        # whether an abstaining column is worth more than no column
        s = conf >= np.median(conf)
        print(f"  C={C:<6g} acc {hit.mean():.3f} [{ci.low:.3f}, {ci.high:.3f}]"
              f"   top-50% precision {hit[s].mean():.3f}"
              f"   mean conf {conf.mean():.3f}")
