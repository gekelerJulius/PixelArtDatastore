"""Are two feature sets different, or the same answers twice? Paired, on the
same rows: an unpaired accuracy gap of 3 points over 92 rows is invisible."""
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

ATTR, MODELS = sys.argv[1], sys.argv[2:]
db = dbmod.connect()
K = probe.key(db)[ATTR]
FAM = {r[0]: r[1] for r in db.execute(
    "SELECT id, variant_id FROM images WHERE variant_id IS NOT NULL")}
V = {m: probe.vectors(db, sorted(K), m) for m in MODELS}
ids = sorted(i for i in K if all(i in V[m] for m in V))
y = np.array([K[i] for i in ids])
g = np.array([FAM.get(i, -i) for i in ids])
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
P = {}
for k, v in V.items():
    X = np.vstack([v[i] for i in ids]).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    P[k] = cross_val_predict(m, X, y, cv=StratifiedGroupKFold(5, shuffle=True,
                                                              random_state=0),
                             groups=g)

print(f"{ATTR}, n={len(ids)}")
for x, z in [(MODELS[i], MODELS[j]) for i in range(len(MODELS))
             for j in range(i + 1, len(MODELS))]:
    hx, hz = P[x] == y, P[z] == y
    bb, cc = int((hz & ~hx).sum()), int((hx & ~hz).sum())
    print(f"{x:8s} {hx.mean():.3f}  vs {z:8s} {hz.mean():.3f}   differ on"
          f" {int((P[x] != P[z]).sum()):3d}/{len(ids)} rows,"
          f" McNemar {bb}/{cc} p={binomtest(bb, bb + cc).pvalue:.3f}"
          if bb + cc else
          f"{x:8s} {hx.mean():.3f}  vs {z:8s} {hz.mean():.3f}   identical")
