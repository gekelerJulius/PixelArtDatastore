"""`dither` with the score-ordered deck: train on everything, score the draw.

The sub-deck is enriched on purpose (31% positives against the corpus 8%), so
its rows cannot go into a denominator. They can go into a *training* set: only
the evaluation has to be the unbiased draw. Out-of-fold predictions over all
answers, AUC reported on the pre-fix rows alone.
"""
import sys
import numpy as np
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "scratchpad")
import probe
from pad import db as dbmod

CUT = datetime(2026, 9, 7, 13, 50).timestamp()   # the deck fix; see § 14aj

d = dbmod.connect()
rows = d.execute(
    "SELECT a.image_id id, a.value, a.at, s.dither, i.variant_id"
    "  FROM attributes a JOIN images i ON i.id = a.image_id"
    "  JOIN stats s ON s.image_id = a.image_id"
    " WHERE a.attr='dither' AND a.value != 'unclear'").fetchall()
ids = [r["id"] for r in rows]
SV, TG = probe.vectors(d, ids), probe.tags(d, ids)
rows = [r for r in rows if r["id"] in SV]
y = np.array([r["value"] == "dithered" for r in rows])
un = np.array([r["at"] < CUT for r in rows])
g = [r["variant_id"] or -r["id"] for r in rows]
X = np.vstack([SV[r["id"]] for r in rows])
X /= np.linalg.norm(X, axis=1, keepdims=True)
vocab = sorted({t for r in rows for t in TG.get(r["id"], ())
                if sum(t in TG.get(q["id"], ()) for q in rows) >= probe.MIN_TAG})
T = np.array([[t in TG.get(r["id"], ()) for t in vocab] for r in rows], np.float32)
S = np.array([[r["dither"]] for r in rows], np.float32)

print(f"{len(y)} answers, {y.sum()} dithered; unbiased draw {un.sum()}"
      f" with {y[un].sum()} positives")
cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
for name, F in (("stats.dither", S), ("siglip2", X), ("tags", T),
                ("siglip2 + tags", np.hstack([X, T])),
                ("siglip2 + dither", np.hstack([X, S])),
                ("siglip2 + tags + dither", np.hstack([X, T, S]))):
    p = cross_val_predict(m, F, y, cv=cv, groups=g, method="predict_proba")[:, 1]
    b = [roc_auc_score(*np.array([(a, c) for a, c in zip(y[un], p[un])])[
        np.random.randint(0, un.sum(), un.sum())].T[[0, 1]])
        for _ in range(2000)]
    print(f"  {name:24s} AUC {roc_auc_score(y[un], p[un]):.3f}"
          f" [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"
          f"   (pooled {roc_auc_score(y, p):.3f})")
