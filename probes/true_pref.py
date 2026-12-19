"""Does the taste model already find true pixel art? (§ 14fq)

Scores the medium card's post-TRUE_SINCE answers, true pixel art against the
rest, with (a) the stored `pref_pred`, (b) `pref.model` refit on every taste
score, and (c) a balanced logistic on 4-5 against 1-3. None of them trained on
these images: no medium-answered image has a taste score.
"""

from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pad import db as dbmod, medium, pref, suspects

db = dbmod.connect()
rows = db.execute(
    "SELECT DISTINCT ON (a.image_id) a.image_id, a.value, f.value::float FROM answers a"
    " JOIN image_facts f ON f.image_id = a.image_id AND f.attr = 'pref_pred'"
    " WHERE a.task = 'medium' AND a.at >= ? ORDER BY a.image_id, a.at DESC, a.id DESC",
    (medium.TRUE_SINCE,)).fetchall()
print(Counter(v for _, v, _ in rows))
for v in (medium.TRUE, medium.PIXEL, medium.BORDER, medium.NOTPIX):
    s = [p for _, k, p in rows if k == v]
    print(f"  {v}: {len(s)} pref_pred quartiles {np.round(np.percentile(s, [25, 50, 75]), 2)}")

X, y, _, _ = pref.data(db)
ridge = pref.model().fit(X, y, ridgecv__sample_weight=pref.weights(y))
logi = make_pipeline(StandardScaler(), LogisticRegressionCV(
    Cs=8, max_iter=3000, class_weight="balanced")).fit(X, y >= 4)

ids = [i for i, _, _ in rows]
vec = suspects.vectors(db, ids)
keep = [j for j, i in enumerate(ids) if i in vec]
m = medium.load(sorted(medium.models())[-1])
Xt = medium._x({"text": np.asarray(m["text"], dtype=np.float32)},
               np.stack([vec[ids[j]] for j in keep]).astype(np.float32))
yt = np.array([rows[j][1] == medium.TRUE for j in keep])
arms = {"stored pref_pred": np.array([rows[j][2] for j in keep]),
        "ridge 1-5 refit": ridge.predict(Xt), "logistic 4-5 vs rest": logi.predict_proba(Xt)[:, 1]}

rng = np.random.default_rng(0)
boots = [ix for ix in (rng.integers(0, len(yt), len(yt)) for _ in range(2000))
         if yt[ix].any() and not yt[ix].all()]
print(f"n {len(yt)}, {int(yt.sum())} true")
for k, s in arms.items():
    b = [roc_auc_score(yt[ix], s[ix]) for ix in boots]
    print(f"  {k}: AUC {roc_auc_score(yt, s):.4f} {np.round(np.percentile(b, [2.5, 97.5]), 4)}")
a, c = arms["ridge 1-5 refit"], arms["logistic 4-5 vs rest"]
d = [roc_auc_score(yt[ix], c[ix]) - roc_auc_score(yt[ix], a[ix]) for ix in boots]
print(f"  logistic - ridge: {roc_auc_score(yt, c) - roc_auc_score(yt, a):+.4f}"
      f" {np.round(np.percentile(d, [2.5, 97.5]), 4)}")
