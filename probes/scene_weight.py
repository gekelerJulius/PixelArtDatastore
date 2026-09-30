"""How much should the owner's f:bg answers weigh in `bg.scene_fit` beside the
tagger's 40k weak labels? Each weight is cross-fitted 5-fold on the answers:
a fold is scored by a head fitted on the weak labels plus the other four folds.

    .venv/bin/python probes/scene_weight.py
"""
import sys

import numpy as np
sys.path.insert(0, ".")
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from pad import db as dbmod, bg, suspects

db = dbmod.connect()
ids, y = bg.scene_data(db)
newest = {}
for i, v in db.execute("SELECT image_id, value FROM answers WHERE task = 'f:bg' ORDER BY at"):
    newest[i] = v
hum = [i for i, v in newest.items() if v in ("scene", "right")]
got = suspects.vectors(db, ids + hum)
keep = [k for k, i in enumerate(ids) if i in got]
Xw, yw = np.stack([got[ids[k]] for k in keep]), y[keep]
hum = [i for i in hum if i in got]
Xh, yh = np.stack([got[i] for i in hum]), np.array([int(newest[i] == "scene") for i in hum])
print(f"{len(yw):,} weak, {len(yh)} answers ({yh.sum()} scene)", flush=True)

folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(Xh, yh))
oof = {}
for hw in (0, 1, 10, 30, 100, 300):
    o = np.zeros(len(yh))
    for a, b in folds:
        m = bg.scene_fit(np.vstack([Xw, Xh[a]]), np.r_[yw, yh[a]],
                         np.r_[np.ones(len(yw)), np.full(len(a), float(hw))])
        o[b] = m.predict_proba(Xh[b])[:, 1]
    oof[hw] = o
r = np.random.default_rng(1)
boots = [k for k in (r.integers(0, len(yh), len(yh)) for _ in range(2000)) if yh[k].min() != yh[k].max()]
for hw, o in oof.items():
    d = [roc_auc_score(yh[k], o[k]) - roc_auc_score(yh[k], oof[0][k]) for k in boots]
    print(f"  human weight {hw:>3}: AUC {roc_auc_score(yh, o):.3f}, vs weak only"
          f" {np.mean(d):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}],"
          f" at 0.5: {int((o[yh == 1] >= .5).sum())}/{yh.sum()} scenes,"
          f" {int((o[yh == 0] >= .5).sum())}/{(yh == 0).sum()} canvases lost", flush=True)
