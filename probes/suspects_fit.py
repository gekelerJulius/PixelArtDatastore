"""Entry 43: one outlier axis against a logistic over all of them, held out.

Reads the answered `reject_suspect` pilot deck - the cards' own snapshots, so
the images the deck retired are still in it. Label 1 = the person rejected it.
Both scorers are fitted inside each training fold (the axis *and* its sign are
chosen there), scored on the held-out fold, and the out-of-fold scores are
pooled into one AUC and a precision over the top of the ranking. Repeated with
shuffled folds, so the spread says how much of the gap is fold luck.

The deck is stratified over tails, so these are rankings on the deck and not
corpus precisions: a rule's precision is what `pad suspects --certify` reads.

`--corpus` then sizes the fire sets before a certify cohort spends 92 labels on
one: the logistic fitted on every card, scored over the population `suspects`
defines rules on, per threshold - and how many of the images a person *kept*
in `/label?q=rejectlike` it fires on. Only the keeps: that deck's rejects were
retired with their stats rows, so it gives a floor on false positives, not a
precision. About 25 minutes on cores 8-19 (the nearest-reject pass).

    env -u PYTHONPATH .venv/bin/python -m probes.suspects_fit [--corpus]
"""
import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pad import db as dbmod
from pad import suspects

REPEATS, FOLDS, TOP = 50, 5, (10, 20, 30)

db = dbmod.connect()
rows = db.execute(
    "SELECT p.value, v.ok FROM image_probes p"
    " JOIN verdicts v ON v.image_id = p.image_id AND v.model = ?1 WHERE p.attr = ?1",
    (suspects.ATTR,)).fetchall()
cards = [json.loads(v) for v, _ in rows]
y = np.array([ok == 0 for _, ok in rows], int)
names = sorted(cards[0]["z"]) + ["cos"]
X = np.nan_to_num(np.array([[c["z"][n] for n in names[:-1]] + [c["cos"]] for c in cards]))
print(f"{len(y)} cards, {y.sum()} rejected, {len(names)} features")


def best_axis(Xt, yt):
    """(column, sign) with the highest training AUC."""
    return max(((j, s) for j in range(X.shape[1]) for s in (1, -1)),
               key=lambda js: roc_auc_score(yt, js[1] * Xt[:, js[0]]))


def precision_at(score, k):
    return y[np.argsort(-score)[:k]].mean()


res = {"axis": [], "logistic": []}
picked = {}
for rep in range(REPEATS):
    oof = {m: np.zeros(len(y)) for m in res}
    for tr, te in StratifiedKFold(FOLDS, shuffle=True, random_state=rep).split(X, y):
        j, s = best_axis(X[tr], y[tr])
        picked[names[j], s] = picked.get((names[j], s), 0) + 1
        oof["axis"][te] = s * X[te, j]
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[tr], y[tr])
        oof["logistic"][te] = lr.predict_proba(X[te])[:, 1]
    for m in res:
        res[m].append([roc_auc_score(y, oof[m])] + [precision_at(oof[m], k) for k in TOP])
    deck = oof["logistic"] / REPEATS + (deck if rep else 0)

print(f"\nout-of-fold, {REPEATS} x {FOLDS}-fold (mean [p5, p95]):")
print(f"  {'':9} {'AUC':>21}" + "".join(f"{'prec@' + str(k):>21}" for k in TOP))
for m, r in res.items():
    r = np.array(r)
    print(f"  {m:9}" + "".join(f"  {c.mean():.3f} [{np.percentile(c, 5):.3f}, {np.percentile(c, 95):.3f}]"
                              for c in r.T))
d = np.array(res["logistic"])[:, 0] - np.array(res["axis"])[:, 0]
print(f"  logistic - axis AUC: {d.mean():+.3f} [{np.percentile(d, 5):+.3f}, {np.percentile(d, 95):+.3f}]")
print("\naxis chosen per training fold:",
      ", ".join(f"{n}{'+' if s > 0 else '-'} x{c}" for (n, s), c in sorted(picked.items(), key=lambda kv: -kv[1])))

full = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)
coef = full[-1].coef_[0]
print("\nlogistic on all cards, standardised coefficients:")
for j in np.argsort(-abs(coef)):
    print(f"  {names[j]:14} {coef[j]:+.2f}")

if "--corpus" not in sys.argv:
    sys.exit()

ids, z, znames, raw, near, ok = suspects._features(db, suspects.freeze(db))
cos = np.array([near.get(int(i), (np.nan, ""))[0] for i in ids])
C = np.nan_to_num(np.column_stack([z[:, [znames.index(n) for n in names[:-1]]], cos]))
p = np.full(len(ids), -1.0)
p[ok] = full.predict_proba(C[ok])[:, 1]
kept = {i for i, in db.execute("SELECT image_id FROM verdicts WHERE model = 'reject_like' AND ok = 1")}
keep = np.isin(ids, list(kept))
print(f"\n{ok.sum():,} images in the rule population; {(keep & ok).sum()} reject_like keeps among them")
print(f"  {'rule':22} {'fires':>9} {'rl keeps':>9}   deck cards above (out-of-fold mean score)")
for t in (0.5, 0.8, 0.9, 0.95, 0.99):
    f = p >= t
    print(f"  {'logistic>=' + str(t):22} {f.sum():>9,} {(f & keep).sum():>9}   {(deck >= t).sum()} cards, {y[deck >= t].sum()} rejected")
f = ok & (raw[:, znames.index("dom_share")] >= 1.0)
d = np.array([(c["raw"]["dom_share"] or 0) >= 1.0 for c in cards])
print(f"  {'dom_share==1 (raw)':22} {f.sum():>9,} {(f & keep).sum():>9}   {d.sum()} cards, {y[d].sum()} rejected")
