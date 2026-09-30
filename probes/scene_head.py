"""Entry 106's scene head, measured before it is built: a logistic on the
stored SigLIP2 vectors, trained on wd-tagger's `scenery` against its `simple
background` (no human label in the fit), scored on the owner's bg answers.

    .venv/bin/python probes/scene_head.py [per_class]

The human label is the newest `f:bg` answer: `scene` is 1, `right` is 0.
`wrong` is reported apart - before the two-step card (46fe1bf) a strike over
a sky was answered wrong, so an old wrong can be a scene. The tagger line is
not the test label, so the AUC is not circular; 10 of the 138 cards have one.
A second arm fits on the human answers alone, cross-fitted, as the floor the
weak labels have to beat.
"""
import sys

import numpy as np
sys.path.insert(0, ".")
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from pad import db as dbmod, dupes

PER = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
# `scenery` alone is stricter than the card's scene: a sprite on a sky over a
# ground strip is a scene to the owner and rarely `scenery` to the tagger
POS = sys.argv[2] if len(sys.argv) > 2 else "scenery"
rng = np.random.default_rng(0)
db = dbmod.connect()

newest = {}
for i, v in db.execute("SELECT image_id, value FROM answers WHERE task = 'f:bg' ORDER BY at"):
    newest[i] = v
held = set(newest)


def weak(pos, neg):
    tag = lambda t: f"(^|, )({t})(,|$)"
    return [r[0] for r in db.execute(
        "SELECT image_id FROM captions WHERE model = 'wd-tagger'"
        " AND text ~ ? AND text !~ ? ORDER BY random() LIMIT ?",
        (tag(pos), tag(neg), PER)) if r[0] not in held]


scene, canvas = weak(POS, "simple background"), weak("simple background", POS)
print(f"weak labels: {len(scene):,} {POS}, {len(canvas):,} simple background", flush=True)
want = scene + canvas + list(held)
ids, v = dupes.vectors(db, device="cpu",
                       where=f"image_id = ANY(ARRAY[{','.join(map(str, want))}]::bigint[])")
v = v.float().numpy()
at = {int(i): k for k, i in enumerate(ids)}
print(f"{len(ids):,} vectors", flush=True)

tr = [i for i in scene + canvas if i in at]
y = np.array([1] * sum(i in at for i in scene) + [0] * sum(i in at for i in canvas))
head = LogisticRegression(C=1.0, max_iter=2000).fit(v[[at[i] for i in tr]], y)

test = [i for i in held if i in at and newest[i] in ("scene", "right", "wrong")]
x = v[[at[i] for i in test]]
p = head.predict_proba(x)[:, 1]
lab = np.array([newest[i] for i in test])


def boot(yt, s, n=2000):
    r = np.random.default_rng(1)
    out = []
    for _ in range(n):
        k = r.integers(0, len(yt), len(yt))
        if yt[k].min() != yt[k].max():
            out.append(roc_auc_score(yt[k], s[k]))
    return roc_auc_score(yt, s), np.percentile(out, [2.5, 97.5])


def report(name, keep, s):
    yt = (lab[keep] == "scene").astype(int)
    a, (lo, hi) = boot(yt, s[keep])
    print(f"  {name}: {yt.sum()} scene / {len(yt) - yt.sum()} not, AUC {a:.3f} [{lo:.3f}, {hi:.3f}]")


print("weak-label head (tagger scenery vs simple background):")
report("scene vs right", lab != "wrong", p)
report("scene vs right+wrong", np.ones(len(lab), bool), p)
for t in (0.3, 0.5, 0.7):
    s, r = lab == "scene", lab == "right"
    print(f"  at p >= {t}: {int((p[s] >= t).sum())}/{s.sum()} scenes caught,"
          f" {int((p[r] >= t).sum())}/{r.sum()} right canvases lost")

# the floor: the same logistic on the owner's own answers, cross-fitted
keep = lab != "wrong"
xs, ys = x[keep], (lab[keep] == "scene").astype(int)
oof = np.zeros(len(ys))
for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(xs, ys):
    oof[b] = LogisticRegression(C=1.0, max_iter=2000).fit(xs[a], ys[a]).predict_proba(xs[b])[:, 1]
a, (lo, hi) = boot(ys, oof)
print(f"human-only head, 5-fold: AUC {a:.3f} [{lo:.3f}, {hi:.3f}]")
d = []
r = np.random.default_rng(2)
for _ in range(2000):
    k = r.integers(0, len(ys), len(ys))
    if ys[k].min() != ys[k].max():
        d.append(roc_auc_score(ys[k], p[keep][k]) - roc_auc_score(ys[k], oof[k]))
print(f"weak - human: {np.mean(d):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
for i in sorted(test, key=lambda i: -p[test.index(i)]):
    pi = p[test.index(i)]
    if (newest[i] == "scene") != (pi >= 0.5):
        print(f"    miss {i} {newest[i]} p={pi:.2f}")
