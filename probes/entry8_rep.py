"""Entry 8's facet question, on the rows `attrs` is actually charged for.

The first pass of this ran over `image_facets` whole and one variant family -
2,000 recolours of the same abstract grid, all inheriting one answer - was 31%
of it, which is what a family-grouped fold was showing when it put every
positive of the commonest `style` value in a single test fold.  `attrs` runs
once per family (groups.rep) and the members inherit, so the honest denominator
is `inherited = 0`: the calls that were paid for.
"""
import collections, math
import numpy as np
from pad import db as padb, attrs, bench
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

d = padb.connect()
rows = d.execute(
    "SELECT f.image_id, f.medium, f.perspective, f.style, i.width, i.height,"
    "       i.pixel_scale, i.n_colors, coalesce(i.variant_id, -i.id) AS grp"
    "  FROM image_facets f JOIN images i ON i.id=f.image_id"
    " WHERE f.style IS NOT NULL AND f.inherited = 0").fetchall()
ids = {r["image_id"] for r in rows}
print(f"{len(rows)} images attrs was actually called on, "
      f"{len({r['grp'] for r in rows})} families", flush=True)

caps = collections.defaultdict(dict)
for iid, m, t in d.execute("SELECT image_id, model, text FROM captions"
                           " WHERE model<>'merged'"):
    if iid in ids:
        caps[iid][m] = t or ""

def tier(r):
    c = {m: t for m, t in caps[r["image_id"]].items()
         if m in ("florence2", "wd-tagger", "dataset", "qwen3-vl")}
    if not c:
        return None
    order = attrs.rank(max(r["width"], r["height"]) // max(1, r["pixel_scale"]))
    top = min(c, key=lambda m: order.index(m) if m in order else len(order))
    return bench.agreement(c[top], [t for m, t in c.items() if m != top])

t = {r["image_id"]: tier(r) for r in rows}
rows = [r for r in rows if t[r["image_id"]] is not None]
print(f"{sum(t[r['image_id']] == 0 for r in rows)} tier 0, "
      f"{sum(t[r['image_id']] >= 1 for r in rows)} tier >=1\n")

print("1. degeneracy - share of the commonest value, per tier")
print(f"{'field':<12}{'tier 0':>26}{'tier >=1':>26}")
for f in ("medium", "perspective", "style"):
    line = f"{f:<12}"
    for lo, hi in ((0, 0), (1, 99)):
        v = [r[f] for r in rows if lo <= t[r["image_id"]] <= hi and r[f]]
        c = collections.Counter(v)
        top, n = c.most_common(1)[0]
        ent = -sum(x/len(v) * math.log2(x/len(v)) for x in c.values())
        line += f"  {n/len(v):.3f} {top[:13]:<13} H={ent:.2f}"
    print(line)

def text(r):
    i = r["image_id"]
    px = max(r["width"], r["height"]) // max(1, r["pixel_scale"])
    return (f"{caps[i].get('wd-tagger','')} {caps[i].get('florence2','')} "
            f"SZ{int(math.log2(max(px,1)))} NC{int(math.log2(max(r['n_colors'],1)))} "
            f"AR{round(r['width']/max(r['height'],1),1)}")
X = [text(r) for r in rows]
g = np.array([r["grp"] for r in rows])
def fit(y, proba=False):
    m = make_pipeline(TfidfVectorizer(min_df=2, sublinear_tf=True),
                      LogisticRegression(max_iter=2000, C=2.0))
    kw = dict(cv=GroupKFold(5), groups=g, n_jobs=5)
    if proba:
        return cross_val_predict(m, X, y, method="predict_proba", **kw)[:, 1]
    return cross_val_predict(m, X, y, **kw)

print("\n2. recoverability out of fold, from tags + florence2 + image stats")
print(f"{'field':<12}{'n':>6}{'classes':>8}{'majority':>9}{'oof acc':>8}")
for f in ("medium", "perspective", "style"):
    keep = [r for r in rows if r[f]]
    lab = {k for k, v in collections.Counter(r[f] for r in keep).items() if v >= 20}
    keep = [r for r in rows if r[f] in lab]
    if len(lab) < 2:
        print(f"{f:<12}{len(keep):>6}{len(lab):>8}{1.0:>9.3f}     one class")
        continue
    idx = [i for i, r in enumerate(rows) if r[f] in lab]
    Xk, gk = [X[i] for i in idx], g[idx]
    y = np.array([rows[i][f] for i in idx])
    m = make_pipeline(TfidfVectorizer(min_df=2, sublinear_tf=True),
                      LogisticRegression(max_iter=2000, C=2.0))
    p = cross_val_predict(m, Xk, y, cv=GroupKFold(5), groups=gk, n_jobs=5)
    base = collections.Counter(y).most_common(1)[0][1] / len(y)
    print(f"{f:<12}{len(y):>6}{len(lab):>8}{base:>9.3f}{(p==y).mean():>8.3f}")

print("\n3. `style` word by word - what a cheaper pass would have to write")
words = collections.Counter(w for r in rows for w in set(r["style"].lower().split()))
print(f"{'word':<14}{'carries':>8}{'rate':>7}{'oof AUC':>9}")
for w, n in words.most_common(12):
    y = np.array([w in r["style"].lower().split() for r in rows], int)
    if not 0.02 < y.mean() < 0.98:
        print(f"{w:<14}{n:>8}{y.mean():>7.3f}   too one-sided")
        continue
    print(f"{w:<14}{n:>8}{y.mean():>7.3f}{roc_auc_score(y, fit(y, True)):>9.3f}")
