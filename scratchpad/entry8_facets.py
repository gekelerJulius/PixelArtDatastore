"""Entry 8's blocker: are `medium`, `perspective` and `style` worth the call?

§ 12b said the argument for keeping `attrs` on tier >=1 rows - where the merge
itself adds +0.023 [-0.034, +0.079] - rests on these three fields and nothing
else. Two questions, both answerable off stored columns with no card:

  1. degeneracy - a field that is one value everywhere carries nothing whether
     or not the call runs;
  2. recoverability - if a bag of wd-tagger tags and florence2's words already
     predicts the field out of fold, a cheaper pass can write it and the merge
     is not what was producing it.

Grouped by `variant_id`, because a recolour family shares its facets by
construction (variants.SHARED) and would otherwise leak across the fold.
"""
import collections, json, math, sys
import numpy as np
from pad import db as padb, attrs, bench
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

FIELDS = ("medium", "perspective", "style")
d = padb.connect()

rows = d.execute(
    "SELECT f.image_id, f.medium, f.perspective, f.style, i.width, i.height,"
    "       i.pixel_scale, i.n_colors, i.variant_id"
    "  FROM image_facets f JOIN images i ON i.id = f.image_id"
    " WHERE f.style IS NOT NULL").fetchall()
print(f"{len(rows)} faceted images", flush=True)

caps = collections.defaultdict(dict)
for iid, m, t in d.execute(
        "SELECT image_id, model, text FROM captions WHERE model<>'merged'"
        " AND image_id IN (SELECT image_id FROM image_facets"
        "                  WHERE style IS NOT NULL)"):
    caps[iid][m] = t or ""

def tier(r):
    """§ 12's tier: how many other captions share a content word with the
    top-ranked one, over the captioners the whole corpus has."""
    c = {m: t for m, t in caps[r["image_id"]].items()
         if m in ("florence2", "wd-tagger", "dataset", "qwen3-vl")}
    if not c:
        return None
    order = attrs.rank(max(r["width"], r["height"]) // max(1, r["pixel_scale"]))
    top = min(c, key=lambda m: order.index(m) if m in order else len(order))
    return bench.agreement(c[top], [t for m, t in c.items() if m != top])

tiers = {r["image_id"]: tier(r) for r in rows}
rows = [r for r in rows if tiers[r["image_id"]] is not None]

print("\n1. degeneracy - share of the commonest value, per tier")
print(f"{'field':<12} {'tier 0':>22} {'tier >=1':>22}")
for f in FIELDS:
    line = f"{f:<12}"
    for lo, hi in ((0, 0), (1, 99)):
        vals = [r[f] for r in rows if lo <= tiers[r["image_id"]] <= hi and r[f]]
        if not vals:
            line += f"{'-':>22}"
            continue
        c = collections.Counter(vals)
        top, n = c.most_common(1)[0]
        ent = -sum(v / len(vals) * math.log2(v / len(vals)) for v in c.values())
        line += f"  {n/len(vals):.3f} {top[:11]:<11} H={ent:.2f}"
    print(line)

print("\n2. recoverability out of fold, from tags + florence2 + image stats")
tags = dict(d.execute(
    "SELECT image_id, text FROM captions WHERE model='wd-tagger'"
    " AND image_id IN (SELECT image_id FROM image_facets WHERE style IS NOT NULL)"))
def text(r):
    i = r["image_id"]
    px = max(r["width"], r["height"]) // max(1, r["pixel_scale"])
    return (f"{tags.get(i,'')} {caps[i].get('florence2','')} "
            f"SZ{int(math.log2(max(px,1)))} NC{int(math.log2(max(r['n_colors'],1)))} "
            f"AR{round(r['width']/max(r['height'],1),1)}")

print(f"{'field':<12} {'n':>6} {'classes':>8} {'majority':>9} {'oof acc':>8}")
for f in FIELDS:
    keep = [r for r in rows if r[f]]
    lab = collections.Counter(r[f] for r in keep)
    # a class the fold cannot see twice is noise in a cross-validated accuracy
    lab = {k for k, v in lab.items() if v >= 20}
    keep = [r for r in keep if r[f] in lab]
    if len(lab) < 2:
        print(f"{f:<12} {len(keep):>6} {len(lab):>8} "
              f"{'1.000':>9} {'n/a - one class':>8}")
        continue
    X = [text(r) for r in keep]
    y = np.array([r[f] for r in keep])
    g = np.array([r["variant_id"] or -r["image_id"] for r in keep])
    m = make_pipeline(TfidfVectorizer(min_df=2, sublinear_tf=True),
                      LogisticRegression(max_iter=2000, C=2.0))
    p = cross_val_predict(m, X, y, cv=GroupKFold(5), groups=g, n_jobs=5)
    base = collections.Counter(y).most_common(1)[0][1] / len(y)
    print(f"{f:<12} {len(y):>6} {len(lab):>8} {base:>9.3f} {(p==y).mean():>8.3f}")
