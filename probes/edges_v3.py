"""The v3 `edges` key, against the two footprints § 14ar said to split.

§ 14ar parked 189 v2 answers because 61% of the old `anti-aliased` class held
both an edge blend and a gradient, and predicted that the three-value card
separates them: `iso` (blend runs of 1-2 px, a boundary) should score
`anti-aliased`, `ramp` (long runs, an interior) should score
`soft shading only`, and `stats.aa` - their union - should only be a draw
order. That prediction is testable now the re-asks are back: this scores each
footprint against the class it was supposed to own, and against the other two.

Scores only, no fit: these are hand-written quantities, so an AUC over the key
is the whole measurement and there is nothing to hold out.
"""
import numpy as np
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

from pad import db as dbmod, util
from probes.aa_split import score

d = dbmod.connect()
rows = d.execute(
    "SELECT a.image_id id, a.value, i.clean_path, i.variant_id, s.aa"
    "  FROM attributes a JOIN images i ON i.id = a.image_id"
    "  JOIN stats s ON s.image_id = a.image_id"
    " WHERE a.attr='edges' AND i.clean_path IS NOT NULL").fetchall()
print(f"{len(rows)} answers with a clean file")

f = dict(util.tmap(lambda r: (r["id"], score(r["clean_path"])), rows))
rows = [r for r in rows if r["id"] in f]
iso = np.array([f[r["id"]][0] for r in rows])
ramp = np.array([f[r["id"]][1] for r in rows])
aa = np.array([r["aa"] for r in rows], float)
val = np.array([r["value"] for r in rows])
# one row per variant family: a recolour is the same edges answer twice
seen, keep = set(), []
for i, r in enumerate(rows):
    k = r["variant_id"] or -r["id"]
    keep.append(k not in seen)
    seen.add(k)
keep = np.array(keep)


def auc(y, p, n=2000):
    if y.sum() < 3 or (~y).sum() < 3:
        return "n/a"
    b = [roc_auc_score(*np.array([(a, c) for a, c in zip(y, p)])[
        np.random.randint(0, len(y), len(y))].T[[0, 1]]) for _ in range(n)]
    return (f"{roc_auc_score(y, p):.3f} "
            f"[{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]")


for name, m in (("all answers", np.ones(len(rows), bool)),
                ("one per family", keep),
                ("one per family, no unclear", keep & (val != "unclear"))):
    print(f"\n{name}: n={m.sum()}, "
          + ", ".join(f"{v} {(val[m] == v).sum()}" for v in sorted(set(val))))
    for cls in ("anti-aliased", "soft shading only", "hard pixels"):
        y = val[m] == cls
        if y.sum() < 3:
            continue
        print(f"  {cls:20s} iso {auc(y, iso[m]):26s}"
              f" ramp {auc(y, ramp[m]):26s} aa {auc(y, aa[m])}")

# the shippable half is a tail with a precision, not an AUC (§ 14af)
m = keep & (val != "unclear")
print("\nprecision at coverage, one per family, no unclear")
for name, s, cls, hi in (("iso >=", iso[m], "anti-aliased", True),
                         ("ramp >=", ramp[m], "soft shading only", True),
                         ("aa <=", aa[m], "hard pixels", False)):
    y = val[m] == cls
    o = np.argsort(-s if hi else s)
    print(f"  {name} for {cls} (base {y.mean():.3f})")
    for k in (10, 20, 40, 80, len(o)):
        if k > len(o):
            continue
        sel = o[:k]
        print(f"    n={k:3d} cut {s[sel][-1]:.4f}  precision {y[sel].mean():.3f}")

# § 14ap's cut, re-asked on the v3 key. It was shipped as "hard pixels" when
# the card had two values; the class it now names is the union of two.
m = keep & (val != "unclear")
for cut in (0.0, 0.0033):
    lo = val[m][aa[m] <= cut]
    n, k = len(lo), (lo != "anti-aliased").sum()
    print(f"\naa <= {cut}: n={n} cov {n/m.sum():.2f}, "
          + ", ".join(f"{v} {(lo == v).sum()}" for v in sorted(set(lo))))
    for cls in ("hard pixels", "not anti-aliased"):
        k = (lo == cls).sum() if cls == "hard pixels" else (lo != "anti-aliased").sum()
        print(f"  {cls:18s} {k}/{n} = {k/n:.3f} "
              f"{beta.interval(0.95, k + 0.5, n - k + 0.5)}")

# and the vectors, which were below chance on the two-value key (entry 30)
from probes import probe
ids = [r["id"] for r in rows]
SV, TG = probe.vectors(d, ids), probe.tags(d, ids)
sel = [i for i, r in enumerate(rows) if r["id"] in SV and val[i] != "unclear"]
X = np.vstack([SV[rows[i]["id"]] for i in sel])
X /= np.linalg.norm(X, axis=1, keepdims=True)
vocab = sorted({t for i in sel for t in TG.get(rows[i]["id"], ())
                if sum(t in TG.get(rows[j]["id"], ()) for j in sel) >= probe.MIN_TAG})
T = np.array([[t in TG.get(rows[i]["id"], ()) for t in vocab] for i in sel], np.float32)
F = np.array([[iso[i], ramp[i], aa[i]] for i in sel], np.float32)
y = val[sel]
g = [rows[i]["variant_id"] or -rows[i]["id"] for i in sel]
maj = max(set(y), key=list(y).count)
print(f"\n3-class probe, n={len(y)}, majority {maj} {(y == maj).mean():.3f}")
for name, Z in (("iso+ramp+aa", F), ("siglip2", X), ("tags", T),
                ("siglip2 + tags", np.hstack([X, T])),
                ("siglip2 + iso/ramp/aa", np.hstack([X, F]))):
    probe.score(Z, y, name, maj, g)

# a SEEN column ships as precision at a coverage against the 0.86 bar (§ 14af),
# not as accuracy, so the probe's own confidence orders the rows it answers
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

Z = np.hstack([X, T])
cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
mdl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
P = cross_val_predict(mdl, Z, y, cv=cv, groups=g, method="predict_proba")
cls = np.array(sorted(set(y)))
pred, conf = cls[P.argmax(1)], P.max(1)
o = np.argsort(-conf)
print("\nsiglip2 + tags, ordered by its own confidence")
for cov in (0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0):
    s = o[:int(cov * len(o))]
    hit = (pred[s] == y[s]).sum()
    print(f"  cov {cov:.2f} n={len(s):3d} conf>={conf[s][-1]:.3f}"
          f"  precision {hit/len(s):.3f} {beta.interval(0.95, hit + .5, len(s) - hit + .5)}"
          f"  answers " + " ".join(f"{c}:{(pred[s] == c).sum()}" for c in cls))

# half the key is the § 14ar re-asks, drawn aa-high first: if the probe only
# works there, the number is the worklist's and not the column's
was = np.array([bool(d.execute(
    "SELECT 1 FROM attributes WHERE image_id=? AND attr LIKE 'edges@%'",
    (rows[i]["id"],)).fetchone()) for i in sel])
for name, s in (("re-ask (edges@v1/v2)", was), ("fresh draw", ~was)):
    print(f"  {name:22s} n={s.sum():3d} acc {(pred[s] == y[s]).mean():.3f}"
          f"  majority {max((y[s] == c).mean() for c in cls):.3f}")

# Which half of `image_tags` carries it, and does that half exist corpus-wide?
# `source` is the scrape site's own tags (306,699 images); everything else in
# the view is qwen3-vl's `attrs` read of the same image, and attrs has run on
# 5,062. A feature the corpus does not have cannot ship a corpus column.
kinds = np.array([t.split(":")[0] for t in vocab])
for name, s in (("source tags only", kinds == "source"),
                ("attrs-derived only", kinds != "source")):
    print(f"  ({s.sum()} features)")
    probe.score(T[:, s], y, name, maj, g)
    probe.score(np.hstack([X, T[:, s]]), y, "siglip2 + " + name, maj, g)

# The provenance control, and it is not optional here: `source` is most of what
# separates this key. r/PixelArt is hard-pixel majority and opengameart is not,
# so a probe scored pooled collects that for free and reads as vision. What it
# has to beat is the *within-source* majority - the part it could not have got
# from a column `images` already holds.
src = np.array([d.execute("SELECT source FROM images WHERE id=?",
                          (rows[i]["id"],)).fetchone()[0] for i in sel])
loo = 0
for s in set(src):
    for c in cls:
        n_c = int(((src == s) & (y == c)).sum())
        for _ in range(n_c):
            cnt = {k: int(((src == s) & (y == k)).sum()) - (k == c) for k in cls}
            loo += max(cnt, key=cnt.get) == c
print(f"\nprovenance control, n={len(y)}")
print(f"  source alone (leave-one-out majority)  acc {loo/len(y):.3f}")
print(f"  siglip2 + tags                         acc {(pred == y).mean():.3f}")
for s in sorted(set(src), key=lambda s: -(src == s).sum()):
    m = src == s
    if m.sum() < 20:
        continue
    print(f"  {s:22s} n={m.sum():3d}  probe {(pred[m] == y[m]).mean():.3f}"
          f"  within-source majority {max((y[m] == c).mean() for c in cls):.3f}")

# ...and the same question of the coverage the column would actually ship at:
# if the confident half is the two sources a lookup already answers, the
# precision row is provenance with a threshold on it.
for cov in (0.2, 0.4):
    sl = o[:int(cov * len(o))]
    print(f"  cov {cov:.2f} composition " + "  ".join(
        f"{s2}:{(src[sl] == s2).sum()}" for s2 in sorted(set(src[sl]),
        key=lambda z: -(src[sl] == z).sum())[:4])
        + f"   corpus-wide those are {(src[sl] != 'reddit:PixelArt').mean():.0%} non-r/PixelArt")
