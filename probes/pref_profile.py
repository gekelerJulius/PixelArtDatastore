"""What the owner's 4s and 5s have in common (2026-09-25): source, native size,
palette size, colours, rendering stats, tags - against the 1-3s.

Three readings, because each answers a different question:

  * `uniform`: the `pref` deck's cards (`pref_deck`, see
    probes/pref_deck_backfill.py). The only draw no model chose, so its 4-5
    vs rest contrast is the corpus's - but ~300 4-5s.
  * `all`: every scored card. Ten times the 4-5s, but 2,252 of them the old
    head's own top picks and 1,200 from gate decks drawn per source, so a
    share here is partly the deck's (§ 14em). Read it for what the uniform
    reading is too thin to see, never for a source mix.
  * `model`: a binary 4-5 head, logistic on SigLIP2 + medium's prompt cosines,
    fit on every card and Platt-calibrated on the uniform cards' out-of-fold
    scores, over a uniform sample of live non-member images. Each image counts
    with weight P(4-5) and the rest with 1 - P, which is E[feature | 4-5] when
    P is calibrated - the one reading that is both large and unbiased, as far
    as the head is right. Its out-of-fold AUC on the uniform cards is printed
    first so the reader knows how far that is.

    taskset -c 8-19 .venv/bin/python probes/pref_profile.py [SAMPLE]
"""
import colorsys
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod, medium, suspects, variants  # noqa: E402

SAMPLE = 100_000
SEED = 0
STATS = ("brightness", "contrast", "sat_mean", "colorfulness", "hue_conc",
         "edge_density", "entropy", "dom_share", "dither", "aa", "noise")


def labels(db):
    rows = db.execute(
        "SELECT f.image_id, f.value, split_part(d.value, ':', 1) = 'pref'"
        "  FROM image_facts f JOIN image_facts d ON d.image_id = f.image_id"
        "   AND d.attr = 'pref_deck' WHERE f.attr = 'pref'").fetchall()
    return ({i: v in ("4", "5") for i, v, _ in rows},
            {i for i, _, u in rows if u}, {i: v for i, v, _ in rows})


def features(db, ids, m):
    vec = suspects.vectors(db, ids)
    ids = [i for i in ids if i in vec]
    V = np.stack([vec[i] for i in ids]).astype(np.float32)
    return ids, medium._x({"text": np.asarray(m["text"], dtype=np.float32)}, V)


def head():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=0.01, class_weight="balanced", max_iter=3000))


def fit(db, lab, uni, m):
    """Out-of-fold scores by family, the calibrator fit on the uniform cards'
    OOF logit, and the head refit on everything."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    ids, X = features(db, sorted(lab), m)
    y = np.array([lab[i] for i in ids])
    fam = dict(db.execute("SELECT image_id, family FROM image_facets"
                          " WHERE image_id = ANY(?)", (ids,)))
    g = np.array([str(fam.get(i) or i) for i in ids])
    z = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        z[te] = head().fit(X[tr], y[tr]).decision_function(X[te])
    u = np.array([i in uni for i in ids])
    print(f"head: {len(y):,} cards, {y.sum():,} 4-5s; uniform {u.sum():,} cards,"
          f" {y[u].sum()} 4-5s ({y[u].mean():.3f})")
    print(f"  OOF AUC 4-5 vs rest: uniform {roc_auc_score(y[u], z[u]):.4f}"
          f"  pooled {roc_auc_score(y, z):.4f}")
    cal = LogisticRegression().fit(z[u, None], y[u])
    p = cal.predict_proba(z[u, None])[:, 1]
    top = p >= np.quantile(p, 0.9)
    print(f"  calibrated on uniform: mean P {p.mean():.3f} vs rate {y[u].mean():.3f};"
          f" top decile precision {y[u][top].mean():.3f}")
    return head().fit(X, y), cal


def sample(db, n):
    ids = [r[0] for r in db.execute(
        "SELECT i.id FROM images i WHERE i.state = 'live' AND i.clean_path IS NOT NULL"
        f" AND NOT {variants.member('i')}")]
    rng = np.random.default_rng(SEED)
    return sorted(rng.choice(ids, size=min(n, len(ids)), replace=False).tolist())


def rows(db, ids):
    out = {}
    q = (f"SELECT i.id, split_part(i.source, ':', 1), coalesce(i.native_w, i.width),"
         f" coalesce(i.native_h, i.height), i.pixel_scale,"
         f" coalesce(i.true_colors, i.n_colors), i.has_alpha, i.n_frames > 1,"
         f" coalesce(i.sheet, 0) > 0, s.true_palette, {', '.join('t.' + c for c in STATS)}"
         " FROM images i LEFT JOIN image_side s ON s.image_id = i.id"
         " LEFT JOIN image_stats t ON t.image_id = i.id WHERE i.id = ANY(?)")
    for k in range(0, len(ids), 20_000):
        for r in db.execute(q, (ids[k:k + 20_000],)):
            out[r[0]] = r[1:]
    tags = {}
    for k in range(0, len(ids), 20_000):
        for i, t in db.execute("SELECT image_id, tag FROM image_tags WHERE source = 'wd-tagger'"
                               " AND image_id = ANY(?)", (ids[k:k + 20_000],)):
            tags.setdefault(i, []).append(t)
    return out, tags


def hue(hexa):
    """A palette colour's family - by HSV, alpha 0 skipped (its RGB is junk)."""
    r, g, b, a = (int(hexa[k:k + 2], 16) for k in (1, 3, 5, 7))
    if a == 0:
        return None
    h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
    if v < 0.18:
        return "black"
    if s < 0.18:
        return "white" if v > 0.85 else "grey"
    if h < 0.04 or h >= 0.95:
        return "brown" if v < 0.55 else "red"
    if h < 0.11:
        return "brown" if v < 0.65 else "orange"
    for edge, name in ((0.19, "yellow"), (0.45, "green"), (0.54, "cyan"),
                       (0.72, "blue"), (0.83, "purple"), (0.95, "pink")):
        if h < edge:
            return name


BUCKETS = ((2, "2"), (4, "3-4"), (8, "5-8"), (16, "9-16"), (32, "17-32"),
           (64, "33-64"), (256, "65-256"), (10 ** 9, ">256"))
SIZES = ((16, "<=16"), (32, "17-32"), (64, "33-64"), (128, "65-128"), (256, "129-256"),
         (512, "257-512"), (10 ** 9, ">512"))


def bucket(x, table):
    return next(name for edge, name in table if x <= edge)


def profile(name, R, tags, w):
    """Weighted profile of the rows in `w` ({id: weight}) - a hard group is weight 1."""
    ids = [i for i in w if i in R]
    W = np.array([w[i] for i in ids])
    tot = W.sum()
    out = {"n": len(ids), "mass": tot}
    col = lambda k: np.array([R[i][k] if R[i][k] is not None else np.nan for i in ids], float)

    def share(keyf):
        c = Counter()
        for i, x in zip(ids, W):
            c[keyf(R[i])] += x
        return {k: v / tot for k, v in c.items()}
    out["source"] = share(lambda r: r[0])
    out["palette"] = share(lambda r: bucket(r[4] or 0, BUCKETS))
    out["size"] = share(lambda r: bucket(max(r[1], r[2]), SIZES))
    out["scale"] = share(lambda r: str(min(r[3], 8)) if r[3] < 8 else "8+")
    for k, key in ((5, "alpha"), (6, "animated"), (7, "sheet")):
        out[key] = sum(x for i, x in zip(ids, W) if R[i][k]) / tot
    for k, key in ((4, "colours"), (1, "w"), (2, "h")):
        out["med_" + key] = wq(col(k), W, 0.5)
    for j, s in enumerate(STATS):
        out[s] = wq(col(9 + j), W, 0.5)
    # colour families: each image's opaque palette as shares, averaged
    fams, hexes, pw = Counter(), Counter(), 0.0
    for i, x in zip(ids, W):
        pal = R[i][8]
        if not pal:
            continue
        h = [c for c in pal if not c.endswith("00")]
        fs = Counter(filter(None, (hue(c) for c in h)))
        n = sum(fs.values()) or 1
        for f, c in fs.items():
            fams[f] += x * c / n
        for c in {c[:7] for c in h}:
            hexes[c] += x
        pw += x
    out["hue"] = {k: v / pw for k, v in fams.items()}
    out["hex"] = {k: v / pw for k, v in hexes.items()}
    tw, tc = 0.0, Counter()
    for i, x in zip(ids, W):
        if i in tags:
            tw += x
            for t in tags[i]:
                tc[t] += x
    out["tags"] = {k: v / tw for k, v in tc.items()} if tw else {}
    out["tagged"] = tw
    print(f"  {name}: n={len(ids):,} mass={tot:,.0f}", flush=True)
    return out


def wq(x, w, q):
    s = ~np.isnan(x)
    x, w = x[s], w[s]
    if not len(x):
        return float("nan")
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, q * c[-1])])


def show(P, pairs):
    """Every block as hi | lo | lift, per reading."""
    def dist(key, order=None, top=None, floor=0.0):
        print(f"\n{key}")
        keys = order or sorted({k for a, b in pairs for k in (P[a][key] | P[b][key])},
                               key=lambda k: -P[pairs[-1][0]][key].get(k, 0))
        keys = [k for k in keys if max(P[a][key].get(k, 0) for a, _ in pairs) >= floor][:top]
        print(f"  {'':22s}" + "".join(f"{a:>24s}" for a, _ in pairs))
        for k in keys:
            print(f"  {str(k)[:22]:22s}" + "".join(
                f"{P[a][key].get(k, 0):8.3f} {P[b][key].get(k, 0):6.3f} "
                f"{lift(P[a][key].get(k, 0), P[b][key].get(k, 0)):7.2f}x " for a, b in pairs))
    print("\nblocks: 4-5 share | 1-3 share | lift, per reading")
    print(f"  {'n / mass':22s}" + "".join(f"{P[a]['mass']:8.0f} {P[b]['mass']:6.0f} {'':9s}"
                                          for a, b in pairs))
    dist("source", floor=0.005)
    dist("size", [n for _, n in SIZES])
    dist("scale", [str(k) for k in range(1, 8)] + ["8+"])
    dist("palette", [n for _, n in BUCKETS])
    dist("hue", ["black", "grey", "white", "brown", "red", "orange", "yellow", "green",
                 "cyan", "blue", "purple", "pink"])
    print(f"\nscalars (median; flags as share)")
    for k in ("med_colours", "med_w", "med_h", "alpha", "animated", "sheet") + STATS:
        print(f"  {k:22s}" + "".join(f"{P[a][k]:8.3f} {P[b][k]:6.3f} {'':9s}" for a, b in pairs))
    a, b = pairs[-1]
    for key, n in (("hex", 25), ("tags", 40)):
        cand = [k for k, v in P[a][key].items() if v >= 0.03]
        for tag, rev in (("over", True), ("under", False)):
            ks = sorted(cand + ([k for k, v in P[b][key].items() if v >= 0.03] if not rev else []),
                        key=lambda k: lift(P[a][key].get(k, 0), P[b][key].get(k, 0)),
                        reverse=rev)
            ks = list(dict.fromkeys(ks))[:n]
            print(f"\n{key} {tag}-represented in 4-5 ({a}, share >= 3%): 4-5 | 1-3 | lift"
                  + "".join(f" | {x} lift" for x, _ in pairs[:-1]))
            for k in ks:
                print(f"  {k:30s} {P[a][key].get(k, 0):.3f} {P[b][key].get(k, 0):.3f}"
                      f" {lift(P[a][key].get(k, 0), P[b][key].get(k, 0)):6.2f}x"
                      + "".join(f"  {lift(P[x][key].get(k, 0), P[y][key].get(k, 0)):6.2f}x"
                                for x, y in pairs[:-1]))


def lift(a, b):
    return (a + 1e-3) / (b + 1e-3)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else SAMPLE
    db = dbmod.connect()
    m = medium.load(sorted(medium.models())[-1])
    lab, uni, raw = labels(db)
    mdl, cal = fit(db, lab, uni, m)
    ids = sample(db, n)
    print(f"sample: {len(ids):,} live non-member images", flush=True)
    got, P = [], []
    for k in range(0, len(ids), 20_000):
        part, X = features(db, ids[k:k + 20_000], m)
        P.append(cal.predict_proba(mdl.decision_function(X)[:, None])[:, 1])
        got += part
        print(f"  scored {k + 20_000:,}/{len(ids):,}", flush=True)
    P = np.concatenate(P)
    np.savez("probes/pref_profile.npz", ids=np.array(got), p=P)
    print(f"  mean P(4-5) {P.mean():.3f}; >=0.5 on {(P >= 0.5).mean():.3f}")
    R, tags = rows(db, sorted(set(got) | set(lab)))
    hi = lambda s: {i: 1.0 for i in s if lab[i]}
    lo = lambda s: {i: 1.0 for i in s if not lab[i] and raw[i] != "notpix"}
    Pr = {"uniform 4-5": profile("uniform 4-5", R, tags, hi(uni)),
          "uniform 1-3": profile("uniform 1-3", R, tags, lo(uni)),
          "all 4-5": profile("all 4-5", R, tags, hi(lab)),
          "all 1-3": profile("all 1-3", R, tags, lo(lab)),
          "model 4-5": profile("model 4-5", R, tags, dict(zip(got, P))),
          "model rest": profile("model rest", R, tags, dict(zip(got, 1 - P)))}
    show(Pr, [("uniform 4-5", "uniform 1-3"), ("all 4-5", "all 1-3"), ("model 4-5", "model rest")])


if __name__ == "__main__":
    main()
