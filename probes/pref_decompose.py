"""Entry 69: what the single taste number is made of, and whether it is ambiguous.

Three readings, all read-only over the store:

  * the deployed head's partial dependence on each `attrs` facet, read through
    `image_facets` (never `images`), over the images that have facets;
  * facet coverage on the labelled cards, which is the entry's premise;
  * entry 68's self-agreement on the taste card - the same image scored twice,
    read as mean |second - first| against the entry's 0.5 yardstick.

The head is `pad/pref.py`'s inverse-frequency-weighted ridge (§ 14el), scored
out-of-fold by variant family, because § 14em showed a pooled number on this
deck reads the deck and not the head.

    .venv/bin/python -m probes.pref_decompose
"""
import collections
import json
import sys

import numpy as np

from pad import db as dbmod
from pad.pref import model, weights
from pad.util import ci

SEED = 0
MIN = 30          # a facet value needs this many rows before its mean is quoted
YARD = 0.5        # entry 68's yardstick: above this the scale is finer than the judgement
SCALE = 4.0       # the 1-5 range, the denominator the mean |diff| is a fraction of
FACETS = ("style", "medium", "perspective", "time_of_day", "setting", "mood",
          "objects", "characters", "items", "scenery")
LISTS = ("objects", "characters", "items", "scenery")
BULK = ("bulk:", "rescore:sdgundam")


def boot(vals, n=10_000, seed=SEED):
    """Bootstrap CI on the mean of `vals`."""
    x = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    m = np.array([x[rng.integers(len(x), size=len(x))].mean() for _ in range(n)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def spread(codes, y, k, n=10_000, seed=SEED):
    """Bootstrap CI on (max - min) of the per-value means, over values with at
    least MIN rows in the resample."""
    x = np.asarray(y, dtype=np.float64)
    c = np.asarray(codes)
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for j in range(n):
        idx = rng.integers(len(x), size=len(x))
        cnt = np.bincount(c[idx], minlength=k)
        tot = np.bincount(c[idx], weights=x[idx], minlength=k)
        ok = cnt >= MIN
        if ok.sum() < 2:
            out[j] = np.nan
            continue
        mu = tot[ok] / cnt[ok]
        out[j] = mu.max() - mu.min()
    good = out[~np.isnan(out)]
    if not len(good):
        return float("nan"), float("nan")
    return float(np.percentile(good, 2.5)), float(np.percentile(good, 97.5))


def r2(codes, y, k, n=10_000, seed=SEED):
    """Bootstrap CI on the share of `y`'s variance the facet explains (one-way
    ANOVA), over rows in values with at least MIN rows."""
    x = np.asarray(y, dtype=np.float64)
    c = np.asarray(codes)
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for j in range(n):
        idx = rng.integers(len(x), size=len(x))
        cc, xx = c[idx], x[idx]
        cnt = np.bincount(cc, minlength=k)
        tot = np.bincount(cc, weights=xx, minlength=k)
        ok = cnt >= MIN
        keep = ok[cc]
        if keep.sum() < MIN * 2:
            out[j] = np.nan
            continue
        mu = np.zeros(k)
        mu[ok] = tot[ok] / cnt[ok]
        sse = ((xx[keep] - mu[cc[keep]]) ** 2).sum()
        sst = ((xx[keep] - xx[keep].mean()) ** 2).sum()
        out[j] = 1 - sse / sst if sst > 0 else np.nan
    good = out[~np.isnan(out)]
    if not len(good):
        return float("nan"), float("nan")
    return float(np.percentile(good, 2.5)), float(np.percentile(good, 97.5))


# ------------------------------------------------------------------ the store

def cards(db):
    """(ids, X, y, groups) over every answered `pref` card the head trains on.
    This is `pref.data`'s population with the ids kept, because a facet join
    needs them and `pref.data` returns features only."""
    from pad import answers, medium, suspects
    lab = {}
    for i, v in db.execute("SELECT image_id, value FROM image_facts WHERE attr='pref'"
                           " AND value IN ('1','2','3','4','5') AND " + answers.NOT_BULK):
        lab[i] = float(v)
    ids = sorted(lab)
    vec = suspects.vectors(db, ids)
    ids = [i for i in ids if i in vec]
    V = np.stack([vec[i] for i in ids]).astype(np.float32)
    m = medium.load(sorted(medium.models())[-1])
    X = medium._x({"text": np.asarray(m["text"], dtype=np.float32)}, V)
    y = np.array([lab[i] for i in ids])
    fam = dict(db.execute("SELECT image_id, family FROM image_facets"
                          " WHERE image_id = ANY(?)", (ids,)))
    g = np.array([str(fam.get(i) or i) for i in ids])
    print(f"  {len(ids):,} labelled cards, {len(set(g.tolist()))} families", flush=True)
    return ids, X, y, g


def facets(db, ids):
    """{image_id: {facet: value}} read through `image_facets`, inheritance
    included. `None` means the facet was never answered for that image."""
    rows = db.execute("SELECT image_id, " + ", ".join(FACETS)
                      + " FROM image_facets WHERE image_id = ANY(?)", (sorted(ids),))
    return {r["image_id"]: {f: r[f] for f in FACETS} for r in rows}


def head_oof(X, y, g):
    """The deployed head, out-of-fold by variant family."""
    from sklearn.model_selection import GroupKFold
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        mdl = model("ridge").fit(X[tr], y[tr], ridgecv__sample_weight=weights(y[tr]))
        pred[te] = np.clip(mdl.predict(X[te]), 1, 5)
    return pred


# ------------------------------------------------------------------- readings

def code(F, name, ids):
    """(codes, k, names, ids that carry the facet). A list facet is read as
    non-empty / empty: its 1,515 distinct JSON arrays are not a grouping."""
    vals = []
    keep = []
    for i in ids:
        v = F[i].get(name)
        if v is None:
            continue
        if name in LISTS:
            try:
                v = "non-empty" if json.loads(v) else "empty"
            except ValueError:
                continue
        vals.append(v)
        keep.append(i)
    names = sorted(set(vals))
    idx = {v: j for j, v in enumerate(names)}
    return np.array([idx[v] for v in vals]), len(names), names, keep


def sizes(db, ids):
    """{image_id: longest side in drawn pixels}, through `facets.drawn`."""
    from pad import facets
    return {r["id"]: facets.drawn(r) for r in db.execute(
        "SELECT id, native_w, width, native_h, height, pixel_scale FROM images"
        " WHERE id = ANY(?)", (sorted(ids),))}


def resid(P, S, ids):
    """The head's score with drawn size regressed out. A facet that moves the
    ordering only because a bigger sprite has more to look at is a size proxy,
    not a taste axis, and the residual is what separates the two."""
    x = np.array([np.log(max(S[i], 1)) for i in ids])
    y = np.array([P[i] for i in ids])
    b = np.polyfit(x, y, 1)
    return dict(zip(ids, y - np.polyval(b, x)))


def decompose(name, ids, F, P, S, R):
    """Per-facet-value mean head score with its interval, over the rows that
    carry the facet, plus the same reading on the size-adjusted score."""
    c, k, names, have = code(F, name, ids)
    if k == 0:
        print(f"  {name}: no row carries it")
        return
    y = np.array([P[i] for i in have])
    z = np.array([R[i] for i in have])
    lo, hi = r2(c, y, k)
    rlo, rhi = r2(c, z, k)
    print(f"  {name}: {len(have)} rows, {k} values, explains"
          f" {max(0.0, lo):.3f} [{lo:.3f}, {hi:.3f}] of the head's score variance,"
          f" {max(0.0, rlo):.3f} [{rlo:.3f}, {rhi:.3f}] of the size-adjusted score",
          flush=True)
    cnt = collections.Counter(c.tolist())
    sz = np.array([S[i] for i in have])
    rows = []
    for j, v in enumerate(names):
        n = cnt[j]
        if n < MIN:
            continue
        m = y[c == j]
        a, b = boot(m)
        rows.append((v, n, float(m.mean()), a, b, float(m.std()),
                     float(np.median(sz[c == j]))))
    for v, n, m, a, b, sd, szm in sorted(rows, key=lambda r: -r[2]):
        print(f"    {v[:34]:34} n={n:5d}  mean {m:.3f} [{a:.3f}, {b:.3f}]  sd {sd:.3f}"
              f"  median {szm:5.0f}px")
    if len(rows) < 2:
        print(f"    fewer than two values reach n={MIN}: no spread to quote")
        return
    lo, hi = spread(c, y, k)
    top = max(rows, key=lambda r: r[2])
    bot = min(rows, key=lambda r: r[2])
    print(f"    spread across values: {top[2] - bot[2]:.3f} [{lo:.3f}, {hi:.3f}]"
          f"  ({top[0][:26]} vs {bot[0][:26]})")


def selfagreement(db):
    """Entry 68's test: the same taste card answered twice, blind. Bulk verdicts
    are out - `bulk:sdgundam` wrote 112,735 scores unseen and `rescore:sdgundam`
    re-scores them, so a pair across the two measures a bulk verdict against a
    real judgement, not a person against themself."""
    rows = db.execute("SELECT image_id, value, at, deck FROM answers WHERE task = 'f:pref'"
                      " AND other_id IS NULL ORDER BY at, id").fetchall()
    by = collections.defaultdict(list)
    for r in rows:
        by[r["image_id"]].append(r)
    pairs = [(v[0], v[1]) for v in by.values() if len(v) > 1]
    clean = [(a, b) for a, b in pairs
             if not any(str(d["deck"]).startswith(s) for d in (a, b) for s in BULK)]
    NUM = {"1": 1.0, "2": 2.0, "3": 3.0, "4": 4.0, "5": 5.0, "notpix": 0.0}
    n = len(clean)
    print(f"  {len(pairs)} pref keys answered twice; {n} pairs of real judgements,"
          f" {len(pairs) - n} across a bulk verdict", flush=True)
    if not n:
        return
    d = np.array([abs(NUM[b["value"]] - NUM[a["value"]]) for a, b in clean])
    lo, hi = boot(d)
    k = int((d == 0).sum())
    a_lo, a_hi = ci(k, n)
    ge1 = int((d >= 1).sum())
    ge2 = int((d >= 2).sum())
    down = sum(1 for a, b in clean if NUM[b["value"]] < NUM[a["value"]])
    up = sum(1 for a, b in clean if NUM[b["value"]] > NUM[a["value"]])
    print(f"  mean |second - first| {d.mean():.3f} [{lo:.3f}, {hi:.3f}]"
          f" = {d.mean() / YARD:.1%} of the {YARD} yardstick,"
          f" {d.mean() / SCALE:.1%} of the 1-5 range")
    print(f"  exact agreement {k}/{n} [{a_lo:.3f}, {a_hi:.3f}]"
          f"  moves >=1 {ge1}/{n} [{ci(ge1, n)[0]:.3f}, {ci(ge1, n)[1]:.3f}]"
          f"  moves >=2 {ge2}/{n} [{ci(ge2, n)[0]:.3f}, {ci(ge2, n)[1]:.3f}]")
    print(f"  direction: {down} lower, {up} higher, {k} unchanged")
    print(f"  decks: {dict(collections.Counter(str(b['deck']) for a, b in clean))}")


def main():
    from pad import medium, suspects

    db = dbmod.connect()
    ids, X, y, g = cards(db)
    labelled = set(ids)

    # 1. the entry's premise: do the labelled cards have facets?
    F = facets(db, ids)
    have = [i for i in ids if F[i]["style"] is not None]
    lo, hi = ci(len(have), len(ids))
    print(f"\nfacet coverage on the labelled cards: {len(have)} of {len(ids)}"
          f" [{lo:.5f}, {hi:.5f}]", flush=True)

    # 2. the head's partial dependence, on the population that has facets. Every
    # score here is out-of-sample: the faceted rows are not labelled.
    attrs = [r[0] for r in db.execute("SELECT DISTINCT image_id FROM image_facts"
                                      " WHERE source = 'attrs'")]
    Ff = facets(db, attrs)
    faceted = [i for i in attrs if Ff[i]["style"] is not None and i not in labelled]
    print(f"faceted population: {len(faceted)} images, none labelled"
          f" ({len(attrs)} attrs rows, {len(attrs) - len(faceted)} labelled)", flush=True)
    got = suspects.vectors(db, faceted)
    faceted = [i for i in faceted if i in got]
    V = np.stack([got[i] for i in faceted]).astype(np.float32)
    m = medium.load(sorted(medium.models())[-1])
    Xf = medium._x({"text": np.asarray(m["text"], dtype=np.float32)}, V)
    mdl = model("ridge").fit(X, y, ridgecv__sample_weight=weights(y))
    p = np.clip(mdl.predict(Xf), 1, 5)
    P = dict(zip(faceted, p))
    print(f"  head score on the faceted population: mean {np.mean(p):.3f}"
          f" sd {np.std(p):.3f}", flush=True)

    # the size the facets are most likely to be a proxy for: a bigger sprite has
    # more to look at, and `characters`/`scenery` both track it.
    S = sizes(db, faceted)
    R = resid(P, S, faceted)
    b = np.polyfit(np.array([np.log(max(S[i], 1)) for i in faceted]),
                   np.array([P[i] for i in faceted]), 1)
    print(f"  head score against drawn size: {b[0]:.3f} points per log-px"
          f" (median {np.median(list(S.values())):.0f}px)", flush=True)

    print("\nper-facet decomposition of the head's score:", flush=True)
    for name in FACETS:
        decompose(name, faceted, Ff, P, S, R)

    print("\nentry 68's self-agreement on the taste card:", flush=True)
    selfagreement(db)

    # 3. the spread the single number leaves unresolved, on the labelled cards.
    oof = head_oof(X, y, g)
    r = np.abs(oof - y)
    lo, hi = boot(r)
    print(f"\nthe spread the single number leaves unresolved, on the labelled cards:"
          f" human sd {np.std(y):.3f}, head sd {np.std(oof):.3f},"
          f" |head - human| {np.mean(r):.3f} [{lo:.3f}, {hi:.3f}]"
          f" = {np.mean(r) / SCALE:.1%} of the 1-5 range", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
