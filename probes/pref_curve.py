"""How many 1-5 cards buy a taste model, and is a reject the same label as a 1?

Learning curve for a regressor on SigLIP2 vectors + the medium model's frozen
prompt cosines, scored held out by variant family. Two questions:

  * what n reaches the owner's bar of mean |error| <= 1, read against the two
    baselines printed first - with this score distribution (1:416 2:289 3:213
    4:98 5:17) a constant already sits at MAE 0.85, so the bar is only
    meaningful as a margin over it; and
  * whether folding a person's rejects in as score 1 helps, scored on the
    hand-scored cards only so the extra 1s inform the fit and do not flatter
    the test fold.

Ridge and not LightGBM for the curve: 1,033 rows against 1,280 features is
what a linear probe is for, and it fits in a second on a box where the tree
took 20s under the 0.5 gate's retirement (load average 50).
"""
import sys

import numpy as np

from pad import db as dbmod, medium, suspects

SEED = 0


def data(db, rejects=0):
    """(X, y, groups, scored-mask). `rejects` human rejects fold in as a 1."""
    pref = {}
    for i, v in db.execute("SELECT image_id, value FROM image_facts WHERE attr='pref'"
                           " AND value IN ('1','2','3','4','5')"):
        pref[i] = float(v)
    lab = dict(pref)
    if rejects:
        # a person's reject is a 1: `pref_save('1')` already retires through
        # `reject_image`, so the two answers land in the same place and this
        # is that equivalence read in the other direction.
        for i, in db.execute(
                "SELECT id FROM images WHERE state <> 'live' AND reason LIKE 'manual_review%'"
                " ORDER BY md5(id::text) LIMIT ?", (rejects,)):
            lab.setdefault(i, 1.0)
    ids = sorted(lab)
    vec = suspects.vectors(db, ids)
    ids = [i for i in ids if i in vec]
    V = np.stack([vec[i] for i in ids]).astype(np.float32)
    m = medium.load(sorted(medium.models())[-1])
    X = medium._x({"text": np.asarray(m["text"], dtype=np.float32)}, V)
    y = np.array([lab[i] for i in ids])
    scored = np.array([i in pref for i in ids])
    fam = dict(db.execute("SELECT image_id, family FROM image_facets"
                          " WHERE image_id = ANY(?)", (ids,)))
    g = np.array([str(fam.get(i) or i) for i in ids])
    print(f"  {len(ids):,} rows ({int(scored.sum())} scored,"
          f" {int((~scored).sum())} rejects as 1)", flush=True)
    return X, y, g, scored


def model(kind):
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 12)))
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15,
                             min_child_samples=10, verbose=-1, n_jobs=4)


def curve(X, y, g, sizes, kind="ridge", mask=None, tag=""):
    from sklearn.model_selection import GroupKFold
    rng = np.random.default_rng(SEED)
    out = {}
    for n in sizes:
        maes = []
        for tr, te in GroupKFold(n_splits=5).split(X, y, g):
            if n < len(tr):
                tr = rng.choice(tr, n, replace=False)
            if mask is not None:
                te = te[mask[te]]
            mdl = model(kind).fit(X[tr], y[tr])
            p = np.clip(mdl.predict(X[te]), 1, 5)
            maes.append(np.abs(p - y[te]).mean())
        out[n] = (float(np.mean(maes)), float(np.std(maes)))
        print(f"  {tag or kind} n={n:5d}  MAE {out[n][0]:.3f} +- {out[n][1]:.3f}",
              flush=True)
    return out


def classes(X, y, g, kind="ridge", weighted=False):
    """MAE plus per-class and macro F1 on the rounded prediction.

    MAE alone cannot see the top of the scale: a head that never predicts above
    3 loses ~0.04 MAE and is useless for picking an anneal set, so the 4 and 5
    rows are what decide whether the head is worth reading.

    `weighted` fits with inverse-class-frequency sample weight, so the 43 fives
    pull the squared-error loss as hard as the 560 ones - a regressor otherwise
    has no reason to spend accuracy on a class that is 2.7% of the deck.
    """
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupKFold
    lab = [1, 2, 3, 4, 5]
    t = y.astype(int)
    w = None
    if weighted:
        cnt = np.array([(t == c).sum() for c in lab], dtype=np.float32)
        w = np.array([1.0 / cnt[c - 1] for c in t])
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        mdl = model(kind)
        if w is None:
            mdl.fit(X[tr], y[tr])
        elif kind == "ridge":
            mdl.fit(X[tr], y[tr], ridgecv__sample_weight=w[tr])
        else:
            mdl.fit(X[tr], y[tr], sample_weight=w[tr])
        pred[te] = np.clip(mdl.predict(X[te]), 1, 5)
    r = np.rint(pred).astype(int)
    f1 = f1_score(t, r, labels=lab, average=None, zero_division=0)
    # stratified-random guess: F1 of predicting each class at its base rate is
    # its prevalence, so that is the per-class floor to read these against.
    base = np.array([(t == c).mean() for c in lab])
    tag = f"{kind}+weighted" if weighted else kind
    print(f"  {tag}: MAE {np.abs(pred - y).mean():.3f}"
          f"  macro F1 {f1_score(t, r, labels=lab, average='macro', zero_division=0):.3f}"
          f" (chance {base.mean():.3f})", flush=True)
    for c, f, b in zip(lab, f1, base):
        print(f"    {c}: n={int((t == c).sum()):4d}  pred={int((r == c).sum()):4d}"
              f"  F1 {f:.3f} (chance {b:.3f})", flush=True)
    # the rounded label is regression-to-the-mean's worst case; the head is
    # still usable for an anneal set if its top decile is enriched in 4s and 5s.
    top = np.argsort(-pred)[:len(pred) // 10]
    print(f"    top decile: 4|5 {(y[top] >= 4).mean():.3f} against"
          f" base {(y >= 4).mean():.3f}", flush=True)
    for c in lab:
        print(f"    true {c}: " + " ".join(f"{int(((t == c) & (r == k)).sum()):4d}"
                                           for k in lab), flush=True)


def main():
    db = dbmod.connect()
    X, y, g, scored = data(db)
    print(f"  baseline: mean {y.mean():.2f} -> MAE {np.abs(y - y.mean()).mean():.3f};"
          f" median -> MAE {np.abs(y - np.median(y)).mean():.3f}", flush=True)
    print(" scores only:")
    curve(X, y, g, [100, 200, 400, 600, 825, len(y)])
    curve(X, y, g, [len(y)], kind="lgbm")
    print(" per class, full deck:")
    classes(X, y, g)
    classes(X, y, g, kind="lgbm")
    classes(X, y, g, weighted=True)
    classes(X, y, g, kind="lgbm", weighted=True)
    for r in (1000, 4000):
        Xr, yr, gr, sc = data(db, rejects=r)
        curve(Xr, yr, gr, [int(len(yr) * 0.8)], mask=sc, tag=f"+{r} rejects")
    return 0


if __name__ == "__main__":
    sys.exit(main())
