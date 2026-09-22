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


def main():
    db = dbmod.connect()
    X, y, g, scored = data(db)
    print(f"  baseline: mean {y.mean():.2f} -> MAE {np.abs(y - y.mean()).mean():.3f};"
          f" median -> MAE {np.abs(y - np.median(y)).mean():.3f}", flush=True)
    print(" scores only:")
    curve(X, y, g, [100, 200, 400, 600, 825])
    curve(X, y, g, [825], kind="lgbm")
    for r in (1000, 4000):
        Xr, yr, gr, sc = data(db, rejects=r)
        curve(Xr, yr, gr, [int(len(yr) * 0.8)], mask=sc, tag=f"+{r} rejects")
    return 0


if __name__ == "__main__":
    sys.exit(main())
