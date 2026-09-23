"""Is isotonic P(bad | out-of-fold score) calibrated on the uniform cards, and
what tiers do the owner's rules give over today's corpus under v28?"""
import json
import time

import numpy as np
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold

from pad import db as dbmod, suspects as S

t0 = time.time()
db = dbmod.connect()
X, y, ids, names = S._training(db)
uni = np.isin(ids, list(S._uniform(db)))
w = np.where(uni, S.UNIFORM_WEIGHT, 1.0)
oof = np.empty(len(y))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, np.rint(2 * y)):
    oof[te] = lgb.LGBMRegressor(**S.LGBM, objective="cross_entropy").fit(
        X[tr], y[tr], sample_weight=w[tr]).predict(X[te])
print(f"oof done {time.time()-t0:.0f}s  n={len(y)} uniform={uni.sum()}", flush=True)

def reliability(g, label):
    bins = np.quantile(oof[uni], np.linspace(0, 1, 11))
    k = np.clip(np.searchsorted(bins, oof[uni], side="right") - 1, 0, 9)
    pred = g(oof[uni])
    print(label, "brier", round(float(np.mean((pred - y[uni]) ** 2)), 4))
    for b in range(10):
        m = k == b
        print(f"  oof [{bins[b]:.4f},{bins[b+1]:.4f}] n={m.sum():3d} pred {pred[m].mean():.3f} obs {y[uni][m].mean():.3f}")

raw = lambda o: o  # noqa: E731
reliability(raw, "raw oof")
iso_nonuni = IsotonicRegression(out_of_bounds="clip").fit(oof[~uni], y[~uni])
reliability(iso_nonuni.predict, "isotonic fitted on non-uniform only")
# uniform-only, cross-fitted so each uniform card is predicted by a map that never saw it
pred = np.empty(uni.sum())
u = np.flatnonzero(uni)
for tr, te in StratifiedKFold(5, shuffle=True, random_state=1).split(u, np.rint(2 * y[u])):
    pred[te] = IsotonicRegression(out_of_bounds="clip").fit(oof[u[tr]], y[u[tr]]).predict(oof[u[te]])
print("isotonic uniform-only cross-fitted brier", round(float(np.mean((pred - y[u]) ** 2)), 4))
iso_all = IsotonicRegression(out_of_bounds="clip").fit(oof, y, sample_weight=w)
reliability(iso_all.predict, "isotonic all cards (in-sample on uniform)")

# corpus under v28
m = json.loads((S.MODELS / "v28.json").read_text())
fids, z, fnames, fraw, near, ok = S._features(db, S.freeze(db))
cos = np.array([near.get(int(i), (np.nan, ""))[0] for i in fids])
s = S.score_all(db, m, fids, z, fnames, cos, ok)
seen = {i for i, in db.execute("SELECT image_id FROM verdicts WHERE model = ?", (S.ATTR,))}
fresh = ok & (s >= 0) & ~np.isin(fids, list(seen))
np.savez(dbmod.STORE / "suspects_calib.npz", ids=fids, s=s, fresh=fresh, oof=oof, y=y, uni=uni)
print(f"corpus scored {time.time()-t0:.0f}s fresh={fresh.sum():,}", flush=True)

for label, g in (("iso_all", iso_all.predict), ("iso_nonuni", iso_nonuni.predict)):
    ps = np.sort(s[fresh])[::-1]
    pb = g(ps)
    # reject: lowest cut whose bottom 5% of tier (by count) is >= 0.90 bad on average
    best = None
    cum = np.cumsum(pb)
    for n in np.unique(np.geomspace(20, len(ps), 400).astype(int)):
        lo = max(1, int(round(0.05 * n)))
        if (cum[n - 1] - cum[n - 1 - lo]) / lo >= 0.90:
            best = n
    avg = cum[best - 1] / best if best else None
    # train: widest bottom prefix with mean <= 0.02
    asc = pb[::-1]
    share = np.cumsum(asc) / np.arange(1, len(asc) + 1)
    k = np.flatnonzero(share <= 0.02)
    tn = int(k[-1] + 1) if len(k) else 0
    print(f"{label}: reject tier {best:,} images (cut s>={ps[best-1]:.4f}, tier mean {avg:.3f})"
          f"; train tier {tn:,} (cut s<={asc[tn-1] if tn else float('nan'):.4f}); fresh {len(ps):,}")
    print("  calibrated P(bad) at v26 cut 0.9993, v27 cut 0.9966:", g(np.array([0.9993, 0.9966])))
