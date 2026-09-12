"""Operating curve on the uniform cards, scored by a fit that never saw them."""
import numpy as np
from scipy.stats import beta

from pad import db as dbmod
from probes.suspects_rounds import cards, refit


def cp(k, n):
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi


db = dbmod.connect()
ids, X, y, _ = cards(db)
st = {i: s for i, s in db.execute(
    "SELECT image_id, json_extract(value, '$.stratum') FROM image_probes WHERE attr = 'reject_suspect'")}
uni = np.array([str(st.get(int(i), "")).endswith("random") for i in ids])
m = refit(X[~uni], y[~uni])
p, yu = m.predict_proba(X[uni])[:, 1], y[uni]
n, bad = len(yu), yu.sum()
print(f"uniform cards {n}, rejects {bad} ({bad / n:.1%}), trained on {(~uni).sum()}")

print("\ncalibration (uniform cards):")
for a, b in [(0, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, .99), (.99, 1.01)]:
    k = (p >= a) & (p < b)
    if k.any():
        print(f"  p {a:.2f}-{b:.2f}: n {k.sum():>4}  observed reject {yu[k].mean():.2f}  mean p {p[k].mean():.2f}")

print("\nif we reject the top q of the corpus by score:")
print("  rejected | reject precision | kept set still bad [95% CI] | good images lost")
for q in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
    t = np.quantile(p, 1 - q)
    r = p >= t
    kept_bad = yu[~r].sum()
    lo, hi = cp(kept_bad, (~r).sum())
    print(f"  {r.mean():>6.0%}   | {yu[r].mean():>6.1%}          |"
          f" {kept_bad / (~r).sum():>5.1%} [{lo:.1%}-{hi:.1%}]   |"
          f" {(r & (yu == 0)).sum() / (yu == 0).sum():>5.1%}")
