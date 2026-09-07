"""Where does each probe actually clear the bar, on the corpus's own confidences?

The dry run found two things § 14af could not see from 92 rows: the corpus is
*less* confident than the key (mean 0.710 vs a key threshold of 0.755), and
`viewpoint` at 25% coverage answers one class for every row it answers - which
is `medium`'s failure (§ 12d), not a shipped column. So sweep both, and report
the answered-class spread beside the precision.
"""
import sys
import numpy as np
from scipy.stats import binomtest
from pad import db as dbmod, facets, embed

db = dbmod.connect()
for attr in sys.argv[1:] or list(facets.PROBES):
    model = facets.PROBES[attr]
    fitted, y, classes, conf, hit = facets._fit(db, attr, model)
    tbl = embed.table_of(model)
    C, P = [], []
    for ids, X in facets._stream(db, tbl, 100_000):
        p = fitted.predict_proba(facets._unit(X))
        C.append(p.max(1)); P.append(classes[p.argmax(1)])
    C, P = np.concatenate(C), np.concatenate(P)
    maj = max((y == c).mean() for c in classes)
    print(f"\n{attr} / {model}: n={len(y)} majority {maj:.3f} "
          f"acc {hit.mean():.3f}; corpus n={len(C)} mean conf {C.mean():.3f}")
    print(f"{'cov':>5} {'thr':>6} {'prec on key':>13} {'95% CI':>16} "
          f"{'rows':>10}  answered classes")
    for cov in (1.0, 0.75, 0.6, 0.5, 0.4, 0.3, 0.25, 0.15, 0.1):
        thr = np.quantile(C, 1 - cov)
        k = max(5, int(round(cov * len(y))))
        s = conf >= np.sort(conf)[::-1][k - 1]
        ci = binomtest(int(hit[s].sum()), int(s.sum())).proportion_ci()
        sel = C >= thr
        spread = ", ".join(f"{c.split(' /')[0]} {(P[sel] == c).mean():.2f}"
                           for c in classes if (P[sel] == c).mean() >= 0.005)
        print(f"{cov:5.2f} {thr:6.3f} {hit[s].mean():13.3f} "
              f"[{ci.low:.3f}, {ci.high:.3f}] {int(sel.sum()):10,d}  {spread}")
