"""Entry 134's kill-gate: can the prefix's viewpoint be read off `emb_image`?

A prefix field ships at >= 0.85 lower bound on the rows it claims, against the
`human` viewpoint answers, and it may abstain. So the read is per *claimed
value*, never pooled: `facets.NOT_SHIPPED` records that pooled precision at
half coverage was 0.853 on an answered set that was 100% "flat", and a
constant conditions nothing.

Three sources for the head, all on the stored vector (no file, no card):

  full   `facets._fit`'s recipe on the human answers, folds by variant family
  base   the same, on the 70 stored perspective directions (§ 14ff) - d=70
         against n~270 instead of d=1152
  attrs  trained on `attrs`' 1,991 `perspective` facets (a model's labels,
         7x the human ones), scored on the human answers it never saw

`base`'s directions were fit on `attrs` labels, some on the very images the
key holds, so it and `attrs` are also scored on the key rows with no `attrs`
facet - the non-circular subset.

The CV is rewritten here rather than called from `facets._fit` because that
returns hits and not predictions, and a per-value read needs the prediction.

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 PYTHONPATH=. \
        .venv/bin/python -u probes/prefix_viewpoint.py
"""
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold,
                                     cross_val_predict)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pad import db as dbmod, dupes, facets, pg, util

BAR = 0.85
MIN_K = 20          # a claim on fewer key rows than this is not a field
# `attrs` split what the card merges (facets.ASKED's comment), and has no
# value for a vanishing-point scene at all.
ATTRS = {"front-facing": "flat / no projection",
         "flat/no perspective": "flat / no projection",
         "side view": "side view", "top-down": "top-down",
         "isometric": "isometric", "three-quarter": "three-quarter"}

def clears(h):
    """How many of the most confident claims clear BAR at the lower bound.

    `h` is hits, most confident first. Every prefix is tried, so a pass is
    optimistic by the number of looks; a 0 is a fail whichever way it is read.
    """
    return max((k for k in range(MIN_K, len(h) + 1)
                if util.ci(int(sum(h[:k])), k)[0] >= BAR), default=0)


def main():
    d = dbmod.connect()
    key = {r["image_id"]: r["value"] for r in d.execute(
        "SELECT image_id, value FROM image_facts WHERE attr = 'viewpoint'"
        " AND source = 'human' AND value <> ?", (facets.UNCLEAR,))}
    mod = {r["image_id"]: ATTRS[r["value"]] for r in d.execute(
        "SELECT image_id, value FROM image_facts WHERE attr = 'perspective'"
        " AND source = 'attrs'") if r["value"] in ATTRS}
    fam = dict(d.execute(
        "SELECT m.image_id, m.group_id FROM membership m JOIN groups g"
        " ON g.id = m.group_id AND g.kind IN ('copy', 'variant')"
        " WHERE m.image_id = ANY(?)", (sorted(set(key) | set(mod)),)))


    def load(where, live):
        ids, v = dupes.vectors(d, where=where, live=live)
        return ids, facets._unit(v.float().cpu().numpy())


    # a label outlives its image's retirement, so the key is read in every state
    ids, X = load("image_id IN (SELECT image_id FROM image_facts WHERE"
                  " (attr = 'viewpoint' AND source = 'human') OR"
                  " (attr = 'perspective' AND source = 'attrs'))", live=False)
    row = {int(i): j for j, i in enumerate(ids)}
    B = np.load(dbmod.STORE / "axes" / "v1.npz")["perspective"]


    def head():
        return GridSearchCV(
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
            {"logisticregression__C": facets.CGRID},
            cv=StratifiedGroupKFold(4, shuffle=True, random_state=1))


    def groups(k):
        return np.array([fam.get(i) or -i for i in k])


    def read(name, y, pred, conf, clean):
        """Per claimed value: the largest confident-first prefix that clears BAR."""
        for label, m in (("all key rows", np.ones(len(y), bool)),
                         ("no attrs facet", clean)):
            hit = np.array([facets.agree(a, b) for a, b in zip(y[m], pred[m])])
            strict = (y[m] == pred[m]).mean()
            print(f"\n{name} - {label}: n={m.sum()} strict {strict:.3f}"
                  f" lenient {hit.mean():.3f}"
                  f" (majority {max(np.mean(y[m] == c) for c in set(y)):.3f})")
            for c in sorted(set(pred[m])):
                s = pred[m] == c
                h = hit[s][np.argsort(-conf[m][s])]
                lo, hi = util.ci(int(h.sum()), len(h))
                print(f"  claims {c:<22} {len(h):4d} rows, lenient precision"
                      f" {h.mean():.3f} [{lo:.3f}, {hi:.3f}]; clears {BAR} on"
                      f" {clears(h)}", flush=True)


    k = [i for i in sorted(key) if i in row]
    y = np.array([key[i] for i in k])
    keep = np.isin(y, [v for v in set(y) if (y == v).sum() >= 5])   # `_fit`'s floor
    k, y = [i for i, m in zip(k, keep) if m], y[keep]
    Xk, g = X[[row[i] for i in k]], groups(k)
    clean = np.array([i not in mod for i in k])
    print(f"key: {len(y)} human answers with a vector, {clean.sum()} with no"
          f" attrs facet; " + ", ".join(f"{c} {(y == c).sum()}" for c in sorted(set(y))))

    for name, F in (("full", Xk), ("base", Xk @ B.T)):
        m = head()
        P = cross_val_predict(m, F, y, groups=g, method="predict_proba",
                              cv=StratifiedGroupKFold(5, shuffle=True, random_state=0),
                              params={"groups": g})
        read(name, y, np.array(sorted(set(y)))[P.argmax(1)], P.max(1), clean)

    # the model's labels as the teacher: nothing the key holds is trained on
    t = [i for i in sorted(mod) if i in row and i not in key]
    m = head().fit(X[[row[i] for i in t]], np.array([mod[i] for i in t]),
                   groups=groups(t))
    P = m.predict_proba(Xk)
    print(f"\nattrs head: trained on {len(t)} attrs facets outside the key")
    read("attrs", y, m.classes_[P.argmax(1)], P.max(1), clean)

    # what the corpus would be told, and at what rate (the NOT_SHIPPED check)
    m = head().fit(Xk, y, groups=g)
    cids, C = load(f"image_id % 251 = 0 AND image_id IN (SELECT id FROM images"
                   f" WHERE {pg.LIVE} AND {pg.gate_sql()})", live=True)
    t0 = time.time()
    P = m.predict_proba(C)
    rate = len(C) / (time.time() - t0)
    pred = m.classes_[P.argmax(1)]
    print(f"\ncorpus sample: {len(C)} gated live rows at {rate:,.0f} rows/s scored;"
          f" mean conf {P.max(1).mean():.3f}")
    for c in m.classes_:
        print(f"  {c:<22} {(pred == c).mean():.3f}")


if __name__ == "__main__":
    main()
