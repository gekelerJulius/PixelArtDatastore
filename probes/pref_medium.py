"""Does the pixel head gain from the taste card's 3-5 scores as pixel art?

`medium.labels` reads a 3-5 `pref` as pixel art (owner, 2026-09-29), which adds
~4,500 positive rows that no medium card asked about. The question they must
answer is the medium card's own, so the test rows are the medium-card answers
(pixel / not, borderline left out, as `labels` leaves it out), cross-fitted in
five folds. Both arms train on every other labelled row; the pref arm also has
the pref-only rows, less any whose variant family has a row in the test fold -
a recolour of a test image is the test image's answer.

Paired: the same folds, the same seed, so the difference is the rows. Quoted
with a bootstrap interval, whose half-width is the smallest effect it can see.

    taskset -c 8-19 .venv/bin/python probes/pref_medium.py
"""
import sys

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod, medium, suspects  # noqa: E402


def main(folds=5, boot=2000):
    from sklearn.metrics import log_loss, roc_auc_score
    db = dbmod.connect()
    lab = medium.labels(db)
    base = medium.labels(db, pref=False)
    card = {i for i, in db.execute("SELECT id FROM images WHERE human_medium IS NOT NULL")}
    vec = suspects.vectors(db, list(lab))
    ids = [i for i in sorted(lab) if i in vec]
    fam = dict(db.execute("SELECT image_id, family FROM image_facets WHERE image_id = ANY(?)", (ids,)))
    g = np.array([str(fam.get(i) or i) for i in ids])
    m = medium.load(medium.models()[-1])
    X = medium._x(m, np.stack([vec[i] for i in ids]).astype(np.float32))
    y = np.array([lab[i][0] for i in ids])
    extra = np.array([i not in base for i in ids])
    test = np.array([i in card and i in base for i in ids])
    print(f"{len(ids):,} rows: {extra.sum():,} pref-only, {test.sum():,} medium-card test rows"
          f" ({y[test].mean():.1%} pixel art)", flush=True)
    rng = np.random.default_rng(0)
    # folds by family, so a recolour never sits across the split
    ug = np.unique(g[test])
    gf = dict(zip(ug, rng.permutation(len(ug)) % folds))
    fold = np.array([gf[x] if t else -1 for x, t in zip(g, test)])
    p = {"base": np.zeros(len(ids)), "pref": np.zeros(len(ids))}
    for f in range(folds):
        te = fold == f
        tr = ~te & ~np.isin(g, g[te])
        for arm, rows in (("base", tr & ~extra), ("pref", tr)):
            h = medium._pix_head().set_params(n_jobs=12, random_state=0)
            p[arm][te] = h.fit(X[rows], y[rows]).predict_proba(X[te])[:, 1]
        print(f"  fold {f + 1}/{folds}: {(tr & ~extra).sum():,} / {tr.sum():,} train rows", flush=True)
    t = y[test]
    q = {k: np.clip(v[test], 1e-6, 1 - 1e-6) for k, v in p.items()}
    per = lambda v: -(t * np.log(v) + (1 - t) * np.log(1 - v))
    d = per(q["pref"]) - per(q["base"])
    n = len(d)
    bs = [d[rng.integers(0, n, n)].mean() for _ in range(boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    auc = []
    for _ in range(boot // 4):
        k = rng.integers(0, n, n)
        if 0 < t[k].sum() < n:
            auc.append(roc_auc_score(t[k], q["pref"][k]) - roc_auc_score(t[k], q["base"][k]))
    alo, ahi = np.percentile(auc, [2.5, 97.5])
    for k, v in q.items():
        print(f"  {k}: log loss {log_loss(t, v):.4f}  AUC {roc_auc_score(t, v):.4f}")
    print(f"  pref - base log loss {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] on {n} rows"
          f" (base's own {per(q['base']).mean():.4f}); AUC"
          f" {roc_auc_score(t, q['pref']) - roc_auc_score(t, q['base']):+.4f} [{alo:+.4f}, {ahi:+.4f}]")


if __name__ == "__main__":
    main()
