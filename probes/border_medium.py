"""Refit the pixel head with borderline as a negative, or keep v4? (§ 14fq)

`labels` now reads a borderline answer as not pixel art (owner, 2026-09-29),
and v4 was frozen on 2026-09-21, before a third of the medium answers existed.
Three arms, scored on the medium-card answers v4 never trained on (the image's
first answer is after v4's `at`, and no verdict from before it - a medium
answer writes its own `is_pixel_art` verdict as it saves):

* `v4`   - the stored round, as it scores the corpus today;
* `drop` - a refit on every other labelled row, borderline rows left out;
* `neg`  - the same refit with them in as 0, as `labels` reads them.

The two refits are cross-fitted in five family folds over the test rows, so a
recolour never sits across the split. Truth is the owner's current reading:
borderline is 0. Also quoted without the borderline rows, where "does adding
them cost the pixel/not split" is the question. Paired, bootstrap intervals.

`neg` ranked worse on 2026-09-29 and tied on 2026-09-30, once the split deck
was answered, with better log loss - so `fit` now takes `neg` (§ 14fq).

    taskset -c 8-19 .venv/bin/python probes/border_medium.py
"""
import datetime
import sys

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod, medium, suspects  # noqa: E402


def paired(t, q, a, b, rng, boot=2000):
    """(log loss b - a, its interval, AUC b - a, its interval) on the same rows."""
    from sklearn.metrics import roc_auc_score
    per = lambda v: -(t * np.log(v) + (1 - t) * np.log(1 - v))
    d = per(q[b]) - per(q[a])
    n = len(d)
    ll, auc = [], []
    for _ in range(boot):
        k = rng.integers(0, n, n)
        ll.append(d[k].mean())
        if 0 < t[k].sum() < n:
            auc.append(roc_auc_score(t[k], q[b][k]) - roc_auc_score(t[k], q[a][k]))
    return (d.mean(), np.percentile(ll, [2.5, 97.5]),
            roc_auc_score(t, q[b]) - roc_auc_score(t, q[a]), np.percentile(auc, [2.5, 97.5]))


def main(folds=5):
    from sklearn.metrics import log_loss, roc_auc_score
    db = dbmod.connect()
    lab = medium.labels(db, pref=False)
    v4 = medium.load(medium.models()[-1])
    since = datetime.datetime.fromtimestamp(v4["at"], datetime.timezone.utc)
    new = {i for i, in db.execute(
        "SELECT image_id FROM answers WHERE task = 'medium' GROUP BY 1 HAVING min(at) > ?", (since,))}
    new -= {i for i, in db.execute(
        "SELECT image_id FROM verdicts WHERE at <= ? AND (model = ANY(?)"
        " OR model = 'is_pixel_art' OR model LIKE '%:notpix')", (since, list(medium.DECKS)))}
    vec = suspects.vectors(db, list(lab))
    ids = [i for i in sorted(lab) if i in vec]
    fam = dict(db.execute("SELECT id, shape_sha FROM images WHERE shape_sha <> ''"))
    g = np.array([fam.get(i) or str(i) for i in ids])
    X = medium._x(v4, np.stack([vec[i] for i in ids]).astype(np.float32))
    y = np.array([lab[i][0] for i in ids])
    bord = np.array([medium.fold(lab[i][1]) == medium.BORDER for i in ids])
    test = np.array([i in new for i in ids])
    print(f"{len(ids):,} rows, {bord.sum()} borderline; {test.sum():,} test rows since {since:%Y-%m-%d}"
          f" ({y[test].mean():.1%} pixel art, {bord[test].sum()} borderline)", flush=True)
    rng = np.random.default_rng(0)
    ug = np.unique(g[test])
    gf = dict(zip(ug, rng.permutation(len(ug)) % folds))
    fold = np.array([gf[x] if t else -1 for x, t in zip(g, test)])
    p = {"v4": medium.predict(v4, np.stack([vec[i] for i in ids]).astype(np.float32))[0],
         "drop": np.zeros(len(ids)), "neg": np.zeros(len(ids))}
    for f in range(folds):
        te = fold == f
        tr = ~te & ~np.isin(g, g[te])
        for arm, rows in (("drop", tr & ~bord), ("neg", tr)):
            h = medium._pix_head().set_params(n_jobs=12, random_state=0)
            p[arm][te] = h.fit(X[rows], y[rows]).predict_proba(X[te])[:, 1]
        print(f"  fold {f + 1}/{folds}: {(tr & ~bord).sum():,} / {tr.sum():,} train rows", flush=True)
    for name, sub in (("all test rows, borderline = 0", test), ("borderline rows left out", test & ~bord)):
        t = y[sub]
        q = {k: np.clip(v[sub], 1e-6, 1 - 1e-6) for k, v in p.items()}
        print(f"{name}: {sub.sum():,} rows, {t.mean():.1%} pixel art")
        for k, v in q.items():
            print(f"  {k}: log loss {log_loss(t, v):.4f}  AUC {roc_auc_score(t, v):.4f}")
        for a, b in (("drop", "neg"), ("v4", "neg")):
            dl, (llo, lhi), da, (alo, ahi) = paired(t, q, a, b, rng)
            print(f"  {b} - {a}: log loss {dl:+.4f} [{llo:+.4f}, {lhi:+.4f}]"
                  f"  AUC {da:+.4f} [{alo:+.4f}, {ahi:+.4f}]")


if __name__ == "__main__":
    main()
