"""Soft against hard labels for medium's pixel head (TODO entry 100).

`medium.fit(soft=True)` trains on the answer log's weighted share wherever an
image was asked more than once; hard is the resolved answer. The one target
neither arm has seen is a re-asked image's *newest* answer, so the re-asked
rows are cross-fitted: five folds of them held out, each arm trained on every
other labelled row (the other folds' re-asked rows soft or hard - the only
place the arms differ), and scored on the held-out rows' newest answer.

Paired: the same rows, the same folds, the same seed, so the difference is
the labels. The result is the log loss difference with a bootstrap 95%
interval, and the smallest effect it could have detected, because "no
difference" is not a result without one (CLAUDE.md).

Run after the owner has answered the 200 uniform + 200 ranked medium re-asks:

    taskset -c 8-19 .venv/bin/python probes/soft_medium.py
"""
import sys

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod, medium, suspects  # noqa: E402


def main(folds=5, boot=2000):
    from sklearn.metrics import log_loss, roc_auc_score
    db = dbmod.connect()
    lab = medium.labels(db)
    soft = medium.soft_pixel(db)
    newest = {}
    for i, vals in db.execute("SELECT image_id, array_agg(value ORDER BY at, id) FROM answers"
                              " WHERE task = 'medium' GROUP BY 1 HAVING count(*) > 1"):
        v = medium.fold(vals[-1])
        if v != medium.BORDER:
            newest[i] = int(v == medium.PIXEL)
    vec = suspects.vectors(db, list(lab))
    ids = [i for i in sorted(lab) if i in vec]
    m = medium.load(medium.models()[-1])
    X = medium._x(m, np.stack([vec[i] for i in ids]).astype(np.float32))
    y = np.array([lab[i][0] for i in ids])
    s = np.array([soft.get(i, float(lab[i][0])) for i in ids])
    test = np.array([i in newest for i in ids])
    print(f"{len(ids):,} rows, {test.sum()} re-asked with a pixel/not newest answer,"
          f" {((s > 0) & (s < 1)).sum()} with a soft label")
    rng = np.random.default_rng(0)
    fold = np.full(len(ids), -1)
    fold[test] = rng.permutation(test.sum()) % folds
    p = {"hard": np.zeros(len(ids)), "soft": np.zeros(len(ids))}
    for f in range(folds):
        tr, te = fold != f, fold == f
        # the held-out rows' own answers stay out of both arms
        tr &= ~te
        h = medium._pix_head().set_params(n_jobs=12, random_state=0)
        p["hard"][te] = h.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        Xs, ys, ws = medium.soft_rows(X[tr], y[tr], s[tr])
        h = medium._pix_head().set_params(n_jobs=12, random_state=0)
        p["soft"][te] = h.fit(Xs, ys, sample_weight=ws).predict_proba(X[te])[:, 1]
        print(f"  fold {f + 1}/{folds}", flush=True)
    t = np.array([newest[i] for i, k in zip(ids, test) if k])
    ph, ps = np.clip(p["hard"][test], 1e-6, 1 - 1e-6), np.clip(p["soft"][test], 1e-6, 1 - 1e-6)
    per = lambda q: -(t * np.log(q) + (1 - t) * np.log(1 - q))
    d = per(ps) - per(ph)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    for k, q in (("hard", ph), ("soft", ps)):
        print(f"  {k}: log loss {log_loss(t, q):.4f}  AUC {roc_auc_score(t, q):.4f}")
    print(f"  soft - hard log loss {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] on {len(d)} rows;"
          f" the interval's half-width {(hi - lo) / 2:.4f} is the smallest difference this"
          f" deck can see (hard's own log loss {per(ph).mean():.4f})")


if __name__ == "__main__":
    main()
