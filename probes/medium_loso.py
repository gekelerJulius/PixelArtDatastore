"""Do the file scalars help P(pixel art) on a source the head never saw? (TODO entry 104.1)

§ 4g scored the scalars pooled and found them equivalent within +-0.0024 AUC;
the head's failure is the held-out source (r/IndieDev 0.919 against 0.987
pooled), and a palette count or an exact grid should mean the same thing on
every site where an embedding drifts. So: every source with enough of both
classes held out in turn, the head fitted on the rest with today's features
(`medium._x`: every prompt cosine plus the vector) and with § 4g's 35 scalars
beside them. Three seeds per arm, averaged, because § 4g saw one fit per
source move 0.886 -> 0.904 and not in the other set. The difference is paired
over the held-out images, with a bootstrap 95% interval.

Adopt (owner, 2026-09-27) if the worst held-out sources rise and none falls.

Run (and again with --live): taskset -c 8-19 env -u PYTHONPATH .venv/bin/python probes/medium_loso.py
"""
import sys

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod, embed, medium, outliers, suspects  # noqa: E402

MIN_CLASS = 10     # evaluate() uses 20; spriters' few negatives are the point here
SEEDS = (0, 1, 2)
BOOL = {"was_lossy", "has_alpha", "gif", "jpeg"}

# Not § 4g's 35. `emb_iso`/`cap_iso` are neighbourhood scores recomputed over
# the live corpus, not file evidence, and `sheet` is NULL until `split` runs
# (1.8M pending): all three are NULL far more often on retired rows, and a
# person's "not pixel art" is what retired them. The first run with them in,
# and with missing values left to LightGBM, "found" +0.058 on reddit-authors
# out of that pattern - not-pixel rows lacked the outlier axes 10.1% of the
# time against 0.4% - so a row enters only with every scalar present.
AX = {k: v[0] for k, v in outliers.AXES.items() if k not in ("emb_iso", "cap_iso")}
AX.update({k: f"i.{k}" for k in ("pixel_scale", "native_w", "native_h", "true_colors", "was_lossy",
                                 "alpha_ratio", "width", "height", "n_colors", "has_alpha")})
AX.update({k: f"s.{k}" for k in ("aa", "dither", "noise", "entropy", "edge_density")})
AX.update({"gif": "(i.format = 'GIF')", "jpeg": "(i.format = 'JPEG')",
           "log_area": "ln(greatest(i.width * i.height, 1))",
           "aspect": "1.0 * i.width / nullif(i.height, 0)",
           "native_log_area": "ln(greatest(i.native_w * i.native_h, 1))"})


def scalars(db, ids):
    names = list(AX)
    sql = ("SELECT i.id, " + ", ".join(f"({e})::int::float8 AS {k}" if k in BOOL else f"({e})::float8 AS {k}" for k, e in AX.items()) +
           " FROM images i LEFT JOIN image_stats s ON s.image_id = i.id WHERE i.id = ANY(?)")
    rows = {r[0]: r[1:] for r in db.execute(sql, (list(ids),))}
    return np.array([[np.nan if i not in rows or v is None else float(v) for v in rows[i]]
                     if i in rows else [np.nan] * len(names) for i in ids]), names


def fit_pred(X, y, tr, te):
    import lightgbm as lgb
    return np.mean([lgb.LGBMClassifier(**{**suspects.LGBM, "random_state": sd, "n_jobs": 12})
                    .fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] for sd in SEEDS], 0)


def boot(y, a, b, n=2000):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d = []
    for _ in range(n):   # stratified, so every resample has both classes
        k = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        d.append(roc_auc_score(y[k], a[k]) - roc_auc_score(y[k], b[k]))
    return np.quantile(d, [.025, .975])


def main():
    from sklearn.metrics import roc_auc_score
    db = dbmod.connect()
    lab = medium.labels(db)
    vec = suspects.vectors(db, list(lab))
    ids = [i for i in sorted(lab) if i in vec]
    V = np.stack([vec[i] for i in ids]).astype(np.float32)
    y = np.array([lab[i][0] for i in ids])
    X0 = medium._x({"text": embed.query_text(medium.prompts())}, V)
    S, names = scalars(db, ids)
    keep = ~np.isnan(S).any(1)
    if "--live" in sys.argv:   # the second control: no retirement in either class
        st = dict(db.execute("SELECT id, state FROM images WHERE id = ANY(?)", (ids,)))
        keep &= np.array([st.get(i) == "live" for i in ids])
    print(f"{int((~keep).sum()):,} rows dropped (a scalar missing{', or retired' if '--live' in sys.argv else ''})")
    ids = [i for i, k in zip(ids, keep) if k]
    X0, S, y = X0[keep], S[keep], y[keep]
    X1 = np.hstack([X0, S])
    src = dict(db.execute("SELECT id, source FROM images WHERE id = ANY(?)", (ids,)))
    s = np.array([src.get(i, "") for i in ids])
    print(f"{len(ids):,} labelled, {int((y == 0).sum()):,} not pixel art, {X0.shape[1]} features"
          f" + {len(names)} scalars",
          flush=True)
    print(f"\n{'held out':28s} {'n':>6s} {'neg':>5s}  {'without':>7s} {'with':>7s}  diff [95%]")
    out = []
    for name in sorted(set(s)):
        te = s == name
        npos, nneg = int(y[te].sum()), int((1 - y[te]).sum())
        if min(npos, nneg) < MIN_CLASS or te.all():
            continue
        tr, te = np.flatnonzero(~te), np.flatnonzero(te)
        a0, a1 = fit_pred(X0, y, tr, te), fit_pred(X1, y, tr, te)
        u0, u1 = roc_auc_score(y[te], a0), roc_auc_score(y[te], a1)
        lo, hi = boot(y[te], a1, a0)
        out.append((name, u0, u1, lo, hi))
        print(f"{name:28s} {len(te):6d} {nneg:5d}  {u0:7.4f} {u1:7.4f}  {u1 - u0:+.4f}"
              f" [{lo:+.4f}, {hi:+.4f}]", flush=True)
    worst = sorted(out, key=lambda r: r[1])[:3]
    print("\nworst three without:", ", ".join(f"{n} {u0:.4f}->{u1:.4f}" for n, u0, u1, *_ in worst))
    print("sources whose interval is below zero:", [n for n, *_, hi in out if hi < 0] or "none")
    print("sources whose interval is above zero:", [n for n, _, _, lo, _ in out if lo > 0] or "none")
    # which unlabelled-heavy sources were too thin to hold out
    thin = {n: (int(y[s == n].sum()), int((1 - y[s == n]).sum())) for n in set(s)
            if min(y[s == n].sum(), (1 - y[s == n]).sum()) < MIN_CLASS}
    print("too thin to hold out (pos, neg):",
          ", ".join(f"{n} {p}/{q}" for n, (p, q) in sorted(thin.items(), key=lambda t: -sum(t[1]))[:12]))


if __name__ == "__main__":
    main()
