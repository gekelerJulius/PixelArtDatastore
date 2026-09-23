"""Does the person's "small and blurred" intuition buy anything v8 lacks?

Two candidates, both derived from raw numbers the cards already snapshot, so
this costs no pixel pass at all:

  opaque_area  log10(width*height*(1 - alpha_ratio)) - the size of the *drawing*,
               not of the canvas. `area` is log-scaled and `alpha_ratio` is
               linear, so a linear model over the two cannot represent this:
               0.99 -> 0.999 alpha is ten times less sprite and 0.009 of the
               feature v8 sees, which is what alpha_ratio's near-dead +0.086
               looks like from the inside.
  colors_per_px  log10(n_colors) - opaque_area. Anti-aliasing's signature is
               many colours for the size of the subject; n_colors alone
               confounds that with a rich palette.

AUC is the wrong yardstick on its own here - the answered cards are 85% reject
and drawn from the top of the model's own fire set, so a feature that buys
*recall* scores ~0 there. The number that decides is fire-set size at fixed
held-out precision: at the threshold where the model holds PREC, how many
unanswered images clear it?

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.suspects_features
"""
import json
import sys

import numpy as np

from pad import db as dbmod
from pad import suspects

REPEATS = 20
PREC = 0.99


def cards(db):
    """(X, names, y) from every answered card, plus the two derived columns."""
    rows = db.execute(
        "SELECT p.value, v.ok FROM image_probes p"
        " JOIN verdicts v ON v.image_id = p.image_id AND v.model = ?1"
        " WHERE p.attr = ?1 OR p.attr LIKE 'certify:%' GROUP BY p.image_id", (suspects.ATTR,)
    ).fetchall()
    cs = [json.loads(v) for v, _ in rows]
    y = np.array([int(ok == 0) for _, ok in rows])
    names = sorted(set(cs[0]["z"]) - suspects.SKIP) + ["cos"]
    keep = [k for k, c in enumerate(cs)
            if all(c["raw"].get(n) is not None for n in names[:-1])]
    X = np.array([[cs[k]["z"][n] for n in names[:-1]] + [cs[k]["cos"]] for k in keep])
    raw = {n: np.array([cs[k]["raw"][n] for k in keep]) for n in names[:-1]}
    return X, names, y[keep], derived(raw)


def derived(raw):
    """The two candidate columns from raw area/alpha_ratio/n_colors."""
    # alpha_ratio reaches 1.0 (a fully transparent file), so clamp before the log
    opaque = np.log10(np.maximum(raw["area"] * (1 - raw["alpha_ratio"]), 1.0))
    return np.column_stack([opaque, np.log10(np.maximum(raw["n_colors"], 1.0)) - opaque])


def oof(X, y, repeats=REPEATS):
    """Out-of-fold P(reject), averaged over `repeats` shuffles of the folds."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = []
    for r in range(repeats):
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        cv = StratifiedKFold(5, shuffle=True, random_state=r)
        out.append(cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1])
        print(f"\r  fold set {r + 1}/{repeats}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return np.array(out)


def at_precision(p, y, prec=PREC):
    """(threshold, recall) - the lowest cut whose held-out precision holds `prec`."""
    order = np.argsort(-p)
    hit = np.cumsum(y[order])
    run = hit / np.arange(1, len(y) + 1)
    ok = np.flatnonzero(run >= prec)
    if not len(ok):
        return float("inf"), 0.0
    k = ok[-1]                      # deepest cut that still holds
    return float(p[order][k]), float(hit[k] / y.sum())


def fires(db, m, thr):
    """Unanswered live images scoring >= thr under a model frozen on all cards."""
    ids, z, names, raw, near, ok = suspects._features(db, suspects.freeze(db))
    cos = np.array([near.get(int(i), (np.nan, ""))[0] for i in ids])   # near is id -> (cos, path)
    s = np.zeros(len(ids))
    s[ok] = suspects.score(m, {n: z[ok, names.index(n)] for n in m["names"][:-1]
                               if n in names}, cos[ok])
    seen = {i for i, in db.execute(
        "SELECT DISTINCT image_id FROM image_probes WHERE attr = ?1 OR attr LIKE 'certify:%'",
        (suspects.ATTR,))}
    fresh = ok & ~np.isin(ids, list(seen))
    return int((s[fresh] >= thr).sum()), int(fresh.sum())


def main():
    db = dbmod.connect()
    X, names, y, extra = cards(db)
    print(f"{len(y):,} cards, {y.sum():,} rejected, {X.shape[1]} features")

    sets = {"v8 (21)": X, "+opaque_area": np.column_stack([X, extra[:, 0]]),
            "+both": np.column_stack([X, extra])}
    from sklearn.metrics import roc_auc_score

    res = {}
    for label, Xi in sets.items():
        print(f"{label}:")
        p = oof(Xi, y)
        aucs = np.array([roc_auc_score(y, pi) for pi in p])
        thr, rec = at_precision(p.mean(0), y)
        res[label] = (aucs, thr, rec)
        print(f"  AUC {aucs.mean():.4f} +- {aucs.std():.4f}"
              f"   cut for precision {PREC}: recall {rec:.3f}")

    base = res["v8 (21)"][0]
    for label, (aucs, thr, rec) in res.items():
        if label == "v8 (21)":
            continue
        d = aucs - base                       # paired: same fold seeds
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"{label} - v8: dAUC {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"
              f"  drecall {rec - res['v8 (21)'][2]:+.3f}")
    return res


if __name__ == "__main__":
    main()
