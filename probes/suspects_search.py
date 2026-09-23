"""Which head keeps the most good images under the train tier's 2% cap?

The model search of 2026-09-13, on every answered suspects card. Same protocol
as `probes/suspects_heads.py` (§ 14cu): each uniform card is scored by a fit
that never saw it - folds over the uniform cards, each trained on every biased
card plus the other folds - with two changes that § 14cu showed it needed:

* **Repeated folds.** One 5-fold split over ~970 cards moves "good kept at 2%"
  by tens of points on its own; three seeds average that out of the comparison.
* **Near-duplicates leave the training side.** A biased card that is a copy of
  a test card (cosine >= DUP on SigLIP2) answers that test card for the head,
  and § 14cq saw the leakage flatter one feature set over another.

The test deck (`suspects.HOLDOUT`) is not read here and cannot be: its verdicts
are their own model and `cards` joins only `suspects.ATTR`.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12 \\
        .venv/bin/python -m probes.suspects_search [--trials 60]

Nothing else on cores 8-19 while it runs. Its first run shared them with a
CPU fine-tune (`probes/suspects_finetune --limit`) and sklearn's boosting took
28+ minutes over 15 fits that take 2.5s each alone (scratchpad timing, 2026-09-13)
- two thread pools spinning on the same cores, not the two OpenMP runtimes
LightGBM and sklearn load into this process: those measured 2.6s against
2.5s, with or without OMP_WAIT_POLICY=passive. `CUDA_VISIBLE_DEVICES=` keeps
the MLP head off a card the pipeline or a fine-tune holds.
"""
import argparse
import json
import time

import numpy as np

from pad import db as dbmod
from pad import suspects
from probes.suspects_heads import kept_at, logistic, mlp
from probes.suspects_rounds import cards

CACHE = dbmod.STORE / "suspect_search.npz"
OOF = dbmod.STORE / "suspect_search_oof.json"
SEEDS = (0, 1, 2)
TUNE_SEED = 100         # optuna's folds, so tuning and the report share no split
DUP = 0.97
VDIM = 1152             # SigLIP2's vector, after the scalar block as `fit` lays it out


def load(db):
    if CACHE.exists():
        c = np.load(CACHE)
        return c["ids"], c["X"], c["y"], c["st"]
    ids, X, y, _ = cards(db)
    st = dict(db.execute(
        "SELECT image_id, max(json_extract(value, '$.stratum') LIKE '%:random')"
        " FROM image_probes WHERE attr = ?1 OR attr LIKE 'certify:%' GROUP BY 1",
        (suspects.ATTR,)))
    st = np.array([bool(st.get(int(i))) for i in ids])
    np.savez(CACHE, ids=ids, X=X.astype(np.float32), y=y, st=st)
    return ids, X, y, st


def folds(y, uni, seed, V):
    """(train mask, test rows) per fold, near-duplicates of the test side removed."""
    from sklearn.model_selection import StratifiedKFold
    u = np.flatnonzero(uni)
    for _, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(u, y[u]):
        test = u[te]
        train = np.ones(len(y), bool)
        train[test] = False
        near = np.zeros(len(y), bool)
        for k in range(0, len(test), 256):
            near |= (V @ V[test[k:k + 256]].T).max(1) >= DUP
        train &= ~near
        yield train, test


def lgbm(params):
    def head(Xtr, ytr, Xte, w=None):
        import lightgbm as lgb
        m = lgb.LGBMClassifier(**{"n_estimators": 600, "learning_rate": 0.03,
                                  "num_leaves": 31, "colsample_bytree": 0.3,
                                  "subsample": 0.8, "subsample_freq": 1,
                                  "min_child_samples": 20, "reg_lambda": 1.0,
                                  "verbose": -1, "n_jobs": 12, **params})
        return m.fit(Xtr, ytr, sample_weight=w).predict_proba(Xte)[:, 1]
    return head


def hgb(Xtr, ytr, Xte, w=None):
    """§ 14cu's winner, unchanged: the baseline every row is paired against."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05,
                                          early_stopping=True, random_state=0) \
        .fit(Xtr, ytr, sample_weight=w).predict_proba(Xte)[:, 1]


def oof(head, X, y, uni, V, seed, uw=1.0):
    p = np.zeros(len(y))
    for train, test in folds(y, uni, seed, V):
        w = np.where(uni[train], uw, 1.0)
        try:
            p[test] = head(X[train], y[train], X[test], w)
        except TypeError:               # the probe's heads take no weights
            p[test] = head(X[train], y[train], X[test])
    return p[uni]


def metrics(p, y):
    from sklearn.metrics import log_loss, roc_auc_score
    return {"auc": roc_auc_score(y, p), "logloss": log_loss(y, np.clip(p, 1e-4, 1 - 1e-4)),
            "kept2": kept_at(p, y, 0.02), "kept5": kept_at(p, y, 0.05)}


def paired(p, base, y, boots=2000):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    d = {"auc": [], "kept5": []}
    for _ in range(boots):
        k = rng.integers(0, len(y), len(y))
        d["auc"].append(roc_auc_score(y[k], p[k]) - roc_auc_score(y[k], base[k]))
        d["kept5"].append(kept_at(p[k], y[k], 0.05) - kept_at(base[k], y[k], 0.05))
    return {k: (float(np.mean(v)), *map(float, np.percentile(v, [2.5, 97.5]))) for k, v in d.items()}


def tune(X, y, uni, V, trials):
    """LightGBM's parameters by OOF log loss on TUNE_SEED's folds.

    Log loss and not kept@2%: the target number is decided by ~20 bad cards and
    a search on it fits the noise in those twenty (§ 14cu)."""
    import optuna
    from sklearn.metrics import log_loss
    yu = y[uni]

    def objective(t):
        params = {"learning_rate": t.suggest_float("learning_rate", 0.01, 0.1, log=True),
                  "n_estimators": t.suggest_int("n_estimators", 200, 1500, log=True),
                  "num_leaves": t.suggest_int("num_leaves", 7, 63, log=True),
                  "colsample_bytree": t.suggest_float("colsample_bytree", 0.05, 0.6),
                  "min_child_samples": t.suggest_int("min_child_samples", 5, 100, log=True),
                  "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 30, log=True)}
        uw = t.suggest_categorical("uw", [1.0, 3.0, 10.0])
        p = oof(lgbm(params), X, y, uni, V, TUNE_SEED, uw)
        return log_loss(yu, np.clip(p, 1e-4, 1 - 1e-4))

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, trials, callbacks=[lambda s, t: print(
        f"  trial {t.number}: {t.value:.4f} (best {s.best_value:.4f})", flush=True)])
    best = dict(study.best_params)
    return best, best.pop("uw")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=60)
    args = ap.parse_args()
    db = dbmod.connect()
    t0 = time.time()
    ids, X, y, uni = load(db)
    V = X[:, -VDIM:] / np.linalg.norm(X[:, -VDIM:], axis=1, keepdims=True)
    print(f"{len(y):,} cards, {uni.sum()} uniform ({y[uni].mean():.1%} reject),"
          f" {X.shape[1]} features ({time.time() - t0:.0f}s)", flush=True)

    best, uw = tune(X, y, uni, V, args.trials)
    print(f"tuned: {best} uniform weight {uw}", flush=True)
    heads = {"logistic": (logistic, 1.0), "hgb (14cu)": (hgb, 1.0),
             "lgbm default": (lgbm({}), 1.0), "lgbm tuned": (lgbm(best), uw),
             "mlp": (mlp, 1.0)}
    yu = y[uni]
    out = {"best": best, "uw": uw, "ids": ids[uni].tolist(), "y": yu.tolist(), "heads": {}}
    base = None
    for name, (head, w) in heads.items():
        t = time.time()
        ps = [oof(head, X, y, uni, V, s, w) for s in SEEDS]
        p = np.mean(ps, 0)
        per = [metrics(q, yu) for q in ps]
        m = {k: float(np.mean([r[k] for r in per])) for k in per[0]}
        out["heads"][name] = {"p": p.tolist(), "per_seed": per}
        line = "  ".join(f"{k} {v:.3f}" for k, v in m.items())
        if name == "hgb (14cu)":
            base = ps
        if base is not None and name != "hgb (14cu)":
            d = [paired(q, b, yu) for q, b in zip(ps, base)]
            line += "  | vs hgb: " + "  ".join(
                f"{k} {np.mean([x[k][0] for x in d]):+.3f} "
                f"[{np.mean([x[k][1] for x in d]):+.3f}, {np.mean([x[k][2] for x in d]):+.3f}]"
                for k in ("auc", "kept5"))
        print(f"  {name:<14} {line}  ({time.time() - t:.0f}s)", flush=True)
    # the average of two heads' ranks: a blend is a head too, and it is free
    r = lambda q: np.argsort(np.argsort(q)) / len(q)         # noqa: E731
    blend = (r(np.array(out["heads"]["lgbm tuned"]["p"])) + r(np.array(out["heads"]["mlp"]["p"]))) / 2
    print(f"  {'blend':<14} " + "  ".join(f"{k} {v:.3f}" for k, v in metrics(blend, yu).items()
                                         if k != "logloss") + "  (seed-averaged scores)")
    OOF.write_text(json.dumps(out))
    print(f"done in {time.time() - t0:.0f}s; scores in {OOF}")


if __name__ == "__main__":
    main()
