"""Entry 99: is each head still buying accuracy with labels, and how many more?

Every task of entry 51's harness (`probes/multitask.py`), its shipped head
(`base`), on its own protocol's folds and test rows - but trained on a random
25/50/75/100% of each fold's training side. The test side never shrinks, so
the four points differ only in how many labels the head saw.

A proposed target comes from a log fit, score = a + b ln(n): the gain per
100 more labels at n is 100 b / n, so the deck stops paying once n reaches
100 b / MIN_GAIN. A flat or falling curve (b <= 0) proposes nothing. The
target is in *labels on the task*, the count `browse_label.QUEUE` compares
against; n on the training side is 4/5 of it.

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 env -u PYTHONPATH \
        PYTHONPATH=. .venv/bin/python -m probes.label_curves [pref]

`pref` is the taste head, which is not one of the harness's tasks: § 14el's
weighted ridge, macro F1 on the rounded score over `pref_curve`'s variant-
family folds - the prefhi deck's job is finding the 4s and 5s, and MAE cannot
see them.
"""
import json
import sys
import time

import numpy as np

from pad import db as dbmod
from probes import multitask as mt

OUT = dbmod.STORE / "label_curves.json"
FRACS = (0.25, 0.5, 0.75, 1.0)
# What 100 cards must buy to stay on the list: a tenth of the ±.02 interval
# the SEEN heads are read at, so a deck that cannot show itself in five
# sessions of labelling leaves.
MIN_GAIN = 0.002


def propose(t, n, ns, s, sd):
    b, _ = np.polyfit(np.log(ns), s, 1)
    gain = 100 * b / ns[-1]
    target = int(np.ceil(100 * b / MIN_GAIN / 0.8)) if b > 0 else None
    r = {"labels": n, "n_train": list(map(float, ns)), "score": list(map(float, s)),
         "seed_sd": list(map(float, sd)), "slope_ln": float(b), "gain_per_100": float(gain),
         "target": target if target and target > n else None}
    print(f"  {t:<9} {n:>6,} labels  " + "  ".join(f"{f:.0%} {v:.4f}" for f, v in zip(FRACS, s))
          + f"  | +{gain:.4f}/100 now, target {r['target']}", flush=True)
    return r


def pref():
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupKFold
    from probes import pref_curve
    X, y, g, _ = pref_curve.data(dbmod.connect())
    t = y.astype(int)
    cnt = np.bincount(t, minlength=6)
    w = 1.0 / cnt[t]
    rng = np.random.default_rng(0)
    scores = {f: [] for f in FRACS}
    for seed in mt.SEEDS:
        for f in FRACS:
            pred = np.zeros(len(y))
            for tr, te in GroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
                tr = tr if f == 1.0 else rng.choice(tr, int(f * len(tr)), replace=False)
                m = pref_curve.model("ridge").fit(X[tr], y[tr], ridgecv__sample_weight=w[tr])
                pred[te] = np.clip(m.predict(X[te]), 1, 5)
            scores[f].append(f1_score(t, np.rint(pred).astype(int), labels=[1, 2, 3, 4, 5],
                                      average="macro", zero_division=0))
    ns = np.array([f * len(y) * 0.8 for f in FRACS])
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["pref"] = propose("pref", len(y), ns, np.array([np.mean(scores[f]) for f in FRACS]),
                          np.array([np.std(scores[f]) for f in FRACS]))
    OUT.write_text(json.dumps(res, indent=1))


def main():
    if sys.argv[1:] == ["pref"]:
        return pref()
    db = dbmod.connect()
    t0 = time.time()
    d = mt.load(db)
    mt.JOBS = 8
    rng = np.random.default_rng(0)
    res = {}
    for t in mt.TASKS:
        scores = {f: [] for f in FRACS}
        for seed in mt.SEEDS:
            ys, ps = {f: [] for f in FRACS}, {f: [] for f in FRACS}
            for tr, te in mt.folds(d, t, seed):
                y = dict(zip(d["rows"][t], d["y"][t]))
                yte = np.array([y[r] for r in te])
                for f in FRACS:
                    sub = tr if f == 1.0 else rng.choice(tr, int(f * len(tr)), replace=False)
                    try:
                        p = mt.base(d, t, np.sort(sub), te)
                    except ValueError:      # a subsample that lost a class
                        continue
                    ys[f].append(yte)
                    ps[f].append(p)
            for f in FRACS:
                if ps[f]:
                    scores[f].append(mt.metric(t, np.concatenate(ys[f]), np.concatenate(ps[f])))
        n = len(d["y"][t])
        res[t] = propose(t, n, np.array([f * n * 0.8 for f in FRACS]),
                         np.array([np.mean(scores[f]) for f in FRACS]),
                         np.array([np.std(scores[f]) for f in FRACS]))
        OUT.write_text(json.dumps(res, indent=1))
    print(f"done in {time.time() - t0:.0f}s; {OUT}")


if __name__ == "__main__":
    main()
