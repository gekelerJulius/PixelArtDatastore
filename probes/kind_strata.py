"""Entry 13: is a starved-kind stratum label worth more than any other kind label?

§ 14ez's flat kind curve is uniform subsampling, and the medium deck's
`:kind:<k>` strata are not uniform: they send cards to where the head rates a
rare kind likeliest. So the shipped kind head, on `medium.evaluate`'s family
folds, with one thing taken out of each fold's training side:

    all         nothing
    no_stratum  the rows a `:kind:` card produced
    no_uniform  as many other kind rows, drawn at random
    no_matched  as many other kind rows, with the stratum rows' kinds

all - no_stratum is what the stratum's labels bought, all - no_uniform what
that many ordinary ones do, and no_matched says whether the difference is the
kinds they hold or where on a kind the head sent the card. Scored on the rows
no `:kind:` card produced: a stratum row was picked by the head, so it is not
a population. `border` is the same head with "borderline" let in as a class,
which is what `medium.fit` did until this probe.

    taskset -c 8-19 env OMP_NUM_THREADS=12 env -u PYTHONPATH PYTHONPATH=. \
        .venv/bin/python -m probes.kind_strata
"""
import json
import time
from collections import Counter

import numpy as np

from pad import db as dbmod
from pad import medium, suspects, util

OUT = dbmod.STORE / "kind_strata.json"
SEEDS = (0, 1, 2)
BOOT = 2000
ARMS = ("all", "no_stratum", "no_uniform", "no_matched")
NOT_KIND = ("", medium.TRUE, medium.PIXEL, medium.NOTPIX, medium.BORDER, "unclear")


def arms(tr, strat, kind, rng):
    """{arm: training rows} for one fold's training side `tr`."""
    s, rest = tr[strat[tr]], tr[~strat[tr]]
    gone = []
    for k, n in Counter(kind[s]).items():
        pool = rest[kind[rest] == k]
        gone += list(rng.choice(pool, min(n, len(pool)), replace=False))
    return {"all": tr, "no_stratum": rest,
            "no_uniform": np.setdiff1d(tr, rng.choice(rest, len(s), replace=False)),
            "no_matched": np.setdiff1d(tr, gone)}


def recalls(ok, onehot, W):
    """(len(W), kinds) recall per kind under row weights W."""
    return (W @ (ok[:, None] * onehot)) / np.maximum(W @ onehot, 1e-9)


def main():
    from sklearn.model_selection import StratifiedGroupKFold

    db = dbmod.connect()
    t0 = time.time()
    lab = medium.labels(db, pref=False)
    vec = suspects.vectors(db, list(lab))
    card = {}
    for i, v in db.execute("SELECT image_id, value FROM image_facts WHERE attr = ?", (medium.CARD,)):
        card[i] = json.loads(v)["stratum"].split(":", 1)[1]
    counts = Counter(k for _, k in lab.values() if k not in NOT_KIND and k is not None)
    kinds = sorted(k for k, n in counts.items() if n >= medium.MIN_KIND)
    ids = [i for i in sorted(lab) if i in vec and lab[i][1] in kinds]
    brd = [i for i in sorted(lab) if i in vec and lab[i][1] == medium.BORDER]
    # the frozen round's prompt vectors: the features the shipped head reads,
    # with no text tower loaded
    m = medium.load(medium.models()[-1])
    X = medium._x(m, np.stack([vec[i] for i in ids + brd]).astype(np.float32))
    kind = np.array([lab[i][1] for i in ids])
    strat = np.array([card.get(i, "").startswith("kind:") for i in ids])
    fam = dict(db.execute("SELECT id, shape_sha FROM images WHERE shape_sha <> '' AND id = ANY(?)",
                          (ids,)))
    g = np.array([fam.get(i) or str(i) for i in ids])
    n = len(ids)
    print(f"{n:,} kind rows, {strat.sum()} from a :kind: card, {len(brd)} borderline", flush=True)

    # what a card yields, per stratum: the price of a kind label in cards
    yld = {}
    for i, s in card.items():
        if i in lab and lab[i][1] is not None:
            y = yld.setdefault(s.split(":")[0], [0, 0, 0, 0])
            y[0] += 1
            y[1] += lab[i][1] in kinds
            if s.startswith("kind:"):
                y[2] += 1
                y[3] += lab[i][1] == s.split(":", 1)[1]
    for s, (a, k, t, h) in sorted(yld.items()):
        lo, hi = util.ci(k, a)
        print(f"  {s:<7} {a:>5} answered, {k:>4} name a kind: {k / a:.3f} [{lo:.3f}, {hi:.3f}]"
              + (f"; the stratum's own kind {h}/{t}" if t else ""), flush=True)

    ok = {a: np.zeros((len(SEEDS), n), bool) for a in ARMS + ("border",)}
    for si, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        for fi, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed)
                                      .split(X[:n], kind, g)):
            for a, rows in arms(tr, strat, kind, rng).items():
                ok[a][si, te] = medium._kind_head().fit(X[rows], kind[rows]).predict(X[te]) == kind[te]
            # every borderline row on the training side: none is a test row
            Xb = np.vstack([X[tr], X[n:]])
            kb = np.r_[kind[tr], [medium.BORDER] * len(brd)]
            ok["border"][si, te] = medium._kind_head().fit(Xb, kb).predict(X[te]) == kind[te]
            print(f"  seed {seed} fold {fi}: {time.time() - t0:.0f}s", flush=True)

    ev = np.flatnonzero(~strat)
    onehot = (kind[ev, None] == np.array(kinds)[None]).astype(float)
    # this probe's own seed: the intervals below are cited
    W = np.r_[np.ones((1, len(ev))),
              np.random.default_rng(13).multinomial(len(ev), np.full(len(ev), 1 / len(ev)), BOOT)]
    R = {a: np.mean([recalls(ok[a][s][ev].astype(float), onehot, W) for s in range(len(SEEDS))], 0)
         for a in ok}
    res = {"n": n, "stratum_rows": int(strat.sum()), "eval_rows": len(ev), "counts": dict(counts),
           "yield": yld, "arms": {}, "diff": {}}

    def line(name, r):
        b = r.mean(1)
        cols = {"balanced": b, **{k: r[:, j] for j, k in enumerate(kinds)}}
        out = {k: [float(v[0]), *map(float, np.percentile(v[1:], [2.5, 97.5]))]
               for k, v in cols.items()}
        print(f"  {name:<24} " + "  ".join(f"{k[:9]} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
                                           for k, v in out.items()), flush=True)
        return out

    print(f"scored on {len(ev):,} rows no :kind: card produced, {len(SEEDS)} seeds")
    for a in ok:
        res["arms"][a] = line(a, R[a])
    for name, (a, b) in {"stratum bought": ("all", "no_stratum"),
                         "uniform bought": ("all", "no_uniform"),
                         "matched bought": ("all", "no_matched"),
                         "stratum - uniform": ("no_uniform", "no_stratum"),
                         "stratum - matched": ("no_matched", "no_stratum"),
                         "borderline as a class": ("border", "all")}.items():
        res["diff"][name] = line(name, R[a] - R[b])
    OUT.write_text(json.dumps(res, indent=1))
    print(f"done in {time.time() - t0:.0f}s; {OUT}")


if __name__ == "__main__":
    main()
