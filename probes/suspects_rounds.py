"""Did the rounds improve the model? Prospectively, not by cross-validation.

`fit`'s `auc_cv` fell 0.980 -> 0.938 from v17 to the fourth `v23` while every
`:top` got cleaner, because uncertainty sampling feeds the pool exactly the
cards the model gets wrong: a cross-validated AUC over a pool that keeps adding
its hardest cases measures the pool. Here each deck is scored by a refit on
only the verdicts written before that deck was dealt, so every number is on
cards no fit had seen. Two tables:

  1. per deck, scored by the model of its own time - what each round faced;
  2. one fixed test set, the last answered deck, scored by every earlier
     cutoff - the same cards throughout, so the rows are comparable.

Nothing writes. CPU only: taskset it off the llama-swap cores.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.suspects_rounds
"""
import json

import numpy as np

from pad import db as dbmod
from pad import suspects

DECKS = 10


def cards(db):
    """(ids, X, y, verdict time) exactly as `fit` builds them."""
    rows = db.execute(
        "SELECT p.image_id, p.value, v.ok, v.at FROM image_probes p"
        " JOIN verdicts v ON v.image_id = p.image_id AND v.model = ?1"
        " WHERE p.attr = ?1 OR p.attr LIKE 'certify:%' GROUP BY p.image_id",
        (suspects.ATTR,)).fetchall()
    cs = [json.loads(v) for _, v, _, _ in rows]
    names = sorted(set(cs[0]["z"]) - suspects.SKIP - {suspects.DERIVED}) + \
        [suspects.DERIVED, "cos"]
    need = names[:-2] + ["area", "alpha_ratio"]
    keep = [k for k, c in enumerate(cs) if all(c["raw"].get(n) is not None for n in need)]
    vec = suspects.vectors(db, [rows[k][0] for k in keep])
    keep = [k for k in keep if rows[k][0] in vec]
    X = np.array([[cs[k]["z"][n] for n in names[:-2]] +
                  [float(suspects._opaque(cs[k]["raw"]["area"], cs[k]["raw"]["alpha_ratio"])),
                   cs[k]["cos"]] + list(vec[rows[k][0]]) for k in keep])
    return (np.array([rows[k][0] for k in keep]), X,
            np.array([int(rows[k][2] == 0) for k in keep]), np.array([rows[k][3] for k in keep]))


def refit(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)


def row(p, y):
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else float("nan")
    return f"auc {auc:.3f}  brier {np.mean((p - y) ** 2):.3f}"


def main():
    db = dbmod.connect()
    ids, X, y, vat = cards(db)
    dealt = {i: (at, s) for i, at, s in db.execute(
        "SELECT image_id, at, json_extract(value, '$.stratum') FROM image_probes"
        " WHERE attr = ? AND json_extract(value, '$.model') IS NOT NULL", (suspects.ATTR,))}
    at = np.array([dealt.get(int(i), (np.nan, ""))[0] for i in ids])
    st = np.array([dealt.get(int(i), (0, ""))[1].split(":")[-1] for i in ids])
    decks = [t for t in sorted({t for t, _ in dealt.values()}) if (at == t).any()][-DECKS:]

    print("1. each deck under the model of its own time (refit on verdicts before the deal)")
    models = {}
    for t in decks:
        train, test = vat < t, at == t
        models[t] = m = refit(X[train], y[train])
        p = m.predict_proba(X[test])[:, 1]
        parts = []
        for name in ("top", "uncertain", "random", "keep", "rejectable"):
            k = st[test] == name
            if k.any():
                parts.append(f"{name} {y[test][k].sum()}/{k.sum()} rej, mean p {p[k].mean():.2f}")
        print(f"  {np.datetime64(int(t), 's')}  train {train.sum():>5}  test {test.sum():>3}"
              f"  {row(p, y[test])}  | " + "; ".join(parts), flush=True)

    last = decks[-1]
    test = at == last
    print(f"\n2. the last answered deck ({test.sum()} cards) under every earlier cutoff")
    for t in decks:
        k = test & (st != "top")
        print(f"  cutoff {np.datetime64(int(t), 's')}  train {(vat < t).sum():>5}"
              f"  all: {row(models[t].predict_proba(X[test])[:, 1], y[test])}"
              f"  non-top: {row(models[t].predict_proba(X[k])[:, 1], y[k])}", flush=True)


if __name__ == "__main__":
    main()
