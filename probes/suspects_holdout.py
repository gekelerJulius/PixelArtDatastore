"""The model search's one honest number: the frozen winner on the test deck.

`--freeze` fits `suspects.fit` (tuned LightGBM, § 14cv) and writes it before any
test card is answered, refusing if one already is - a model fitted after its
test set was read is chosen on it. `--score` reads the deck's verdicts and
scores that file once; running it again prints the same number, but there is
nothing left to tune against it, and nothing here refits.

    env -u PYTHONPATH PYTHONPATH=. CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.suspects_holdout --freeze
    env -u PYTHONPATH PYTHONPATH=. CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.suspects_holdout --score
"""
import argparse
import json

import numpy as np

from pad import db as dbmod
from pad import suspects
from probes.suspects_heads import kept_at

MODEL = dbmod.STORE / "suspect_holdout_model.json"


def answered(db):
    return db.execute("SELECT count(*) FROM verdicts WHERE model = ?", (suspects.HOLDOUT,)).fetchone()[0]


def freeze(db):
    if MODEL.exists():
        raise SystemExit(f"{MODEL} is already frozen")
    if n := answered(db):
        raise SystemExit(f"{n} test cards are already answered; the winner had to be frozen first")
    m, auc = suspects.fit(db)
    MODEL.write_text(json.dumps(m))
    print(f"frozen: {m['n']:,} cards, cv AUC {auc:.3f} -> {MODEL}")


def score(db):
    from scipy.stats import binomtest
    from sklearn.metrics import log_loss, roc_auc_score

    m = json.loads(MODEL.read_text())
    rows = db.execute(
        "SELECT p.image_id, p.value, v.ok FROM image_probes p JOIN verdicts v"
        " ON v.image_id = p.image_id AND v.model = p.attr WHERE p.attr = ?", (suspects.HOLDOUT,)).fetchall()
    vec = suspects.vectors(db, [i for i, _, _ in rows])
    p, y = [], []
    for i, v, ok in rows:
        if i not in vec:
            continue
        card = json.loads(v)
        z, raw = card["z"], card["raw"]
        if suspects.DERIVED not in z:
            z = {**z, suspects.DERIVED: float(suspects._opaque(raw["area"], raw["alpha_ratio"]))}
        p.append(float(suspects.score(m, z, card["cos"], vec[i])[0]))
        y.append(int(ok == 0))
    p, y = np.array(p), np.array(y)
    print(f"{len(y)} of {len(rows)} answered test cards scored ({y.mean():.1%} reject)")
    print(f"AUC {roc_auc_score(y, p):.3f}  log loss {log_loss(y, np.clip(p, 1e-4, 1 - 1e-4)):.3f}")
    rng = np.random.default_rng(0)
    for cap in (0.02, 0.05):
        boot = [kept_at(p[k], y[k], cap) for k in (rng.integers(0, len(y), len(y)) for _ in range(2000))]
        good = int((y == 0).sum())
        kept = kept_at(p, y, cap)
        print(f"good kept at {cap:.0%} bad: {kept:.1%} of {good} [{np.percentile(boot, 2.5):.1%},"
              f" {np.percentile(boot, 97.5):.1%}] bootstrap")
    cut = p < 0.5
    lo, hi = binomtest(int(y[cut].sum()), int(cut.sum())).proportion_ci()
    print(f"kept set at p < 0.5: {cut.sum()} cards, {y[cut].mean():.1%} bad [{lo:.1%}, {hi:.1%}]")
    # the deck was dealt minus answered images, not minus their near-copies, so
    # an AUC far above the search's 0.958 could be training cards seen twice
    _, _, tr, _ = suspects._training(db)
    tv = suspects.vectors(db, list(tr))
    T = np.stack(list(tv.values()))
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    H = np.stack([vec[i] for i, _, _ in rows if i in vec])
    far = (T @ (H / np.linalg.norm(H, axis=1, keepdims=True)).T).max(0) < 0.97
    print(f"without the {(~far).sum()} near-copies of a training card (cos >= 0.97):"
          f" AUC {roc_auc_score(y[far], p[far]):.3f} on {far.sum()} ({y[far].mean():.1%} reject)")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--freeze", action="store_true")
    g.add_argument("--score", action="store_true")
    args = ap.parse_args()
    db = dbmod.connect()
    freeze(db) if args.freeze else score(db)


if __name__ == "__main__":
    main()
