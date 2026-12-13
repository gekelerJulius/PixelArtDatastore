"""Entry 5's ensemble on entry 101's content chip deck.

Entry 101's yardstick named two incumbents, wd-tagger and entry 5's ensemble
(0.8038 on the negative control, § 14z), and only wd was ever scored on the
chips. This scores the ensemble as shipped - fit on `verify.triples(tags,
1000, seed 0)`, § 14z's draw - on the chips a person answered, beside wd and
the noun head, with `content_chips.pairs`' seeded resamples so every
difference is paired over the same images. A second arm refits the same
features out-of-fold on the chips themselves, so a loss cannot be blamed on
the negative control being a different population.

    systemctl --user stop pad-pipeline.scope
    env -u PYTHONPATH PYTHONPATH=. ./gpu-job.sh ensemble-chips \
        .venv/bin/python probes/ensemble_chips.py

On the card, not CPU cores 8-19: `verify.neighbour` searches the whole corpus,
and beside the live pipeline the CPU run was killed for system memory (§ 14gv).
"""
import sys
from pathlib import Path

import numpy as np

from pad import db as dbmod, verify

sys.path.insert(0, str(Path(__file__).parent))
import content_chips as cc  # noqa: E402


def fit():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def main():
    from sklearn.model_selection import GroupKFold
    db = dbmod.connect()
    rows = cc.judged(db)
    top, wide = cc.load_vocab(), cc.load_vocab(wide=True)
    known = {k: set(wide[:k]) for k in (len(top), len(wide))}
    rows = [r for r in rows if r[1] in known[r[3].get("vocab", len(top))]]
    print(f"{len(rows)} chips on {len({r[0] for r in rows})} images,"
          f" {sum(r[2] for r in rows)} present", flush=True)

    neg = verify.triples(db, 1000, "tags", 0)
    Xn, yn, _, cols = verify.design(db, neg)
    shipped = fit().fit(Xn, yn)
    print(f"fit on the negative control: {len(neg)} pairs", flush=True)

    # design() stacks a true and a false half; a chip has one noun, so it is
    # passed as both and only the first half is kept
    q = [(i, None, n, n) for i, n, _, _ in rows]
    X = verify.design(db, q)[0][:len(q)]
    y = np.array([ok for _, _, ok, _ in rows], float)
    g = np.array([i for i, *_ in rows])
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        oof[te] = fit().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    p = {"ensemble (shipped)": shipped.predict_proba(X)[:, 1],
         "ensemble (chip OOF)": oof}
    for j, c in enumerate(cols):
        if not c.endswith("?"):
            p[c] = np.where(X[:, j + 1] > 0, X[:, j], -np.inf)
    for k, (i, n, _, c) in enumerate(rows):
        c.setdefault("ens", {})[n] = {a: v[k] for a, v in p.items()}

    scorers = {"wd-tagger": lambda n, c: c["wd"].get(n, 0.0)}
    scorers.update({k: v for k, v in cc.heads(db, rows).items() if k == "head:plain"})
    scorers.update({a: (lambda n, c, a=a: c["ens"][n][a]) for a in p})
    boot = {}
    print(f"  {'scorer':22s} same-noun pairs [95%]")
    for name, f in scorers.items():
        v, k, lo, hi, boot[name] = cc.pairs(rows, f)
        print(f"  {name:22s} {v:.3f} [{lo:.3f}, {hi:.3f}] of {k}", flush=True)
    for a in ("ensemble (shipped)", "ensemble (chip OOF)"):
        for ref in ("wd-tagger", "head:plain"):
            if ref in boot:
                d = boot[a] - boot[ref]
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                print(f"  {a} - {ref}: {np.nanmean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
