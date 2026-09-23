"""Is the taste head's `>=4` precision real, or did `prefhi` pick its own exam?

`pad/pref.py` writes `pref_pred` over the pending corpus and `/label?q=prefhi`
deals the top of that ranking, so every card answered after 2026-09-22 12:01
was *chosen by the head being scored*. Pooling those with the older gate,
random and medium decks reports a precision that is mostly the selection: on
the pooled 2,190 the `>=3.5` cut is 0.933, and on the 1,758 cards the head
never saw a say in it is 0.658.

Both halves are worth printing, because they answer different questions. The
pre-`prefhi` half is the head's precision at an arbitrary point in the corpus
ranking; the `prefhi` half is a *prospective* test of the deployed head - those
432 images were ranked before they were scored, so their 4|5 rate is what an
anneal set drawn off the top of the ranking would actually contain.

Same out-of-fold weighted ridge as `pref.score` deploys, so the numbers
describe the model in production and not a variant of it.
"""
import numpy as np

from pad import db as dbmod, suspects
from probes.pref_curve import data, model

# the single `pref.score` pass that created the deck; every `pref` answer older
# than it came off a deck with no knowledge of the head.
CUT = "2026-09-22 12:01:53+02"


def split(db, ids):
    """Boolean mask over `ids`: True where the card predates the prefhi deck."""
    early = {i for i, in db.execute(
        "SELECT image_id FROM image_facts WHERE attr='pref'"
        " AND value IN ('1','2','3','4','5') AND at < ?", (CUT,))}
    return np.array([i in early for i in ids])


def oof(X, y, g):
    """Out-of-fold prediction from the weighted ridge `pref.score` deploys."""
    from sklearn.model_selection import GroupKFold
    t = y.astype(int)
    cnt = np.array([(t == c).sum() for c in (1, 2, 3, 4, 5)], dtype=np.float32)
    w = np.array([1.0 / cnt[c - 1] for c in t])
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        mdl = model("ridge").fit(X[tr], y[tr], ridgecv__sample_weight=w[tr])
        pred[te] = np.clip(mdl.predict(X[te]), 1, 5)
    return pred


def report(name, y, pred):
    """Precision and recall of `true score >= 4` at three cuts, plus the
    quantile reading (§ 14ek) that does not depend on where the cut falls."""
    print(f"\n{name}: n={len(y)}  4|5 base {(y >= 4).mean():.3f}")
    for thr in (3.5, 4.0, 4.5):
        sel = pred >= thr
        if not sel.any():
            continue
        print(f"  cut >={thr}: picked {sel.sum():4d}"
              f"  precision {(y[sel] >= 4).mean():.3f}"
              f"  recall {(sel & (y >= 4)).sum() / max((y >= 4).sum(), 1):.3f}")
    top = np.argsort(-pred)[:max(len(pred) // 10, 1)]
    print(f"  top decile: 4|5 {(y[top] >= 4).mean():.3f}")


def main():
    db = dbmod.connect()
    X, y, g, _ = data(db)
    # data() drops ids with no vector, in sorted order - rebuild the same list
    # so the mask lines up with the rows.
    ids = sorted(i for i, in db.execute(
        "SELECT image_id FROM image_facts WHERE attr='pref'"
        " AND value IN ('1','2','3','4','5')"))
    vec = suspects.vectors(db, ids)
    ids = [i for i in ids if i in vec]
    assert len(ids) == len(y), (len(ids), len(y))
    e = split(db, ids)
    pred = oof(X, y, g)
    report("pre-prefhi (decks the head did not choose)", y[e], pred[e])
    report("prefhi-selected (prospective)", y[~e], pred[~e])
    report("pooled - reports the selection, not the head", y, pred)


if __name__ == "__main__":
    main()
