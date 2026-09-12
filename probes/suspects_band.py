"""Where is the combined rule's answer actually in doubt, and how deep can it cut?

Entry 45, the half § 14cq could not answer. § 14cq measured that the vector
ranks better than the 22 scalars; it said nothing about *where* along that
ranking a person's next label is worth anything, and the deck was still
spending 200 cards a round on rank bands that came back 40/40 reject at every
round from v9 to v17. Those cards buy no information: the loop already knows
that region.

The uniform stratum answers this directly and cheaply, because it **is** the
corpus in miniature. A decile of 803 cards drawn uniformly over 1.4M images is
a decile of the corpus, so the reject rate per decile locates the crossover
without scoring a single un-labelled image. No 1.4M x 1152 matmul, no card.

Two tables:

  * **The decile sweep** - reject rate by predicted rank, with each band's
    corpus-rank equivalent. This is what the new `RANK_BINS` edges are cut on.
  * **The certified cut** - the exact two-sided lower bound at each depth,
    `binomtest(...).proportion_ci()`, the same arithmetic `tally` uses, so the
    numbers are comparable to the loop's own `BAR`. The headline is a negative
    one and it matters: **no cut clears 0.95 on this sample at any depth**, not
    because the ranking is weak but because 803 uniform cards put only 8 in the
    top 1%. The uniform stratum measures the *ranking*; certifying a *cut*
    stays the fire-set draw's job, which is why entry 43 draws `v<N>:top`.

The model is the concatenation § 14cq settled on, trained on the biased strata
only and read on the unbiased stratum alone, exactly as that probe builds it -
the arms are imported rather than re-derived so the two sections cannot drift.

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.suspects_band
"""
import sys

import numpy as np

from pad import db as dbmod
from pad import suspects
from probes.suspects_embed import auc, cards, fitted, scalar_matrix, vectors

# Corpus-rank bands, not score quantiles: the scores are top-heavy and a
# decile of *score* puts almost everything in one bin (the same reason
# RANK_BINS exists). Finer at the top, where a cut would actually be taken.
EDGES = (0, .01, .02, .05, .10, .20, .30, .40, .50, .60, .70, .80, .90, 1.0)
CUTS = (.005, .01, .02, .03, .04, .05, .06, .08, .10, .12, .15, .20, .25, .30, .40)


def held_out(db):
    """(scores, labels, C, n_train) for the combined arm on the unbiased stratum."""
    lab = cards(db)
    vec = vectors(db, lab)
    ids = sorted(i for i in lab if i in vec)
    y = np.array([lab[i][0] for i in ids])
    rnd = np.array([lab[i][1] for i in ids])
    Xs, keep = scalar_matrix([lab[i][2] for i in ids])
    Xe = np.stack([vec[ids[k]] for k in keep])
    y, rnd = y[keep], rnd[keep]
    X = np.hstack([Xs, Xe])
    if int(y[rnd].sum()) < 20:
        sys.exit("the positive class is empty - run `pad suspects --recover` first")
    s, c = fitted(X[~rnd], y[~rnd], X[rnd])
    return s, y[rnd], c, int((~rnd).sum())


def main(_=None):
    from scipy.stats import binomtest

    db = dbmod.connect()
    n = db.execute("SELECT count(*) FROM images").fetchone()[0]
    # A rule can only fire where there is a vector to score, so an image with
    # no `emb_image` row silently leaves the fire set. Worth stating once.
    gap = db.execute("SELECT count(*) FROM images WHERE id NOT IN"
                     " (SELECT image_id FROM emb_image)").fetchone()[0]
    s, y, c, ntr = held_out(db)
    o = np.argsort(-s)
    print(f"live images {n:,}, of which {gap} have no vector and can never fire")
    print(f"trained on {ntr:,} biased cards, C={c}; held out {len(y)} uniform"
          f" ({int(y.sum())} reject / {int((y == 0).sum())} keep), AUC {auc(y, s):.4f}\n")

    print(f"{'band':>12} {'corpus rank':>13} {'min p':>7} {'n':>5} {'reject rate':>12}")
    for a, b in zip(EDGES, EDGES[1:]):
        k = o[int(a * len(o)):int(b * len(o))]
        if len(k) < 5:
            continue
        print(f"{a:>5.0%}-{b:<6.0%} {int(b * n):>13,} {s[k].min():>7.3f}"
              f" {len(k):>5} {y[k].mean():>11.1%}")

    print(f"\n{'top':>6} {'cards':>6} {'rej':>5} {'precision':>10} {'exact lb':>9}"
          f" {'corpus fires':>13}  clears {suspects.BAR}")
    best = None
    for f in CUTS:
        k = o[:int(round(f * len(o)))]
        if len(k) < 5:
            continue
        r = int(y[k].sum())
        lo, _ = binomtest(r, len(k)).proportion_ci()
        if lo >= suspects.BAR:
            best = (f, len(k), lo)
        print(f"{f:>6.1%} {len(k):>6} {r:>5} {r / len(k):>10.1%} {lo:>9.4f}"
              f" {int(f * n):>13,}  {'yes' if lo >= suspects.BAR else ''}")
    if best:
        f, k, lo = best
        print(f"\ndeepest cut clearing {suspects.BAR}: top {f:.1%} = {int(f * n):,}"
              f" images (lb {lo:.4f} on {k} cards)")
    else:
        print(f"\nNo cut clears {suspects.BAR} on {len(y)} uniform cards at any depth:"
              f" the top 1% is {int(.01 * len(o))} cards, whose bound is wide however"
              f" clean they are. This sizes the *ranking*, not the cut - certifying a"
              f" cut is the fire-set draw's job (entry 43's `v<N>:top`).")


if __name__ == "__main__":
    main(*sys.argv[1:])
