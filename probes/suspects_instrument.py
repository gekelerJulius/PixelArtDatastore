"""Why the suspect loop reaches 0.83% of the rejectable corpus, and what stops it.

Entry 43's loop is precise and small. This is the evidence for *why* it is
small, taken on 2026-09-12 after v9 retired 3,642 images. Four separate
ceilings, of which only the last is a real limit:

  1. `TOP_FIRE` is a size, not a score - every rule fires on exactly its top
     5,000 regardless of where precision falls off.
  2. Below the top ~100k the ranking carries no detectable signal.
  3. The fit has never seen the corpus interior: 90.6% of its labels are
     positive, and only 280 are unbiased.
  4. Retirement deletes the vector (`ingest.retire` -> `embed.forget`) and
     severs the label from its file, so no richer representation can ever be
     trained on an image already retired.

Each `main` section prints a block and is independently runnable. Nothing here
writes; it is all SELECT plus one logistic fit on stored snapshots.

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.suspects_instrument

On 2026-09-12 the four blocks read as § 14co records them.
"""
import json
import sys

import numpy as np
from scipy.stats import binomtest, linregress

from pad import db as dbmod
from pad import suspects

# The pooled rank-decade reads, from `tally`. Kept here as data because the
# bins are pooled across seven different orderings: `N_b` (a bin's size in one
# round's ordering) and `p_b` (its precision pooled over all of them) come from
# different populations, so the profile is a *shape* and multiplying them is
# not a bound on anything. § 14co says why that conversion is refused.
BINS = {0: (200, 200), 1_000: (208, 208), 3_000: (229, 229), 10_000: (240, 240),
        30_000: (235, 240), 100_000: (211, 240), 300_000: (72, 240)}


def profile(db):
    """The precision profile by rank decade, and the base rate it sits against."""
    rows = suspects.tally(db)
    out = []
    for a, (k, n) in sorted(BINS.items()):
        lo, hi = binomtest(k, n).proportion_ci()
        out.append((a, k, n, k / n, lo, hi))

    ser = [(i, r[1], r[2]) for i in range(1, 15)
           for r in rows if r[0] == f"v{i}:random"]
    k = np.array([c for _, _, c in ser], float)
    n = np.array([b for _, b, _ in ser], float)
    lr = linregress([a for a, _, _ in ser], k / n)
    base = binomtest(int(k.sum()), int(n.sum()))
    return out, (int(k.sum()), int(n.sum()), *base.proportion_ci()), lr


def labels(db):
    """What `fit` trains on, by stratum. The point is the positive rate."""
    return db.execute("""
        SELECT CASE
                 WHEN p.attr LIKE 'certify:%' THEN 'certify cohort'
                 WHEN json_extract(p.value,'$.stratum') LIKE '%:random' THEN 'random (unbiased)'
                 WHEN json_extract(p.value,'$.stratum') LIKE '%:top' THEN 'top (fire set)'
                 WHEN json_extract(p.value,'$.stratum') LIKE '%:mid' THEN 'mid (5k-20k)'
                 WHEN json_extract(p.value,'$.stratum') LIKE '%:rank:%' THEN 'rank bins'
                 ELSE 'single-feature tails' END g,
               count(*), sum(v.ok = 0)
        FROM image_probes p
        JOIN verdicts v ON v.image_id = p.image_id AND v.model = ?1
        WHERE p.attr = ?1 OR p.attr LIKE 'certify:%'
        GROUP BY g ORDER BY 2 DESC""", (suspects.ATTR,)).fetchall()


def honest_auc(db):
    """(auc, n_train, n_test) - trained on the biased strata, scored on random.

    `fit`'s own `auc_cv` is cross-validated on a 90.6%-positive sample and
    answers a different question: how well the model separates *cards*, not
    how well it separates the corpus. The unbiased random stratum is the only
    sample that asks the second one, so it is held out entirely.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rows = db.execute(
        "SELECT p.value, v.ok, CASE WHEN p.attr LIKE 'certify:%' THEN 'c'"
        "   ELSE json_extract(p.value, '$.stratum') END"
        " FROM image_probes p"
        " JOIN verdicts v ON v.image_id = p.image_id AND v.model = ?1"
        " WHERE p.attr = ?1 OR p.attr LIKE 'certify:%'"
        " GROUP BY p.image_id", (suspects.ATTR,)).fetchall()
    cards = [json.loads(v) for v, _, _ in rows]
    y = np.array([int(ok == 0) for _, ok, _ in rows])
    rnd = np.array([bool(s and str(s).endswith(":random")) for _, _, s in rows])

    names = sorted(set(cards[0]["z"]) - suspects.SKIP - {suspects.DERIVED}) + \
        [suspects.DERIVED, "cos"]
    need = names[:-2] + ["area", "alpha_ratio"]
    keep = np.array([k for k, c in enumerate(cards)
                     if all(c["raw"].get(n) is not None for n in need)])
    X = np.array([[cards[k]["z"][n] for n in names[:-2]] +
                  [float(suspects._opaque(cards[k]["raw"]["area"],
                                          cards[k]["raw"]["alpha_ratio"])),
                   cards[k]["cos"]] for k in keep])
    y, rnd = y[keep], rnd[keep]
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    pipe.fit(X[~rnd], y[~rnd])
    return (roc_auc_score(y[rnd], pipe.predict_proba(X[rnd])[:, 1]),
            int((~rnd).sum()), int(rnd.sum()))


def orphans(db):
    """(labelled, retired, with_vector, reject_rate_with_vector).

    `ingest.retire` called `embed.forget` and nothing else, so a retired card
    kept its 22 scalars (they are in the snapshot) and lost its 1152-d vector.
    Because the loop retires what it rejects, the cards that still had one were
    almost all keeps: 488 of 5,110, 99.2% of them keeps. Not a null result, an
    empty positive class.

    **Fixed on 2026-09-12, and this now reads the repair** (§ 14cp): `retire`
    writes the vector to `emb_retired` on its way out, and `pad suspects
    --recover` re-embedded the 4,829 already orphaned. Counting only
    `emb_image` here would report the old catastrophe forever - the table this
    reads is the whole difference between "the positive class is gone" and
    4,584 positives.
    """
    rows = db.execute(
        "SELECT DISTINCT p.image_id, v.ok,"
        "   p.image_id IN (SELECT id FROM images),"
        "   EXISTS (SELECT 1 FROM emb_image e WHERE e.image_id = p.image_id)"
        "   OR EXISTS (SELECT 1 FROM emb_retired r WHERE r.image_id = p.image_id)"
        " FROM image_probes p"
        " JOIN verdicts v ON v.image_id = p.image_id AND v.model = ?1"
        " WHERE p.attr = ?1 OR p.attr LIKE 'certify:%'", (suspects.ATTR,)).fetchall()
    vec = [r for r in rows if r[3]]
    return (len(rows), sum(1 for r in rows if not r[2]), len(vec),
            sum(1 for r in vec if r[1] == 0) / max(1, len(vec)))


def refind(db):
    """(unique_correct, wrong, ambiguous, missing) for the recovery fingerprint.

    **Superseded, and kept only as the record of a wrong turn** (§ 14cp). This
    was written because § 14co read the snapshot as holding "`cos`, `near`,
    `p`, `raw`, `stratum` and no locator". It holds `path` as well - `_card`
    has always written it, and `suspects.py`'s own docstring says why: "The
    path is what lets a future head re-embed a rejected card's file." So the
    orphaned label rejoins its file by name, 4,742 of 4,829, with no wrong
    matches at all, and none of the arithmetic below was needed.

    A retired card's label is keyed by `image_id`; `rejects` is keyed by path
    and holds no id; the snapshot holds no path or sha; and `retire` deletes
    the `images` row that joined them. So rejoining an orphaned label to its
    file needs a fingerprint out of the snapshot's own `raw`, and only the six
    fields `features.extract` computes from the file alone are candidates.

    Measured the only honest way: on the *live* cards, which still have both
    halves, so a match can be checked against the truth. Two cheaper keys were
    tried and are ruled out - a temporal join on `verdicts.at` against
    `rejects.at` (42.4% unique at +-0.5s and monotonically worse when widened:
    a person retires many images a second), and `(area, n_colors)` alone
    (82/515). `true_colors` is used beside `n_colors` because the `clean`
    stage rewrites the latter after a card is drawn (502/515 against 476/515).
    """
    def key(area, colors, alpha, bytes_px, scale):
        return (int(area), int(colors) if colors is not None else -1,
                round(float(alpha), 6) if alpha is not None else -1.0,
                round(float(bytes_px), 9) if bytes_px is not None else -1.0,
                round(float(scale), 3) if scale is not None else -1.0)

    idx = {}
    for i, w, h, tc, nc, ar, by, ps in db.execute(
            "SELECT id, width, height, true_colors, n_colors, alpha_ratio,"
            "       bytes, pixel_scale FROM images"
            " WHERE width IS NOT NULL AND height IS NOT NULL"):
        a = w * h
        for c in {tc, nc}:      # either may be the one the snapshot recorded
            idx.setdefault(key(a, c, ar, by / a if a else None, ps), []).append(i)

    hit = wrong = amb = miss = 0
    for i, v in db.execute(
            "SELECT p.image_id, p.value FROM image_probes p"
            " JOIN images im ON im.id = p.image_id"
            " WHERE p.attr = ?1 OR p.attr LIKE 'certify:%'", (suspects.ATTR,)):
        d = json.loads(v)["raw"]
        c = idx.get(key(d["area"], d.get("n_colors"), d.get("alpha_ratio"),
                        d.get("bytes_px"), d.get("pixel_scale")), [])
        if len(c) == 1:
            hit, wrong = (hit + 1, wrong) if c[0] == i else (hit, wrong + 1)
        elif not c:
            miss += 1
        else:
            amb += 1
    return hit, wrong, amb, miss


def main(which="all"):
    db = dbmod.connect()

    if which in ("all", "profile"):
        rows, (bk, bn, blo, bhi), lr = profile(db)
        live = db.execute("SELECT count(*) FROM images").fetchone()[0]
        print("=== 1/2. the profile, and where it stops carrying signal ===")
        print(f"{'rank from':>10}  {'cards':>9}  prec    [exact 95%]")
        for a, k, n, p, lo, hi in rows:
            print(f"{a:>10,}  {k:>4}/{n:<4}  {p:.3f}  [{lo:.4f}, {hi:.4f}]")
        print(f"\nbase rate {bk}/{bn} = {bk / bn:.4f} [{blo:.4f}, {bhi:.4f}]"
              f"  -> {blo * live:,.0f}-{bhi * live:,.0f} rejectable of {live:,}")
        # the bottom bin against that: the CIs overlap, so "no detectable
        # signal", never "below chance"
        lo, hi = binomtest(*BINS[300_000]).proportion_ci()
        print(f"bottom bin [{lo:.4f}, {hi:.4f}] vs base [{blo:.4f}, {bhi:.4f}]:"
              f" {'OVERLAP - no detectable signal' if lo < bhi else 'disjoint'}")
        print(f"per-round random trend {lr.slope:+.5f}/round"
              f" [{lr.slope - 1.96 * lr.stderr:+.5f}, {lr.slope + 1.96 * lr.stderr:+.5f}]"
              f", p={lr.pvalue:.3f}")

    if which in ("all", "labels"):
        print("\n=== 3. what the fit trains on ===")
        tot = rej = 0
        for g, n, r in labels(db):
            print(f"  {g:22} {n:5,}  {r / n:6.1%} positive")
            tot, rej = tot + n, rej + r
        print(f"  {'TOTAL':22} {tot:5,}  {rej / tot:6.1%} positive")
        auc, ntr, nte = honest_auc(db)
        print(f"  held-out AUC, trained on {ntr:,} biased, scored on {nte} unbiased:"
              f" {auc:.4f}")

    if which in ("all", "orphans"):
        n, retired, vec, rate = orphans(db)
        print("\n=== 4. what retirement destroys ===")
        print(f"  labelled cards {n:,}; retired {retired:,};"
              f" holding a vector {vec:,} (emb_image or emb_retired)")
        print(f"  reject rate among those with a vector: {rate:.3f}"
              f"  <- {'the positive class is gone' if rate < 0.5 else 'the positive class is back (§ 14cp)'}")
        hit, wrong, amb, miss = refind(db)
        tot = hit + wrong + amb + miss
        print(f"  recovery fingerprint on {tot} live cards:"
              f" {hit} unique+correct ({hit / tot:.1%}),"
              f" {wrong} wrong, {amb} ambiguous, {miss} no match")


if __name__ == "__main__":
    main(*sys.argv[1:])
