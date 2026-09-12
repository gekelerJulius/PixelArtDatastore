"""Can the stored 1152-d vector rank rejects better than the 22 hand scalars?

Entry 45. The rule entry 43 certifies is 22 hand-built scalars plus a cosine,
and § 14co priced what that reaches: 0.83% of the rejectable corpus, no
detectable signal below rank ~300k, and a fit whose labels are 90.6% positive
with only 280 drawn uniformly. Meanwhile 1.4M SigLIP2 vectors sit in the store
and reach the rule as exactly two scalars, `emb_iso` and `cos`.

The comparison has one honest form and this is it:

  * **The unbiased random stratum is held out of both models entirely.** It is
    the only sample drawn uniformly over the corpus, so it is the only one that
    asks "does this separate the corpus", rather than `fit`'s `auc_cv`, which
    asks "does this separate cards" on a 90.6%-positive sample and answers
    0.975 to a different question.
  * **All three arms are scored on the identical cards**, so every difference
    is paired and none is read on what it fitted. A card enters only if it has
    both a vector and a complete scalar snapshot. The third arm is the two
    feature sets concatenated: they are not rivals by nature - `emb_iso` and
    `cos` are already functions of the vector, and the 22 scalars measure
    palette, grid and alpha that a semantic embedding has no reason to carry -
    so "which one" is only half the question and "both" is the other half.
  * **Each difference carries a bound, not point estimates side by side.**
    CLAUDE.md's rule: "no significant difference" is not a result until it has
    one. The interval is a paired bootstrap over the held-out cards - resampled
    once per iteration and every arm scored on that same resample, so the
    correlation between them is kept rather than assumed away.

This is only askable because entry 44 kept the vectors. Before it, 4,592 of
5,110 labelled cards had been through `embed.forget` and the trainable set was
4 positives against 484 keeps - an empty positive class, not a weak one. Run
`pad suspects --recover` first; this refuses to run on an unrecovered store
rather than quietly reporting an AUC off a handful of rows.

Nothing here writes to the store, and nothing here retires anything: a better
ranking changes what is worth asking about, never the bar, which stays entry
43's two looks at lb >= 0.95.

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.suspects_embed
"""
import json
import sys

import numpy as np

from pad import db as dbmod
from pad import suspects

BOOT = 2000
SEED = 0


def cards(db):
    """One row per labelled image: (id, y, is_random, snapshot).

    The attr filter is materialised per branch rather than written as an OR,
    and the JSON is parsed in Python: the 622k `outline` rows in this table
    hold non-JSON values, and a `json_extract` sitting beside an `OR attr LIKE`
    raises `malformed JSON` over the whole query (§ 14co).
    """
    rows = db.execute(
        "SELECT p.image_id, p.value, v.ok FROM image_probes p"
        "  JOIN verdicts v ON v.image_id = p.image_id AND v.model = ?1"
        "  WHERE p.attr = ?1"
        " UNION ALL"
        " SELECT p.image_id, p.value, v.ok FROM image_probes p"
        "  JOIN verdicts v ON v.image_id = p.image_id AND v.model = ?1"
        "  WHERE p.attr LIKE 'certify:%'", (suspects.ATTR,)).fetchall()
    out = {}
    for i, v, ok in rows:
        if i in out:
            continue
        d = json.loads(v)
        st = str(d.get("stratum") or "")
        # the oldest uniform stratum is the bare name `random`, dealt before the
        # deck versioned its strata; `endswith(":random")` alone dropped its 20
        # cards into *training*, which is not the held-out set this claims
        out[i] = (int(ok == 0), st == "random" or st.endswith(":random"), d)
    return out


def vectors(db, ids, chunk=500):
    """{image_id: vector} from the live table and the retired one.

    `emb_retired` is the whole of entry 44: a rejected image's vector lives
    there and nowhere else, and it is the positive class. Both tables store
    the same L2-normalised float32 that `embed._norm` produced.
    """
    got = {}
    ids = sorted(ids)
    for tbl in ("emb_image", "emb_retired"):
        for k in range(0, len(ids), chunk):
            part = ids[k:k + chunk]
            for i, e in db.execute(
                    f"SELECT image_id, embedding FROM {tbl} WHERE image_id IN"
                    f" ({','.join('?' * len(part))})", part):
                got.setdefault(i, np.frombuffer(e, np.float32))
    return got


def scalar_matrix(snaps):
    """The 22 z-scores plus opaque_area and cos, exactly as `fit` builds them.

    Rebuilt here rather than imported because `fit` reads the store and fits in
    one step; this needs the matrix alone, on a caller-chosen row set, so that
    both models see the same cards.
    """
    names = sorted(set(snaps[0]["z"]) - suspects.SKIP - {suspects.DERIVED}) + \
        [suspects.DERIVED, "cos"]
    need = names[:-2] + ["area", "alpha_ratio"]
    keep = [k for k, c in enumerate(snaps)
            if all(c["raw"].get(n) is not None for n in need)]
    X = np.array([[snaps[k]["z"][n] for n in names[:-2]] +
                  [float(suspects._opaque(snaps[k]["raw"]["area"],
                                          snaps[k]["raw"]["alpha_ratio"])),
                   snaps[k]["cos"]] for k in keep])
    return X, np.array(keep)


def auc(y, s):
    """P(score of a positive > score of a negative), the rank statistic."""
    from scipy.stats import mannwhitneyu

    a, b = s[y == 1], s[y == 0]
    if not len(a) or not len(b):
        return float("nan")
    return mannwhitneyu(a, b, alternative="two-sided").statistic / (len(a) * len(b))


def fitted(Xtr, ytr, Xte, seed=SEED):
    """Held-out scores from a regularised logistic, C chosen on the training
    half alone. 1152 dimensions against a few thousand rows is where an
    unpenalised fit memorises, and the grid never sees the test cards."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    grid = GridSearchCV(
        make_pipeline(StandardScaler(),
                      LogisticRegression(max_iter=5000)),
        # The grid runs to 1e-5 because both vector-carrying arms picked 0.001
        # when that was the bottom of it, and a best parameter sitting on an
        # edge is a search that stopped at its own boundary. Extending it two
        # decades reproduced the run byte-for-byte - 0.001 is the optimum, not
        # the edge - so the wider grid buys nothing now and stays as the check.
        {"logisticregression__C": [1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0, 10.0]},
        scoring="roc_auc",
        cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    grid.fit(Xtr, ytr)
    return (grid.predict_proba(Xte)[:, 1],
            grid.best_params_["logisticregression__C"])


def main(_=None):
    db = dbmod.connect()
    lab = cards(db)
    vec = vectors(db, lab)
    n_ret = db.execute("SELECT count(*) FROM emb_retired").fetchone()[0]

    ids = sorted(i for i in lab if i in vec)
    y = np.array([lab[i][0] for i in ids])
    rnd = np.array([lab[i][1] for i in ids])
    snaps = [lab[i][2] for i in ids]
    print(f"emb_retired holds {n_ret:,} vectors")
    print(f"labelled cards with a vector: {len(ids):,}"
          f"  ({int(y.sum()):,} reject / {int((y == 0).sum()):,} keep)")
    if int(y[rnd].sum()) < 20:
        sys.exit("the positive class is still empty - run `pad suspects"
                 " --recover` first (entry 44); see this module's docstring")

    # one keep-mask for both models, so the difference is paired on identical
    # cards rather than on two different subsets of the same stratum
    Xs, keep = scalar_matrix(snaps)
    Xe = np.stack([vec[ids[k]] for k in keep])
    y, rnd = y[keep], rnd[keep]
    print(f"paired on {len(keep):,} cards with both a vector and a full"
          f" snapshot; held out {int(rnd.sum())} unbiased random"
          f" ({int(y[rnd].sum())} reject / {int((y[rnd] == 0).sum())} keep)")

    # The third arm is a plain concatenation, not a stack or an ensemble. The
    # two feature sets are not independent - `emb_iso` and `cos` are already
    # functions of the vector - so a meta-learner over two fitted scores would
    # be fitting the correlation on the same rows that decide the answer.
    # StandardScaler puts the 1152 vector components and the 22 scalars on one
    # scale and the shared C penalises them together. This arm wins: +0.0011
    # over the vector alone, small but clear of zero, so the scalars are not
    # redundant beside a semantic embedding (§ 14cq, and § 14cn measured the
    # same thing when `opaque_area` was worth 2.15x the fire set). The shared C
    # bounds that margin from below, not above - it lands at the vector's 0.001,
    # 1000x the scalars' own, so 22 columns are penalised at the strength 1,152
    # demand; a per-block penalty could only raise +0.0011. Entry 45's sub-item.
    arms = {"22 scalars + cos": Xs,
            "1152-d embedding": Xe,
            "both, concatenated": np.hstack([Xs, Xe])}
    yt = y[rnd]
    s, c = {}, {}
    for k, X in arms.items():
        s[k], c[k] = fitted(X[~rnd], y[~rnd], X[rnd])
    print(f"\n{'':24} {'held-out AUC':>12}   {'C':>6}  width")
    for k, X in arms.items():
        print(f"  {k:22} {auc(yt, s[k]):12.4f}   {c[k]:>6}  {X.shape[1]:5,}")

    # paired: one resample of the cards per iteration, every arm read on that
    # same resample, so the AUCs move together exactly as much as the models
    # agree. Three arms means three pairwise differences off one resample loop
    # - computing them separately would give each its own resampling noise.
    pairs = [("1152-d embedding", "22 scalars + cos"),
             ("both, concatenated", "22 scalars + cos"),
             ("both, concatenated", "1152-d embedding")]
    rng = np.random.default_rng(SEED)
    d = {p: [] for p in pairs}
    for _ in range(BOOT):
        b = rng.integers(0, len(yt), len(yt))
        if yt[b].sum() in (0, len(b)):
            continue
        a = {k: auc(yt[b], v[b]) for k, v in s.items()}
        for p in pairs:
            d[p].append(a[p[0]] - a[p[1]])
    print(f"\n  paired bootstrap 95% CI, {len(d[pairs[0]])} resamples:")
    for p in pairs:
        lo, hi = np.percentile(d[p], [2.5, 97.5])
        point = auc(yt, s[p[0]]) - auc(yt, s[p[1]])
        note = "excludes zero"
        if lo <= 0 <= hi:
            # a bar without its bound is decoration, and an interval that
            # straddles zero is not "no difference" until the effect it could
            # have hidden is stated (CLAUDE.md; § 14bh)
            note = f"straddles zero, MDE +-{max(abs(lo), abs(hi)):.4f}"
        print(f"    {p[0]:22} - {p[1]:22} {point:+.4f}"
              f"  [{lo:+.4f}, {hi:+.4f}]  {note}")

    # Variant leakage, and it is not symmetric between the arms. A copy,
    # recolour or animation frame sits at p50 cosine 0.98980 from its sibling
    # (§ 13), so a held-out card whose variant was trained on is nearly free
    # for the vector arm to score and much less so for the 22 scalars - the
    # exact shape of the trap CLAUDE.md records for wd's 0.8546 pooled against
    # 0.3382 on the non-circular subset. 96,084 live suspects say train/test
    # variant pairs are not hypothetical. Both matrices are L2-normalised
    # already, so the nearest training neighbour is one matmul.
    mx = (Xe[rnd] @ Xe[~rnd].T).max(1)
    print(f"\n  nearest training-card cosine over the held-out set:"
          f" p50 {np.median(mx):.4f}, max {mx.max():.4f}")
    print(f"  {'cut':>5} {'n':>5} " + " ".join(f"{k:>20}" for k in arms))
    for t in (1.01, 0.99, 0.98, 0.95):
        k = mx < t
        if k.sum() < 30 or yt[k].sum() in (0, int(k.sum())):
            continue
        print(f"  {t:>5} {int(k.sum()):>5} " +
              " ".join(f"{auc(yt[k], s[n][k]):20.4f}" for n in arms))


if __name__ == "__main__":
    main(*sys.argv[1:])
