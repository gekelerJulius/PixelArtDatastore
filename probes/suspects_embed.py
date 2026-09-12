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
  * **Both models are scored on the identical cards**, so the difference is
    paired and neither is read on what it fitted. A card enters only if it has
    both a vector and a complete scalar snapshot.
  * **The difference carries a bound, not two point estimates side by side.**
    CLAUDE.md's rule: "no significant difference" is not a result until it has
    one. The interval is a paired bootstrap over the held-out cards - resampled
    once per iteration and both models scored on that same resample, so the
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
        out[i] = (int(ok == 0), st.endswith(":random"), d)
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
        {"logisticregression__C": [0.001, 0.01, 0.1, 1.0, 10.0]},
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

    se, ce = fitted(Xe[~rnd], y[~rnd], Xe[rnd])
    ss, cs = fitted(Xs[~rnd], y[~rnd], Xs[rnd])
    yt = y[rnd]
    ae, as_ = auc(yt, se), auc(yt, ss)
    print(f"\n{'':22} {'held-out AUC':>12}   C")
    print(f"  {'1152-d embedding':20} {ae:12.4f}   {ce}")
    print(f"  {'22 scalars + cos':20} {as_:12.4f}   {cs}")
    print(f"  {'difference':20} {ae - as_:+12.4f}")

    # paired: one resample of the cards per iteration, both models read on it,
    # so the two AUCs move together exactly as much as the models agree
    rng = np.random.default_rng(SEED)
    d = []
    for _ in range(BOOT):
        b = rng.integers(0, len(yt), len(yt))
        if yt[b].sum() in (0, len(b)):
            continue
        d.append(auc(yt[b], se[b]) - auc(yt[b], ss[b]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"  paired bootstrap 95% CI on the difference: [{lo:+.4f}, {hi:+.4f}]"
          f"  ({len(d)} resamples)")
    if lo <= 0 <= hi:
        # a bar without its bound is decoration, and an interval that straddles
        # zero is not "no difference" until the effect it could have hidden is
        # stated (CLAUDE.md; § 14bh)
        print(f"  straddles zero: this sample could not detect a difference"
              f" smaller than +-{max(abs(lo), abs(hi)):.4f} AUC")
    else:
        print("  excludes zero")


if __name__ == "__main__":
    main(*sys.argv[1:])
