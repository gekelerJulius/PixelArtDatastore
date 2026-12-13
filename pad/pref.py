"""The owner's 1-5 taste score, scored onto the pending deck.

Fits inverse-frequency-weighted ridge on every `pref` answer so far - the
weighted fit is the pick when the job is "don't miss the 4s and 5s"
(docs/measured/bookkeeping.md § 14el) - and writes the prediction as
`image_facts(attr='pref_pred')` so `/label?q=prefhi` can draw a deck ordered
by predicted score instead of § 14el's uniform `pref` sample, buying more 4s
and 5s per card shown.
"""

import numpy as np

from . import pg, suspects, variants
from .db import utcnow

ATTR = "pref_pred"
# the probe the head was first fitted in; stored on every row it has written.
SOURCE = "pref_curve"


def data(db, rejects=0):
    """(X, y, groups, scored-mask) over every answered `pref` card: SigLIP2
    vectors plus the medium model's frozen prompt cosines, grouped by variant
    family so a recolour never sits across a split. `rejects` human rejects
    fold in as a 1."""
    from . import answers, medium
    pref = {}
    for i, v in db.execute("SELECT image_id, value FROM image_facts WHERE attr='pref'"
                           " AND value IN ('1','2','3','4','5') AND " + answers.NOT_BULK):
        pref[i] = float(v)
    lab = dict(pref)
    if rejects:
        # a person's reject is a 1: `pref_save('1')` already retires through
        # `reject_image`, so the two answers land in the same place and this
        # is that equivalence read in the other direction.
        for i, in db.execute(
                "SELECT id FROM images WHERE state <> 'live' AND reason LIKE 'manual_review%'"
                " ORDER BY md5(id::text) LIMIT ?", (rejects,)):
            lab.setdefault(i, 1.0)
    ids = sorted(lab)
    vec = suspects.vectors(db, ids)
    ids = [i for i in ids if i in vec]
    V = np.stack([vec[i] for i in ids]).astype(np.float32)
    m = medium.load(sorted(medium.models())[-1])
    X = medium._x({"text": np.asarray(m["text"], dtype=np.float32)}, V)
    y = np.array([lab[i] for i in ids])
    scored = np.array([i in pref for i in ids])
    fam = dict(db.execute("SELECT image_id, family FROM image_facets"
                          " WHERE image_id = ANY(?)", (ids,)))
    g = np.array([str(fam.get(i) or i) for i in ids])
    print(f"  {len(ids):,} rows ({int(scored.sum())} scored,"
          f" {int((~scored).sum())} rejects as 1)", flush=True)
    return X, y, g, scored


def model(kind="ridge"):
    """Ridge and not LightGBM by default: ~1,000 rows against 1,280 features is
    what a linear probe is for, and it fits in a second where the tree took 20s
    under load."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 12)))
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15,
                             min_child_samples=10, verbose=-1, n_jobs=4)


def weights(y):
    """Inverse class frequency over the 1-5 scores, so the few 5s pull the
    squared-error loss as hard as the many 1s (§ 14el)."""
    t = y.astype(int)
    cnt = np.array([(t == c).sum() for c in (1, 2, 3, 4, 5)], dtype=np.float32)
    return np.array([1.0 / cnt[c - 1] for c in t])


def score(db, chunk=20_000):
    """Fit on every answered `pref` card, score every pending live non-member
    one, write a fact a chunk per commit. Yields (done, total)."""
    from . import medium

    X, y, g, scored = data(db)
    mdl = model().fit(X, y, ridgecv__sample_weight=weights(y))

    m = medium.load(sorted(medium.models())[-1])
    ids = [r[0] for r in db.execute(
        "SELECT i.id FROM images i WHERE i.state = 'live' AND i.clean_path IS NOT NULL"
        f"  AND NOT {variants.member('i')}"
        "   AND NOT EXISTS (SELECT 1 FROM image_facts a WHERE a.image_id = i.id"
        "                    AND a.attr = 'pref')")]
    now = utcnow()
    for done, part, V, gone in suspects.chunks(db, ids, chunk):
        if part:
            X = medium._x({"text": np.asarray(m["text"], dtype=np.float32)}, V)
            p = np.clip(mdl.predict(X), 1, 5)
            db.executemany(pg.FACT, [(i, ATTR, SOURCE, str(round(float(a), 3)),
                                      float(a), now) for i, a in zip(part, p)])
        if gone:
            # stamped embedded with no vector: back to `embed-image`, or the
            # row pends here forever (bg.scene_write's rule)
            db.execute("UPDATE images SET embedded_at = NULL WHERE id = ANY(?)", (gone,))
        db.commit()
        yield done, len(ids)
