"""The owner's 1-5 taste score, scored onto the pending deck.

Fits inverse-frequency-weighted ridge on every `pref` answer so far - the
weighted fit is the pick when the job is "don't miss the 4s and 5s"
(docs/measured/bookkeeping.md § 14el) - and writes the prediction as
`image_facts(attr='pref_pred')` so `/label?q=prefhi` can draw a deck ordered
by predicted score instead of § 14el's uniform `pref` sample, buying more 4s
and 5s per card shown.
"""
import datetime

import numpy as np

from . import pg, suspects, variants

ATTR = "pref_pred"
SOURCE = "pref_curve"


def score(db, chunk=20_000):
    """Fit on every answered `pref` card, score every pending live non-member
    one, write a fact a chunk per commit. Yields (done, total)."""
    from probes.pref_curve import data, model
    from . import medium

    X, y, g, scored = data(db)
    t = y.astype(int)
    cnt = np.array([(t == c).sum() for c in (1, 2, 3, 4, 5)], dtype=np.float32)
    w = np.array([1.0 / cnt[c - 1] for c in t])
    mdl = model("ridge").fit(X, y, ridgecv__sample_weight=w)

    m = medium.load(sorted(medium.models())[-1])
    ids = [r[0] for r in db.execute(
        "SELECT i.id FROM images i WHERE i.state = 'live' AND i.clean_path IS NOT NULL"
        f"  AND NOT {variants.member('i')}"
        "   AND NOT EXISTS (SELECT 1 FROM image_facts a WHERE a.image_id = i.id"
        "                    AND a.attr = 'pref')")]
    now = datetime.datetime.now(datetime.UTC)
    for k in range(0, len(ids), chunk):
        part_ids = ids[k:k + chunk]
        got = suspects.fetch(db, part_ids)
        part = [i for i in part_ids if i in got]
        if part:
            V = np.stack([got[i] for i in part]).astype(np.float32)
            X = medium._x({"text": np.asarray(m["text"], dtype=np.float32)}, V)
            p = np.clip(mdl.predict(X), 1, 5)
            db.executemany(pg.FACT, [(i, ATTR, SOURCE, str(round(float(a), 3)),
                                      float(a), now) for i, a in zip(part, p)])
            db.commit()
        yield min(k + chunk, len(ids)), len(ids)
