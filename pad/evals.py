"""`pad evals`: every stored head's predictions against the owner's key, once a
night, into `evals`.

Each head was scored once, by the probe that fit it, and drift was found by
accident: `notpix` was stale on 28.5% of rows before anyone looked (§ 14de).
So this reads what the pipeline *consumes* - the stored column, not a refit -
against labels that are already in the store. The key barely moves between
runs (labelling is in decks, not daily), so a metric that moves is a column
that moved: a re-embed, a refit, a head scored on the wrong vectors. A run is
flagged where a value leaves the previous run's interval, which is the key's
own sampling noise - smaller than that is not a drift this key can see.

These are not the heads' accuracies. Medium, reject and scene read rows their
head may have trained on; only taste is held out by construction
(`pref.score` scores only rows with no answer, so an answered row with a
prediction was answered after it). Quote the probe for accuracy, this for
"did it change".
"""
import numpy as np

from .db import utcnow
from .util import ci

BOOTS = 200

# (head, metric, SQL -> (prediction, label)). The newest answer wins, as in
# every deck's tally.
AUC = {
    # borderline is a 0 (§ 14fq); `unclear` is no answer
    "medium": "SELECT pix_conf, human_medium IN ('pixel art', 'true pixel art')"
              " FROM images WHERE human_medium IS NOT NULL AND human_medium <> 'unclear'"
              " AND pix_conf IS NOT NULL",
    # 'false' is a retire (answers.RETIRE), and reject_p is P(bad)
    "reject": "SELECT i.reject_p, a.value = 'false' FROM (SELECT DISTINCT ON (image_id)"
              " image_id, value FROM answers WHERE task = 'v:reject_suspect'"
              " ORDER BY image_id, at DESC) a JOIN images i ON i.id = a.image_id"
              " WHERE i.reject_p IS NOT NULL",
    # bg.SCENE's test set: 'scene' against 'right' (a canvas, called right)
    "scene": "SELECT i.scene_p, a.value = 'scene' FROM (SELECT DISTINCT ON (image_id)"
             " image_id, value FROM answers WHERE task = 'f:bg'"
             " ORDER BY image_id, at DESC) a JOIN images i ON i.id = a.image_id"
             " WHERE a.value IN ('scene', 'right') AND i.scene_p IS NOT NULL",
}
# `value`, not `conf`, and pref.SOURCE only: the gate decks write their own
# `pref_pred` rows and use `conf` as `prefhi`'s deal order - up to 10, on 600
# `pref_curve` rows too - so `conf` read MAE 1.30 where `value` reads the head.
# bulk:* and rescore:* decks are one keypress over a whole folder, not a card
# each (probes/pref_decompose.py).
TASTE = ("SELECT f.value::float8, a.value::float8 FROM (SELECT DISTINCT ON (image_id)"
         " image_id, value FROM answers WHERE task = 'f:pref'"
         " AND coalesce(deck, '') NOT LIKE 'bulk:%' AND coalesce(deck, '') NOT LIKE 'rescore:%'"
         " ORDER BY image_id, at DESC) a"
         " JOIN image_facts f ON f.image_id = a.image_id AND f.attr = 'pref_pred' AND f.source = ?"
         " WHERE a.value IN ('1', '2', '3', '4', '5')")
# a chip outside the head's vocabulary is one it cannot say, so not a miss
NOUNS = ("SELECT v.ok, EXISTS (SELECT 1 FROM image_tags t WHERE t.image_id = v.image_id"
         "  AND t.tag = v.noun AND t.source = ?)"
         " FROM (SELECT DISTINCT ON (image_id, model) image_id, substr(model, 6) noun, ok"
         "  FROM verdicts WHERE model LIKE 'noun:%' ORDER BY image_id, model, at DESC) v"
         " JOIN images i ON i.id = v.image_id"
         " WHERE i.nountag_at IS NOT NULL AND v.noun = ANY(?)")


def _boot(fn, *cols, seed=0):
    """(point, lo, hi): a 95% bootstrap over rows, seeded so two runs on the
    same rows give the same interval and only a real move flags."""
    rng = np.random.default_rng(seed)
    n, got = len(cols[0]), []
    for _ in range(BOOTS):
        i = rng.integers(0, n, n)
        try:
            got.append(fn(*(c[i] for c in cols)))
        except ValueError:    # a resample with one class
            pass
    lo, hi = np.quantile(got, [0.025, 0.975])
    return float(fn(*cols)), float(lo), float(hi)


def measure(db):
    """[(head, metric, value, lo, hi, n)] for every head that has a key."""
    from sklearn.metrics import roc_auc_score
    from . import nouns, pref
    out = []
    for head, sql in AUC.items():
        r = np.array(db.execute(sql).fetchall(), float)
        if len(r) and 0 < r[:, 1].sum() < len(r):
            out.append((head, "auc", *_boot(roc_auc_score, r[:, 1], r[:, 0]), len(r)))
    r = np.array(db.execute(TASTE, (pref.SOURCE,)).fetchall(), float)
    if len(r):
        out.append(("taste", "mae", *_boot(lambda p, y: np.abs(p - y).mean(), r[:, 0], r[:, 1]),
                    len(r)))
    r = np.array(db.execute(NOUNS, (nouns.SOURCE, list(nouns.head()["vocab"]))).fetchall(), bool)
    if len(r):
        y, t = r[:, 0], r[:, 1]
        for metric, k, n in (("precision", (y & t).sum(), t.sum()), ("recall", (y & t).sum(), y.sum())):
            if n:
                out.append(("nouns", metric, k / n, *ci(k, n), int(n)))
    return out


def run(db):
    """Measure, store, and return [(row, previous row or None, flagged)]."""
    now, rows = utcnow(), measure(db)
    report = []
    for head, metric, v, lo, hi, n in rows:
        prev = db.execute("SELECT value, lo, hi, n, at FROM evals WHERE head = ? AND metric = ?"
                          " ORDER BY at DESC LIMIT 1", (head, metric)).fetchone()
        flag = prev is not None and prev["lo"] is not None and not prev["lo"] <= v <= prev["hi"]
        report.append(((head, metric, v, lo, hi, n), prev, flag))
        db.execute("INSERT INTO evals (head, metric, at, value, lo, hi, n) VALUES (?,?,?,?,?,?,?)",
                   (head, metric, now, v, lo, hi, n))
    db.commit()
    return report
