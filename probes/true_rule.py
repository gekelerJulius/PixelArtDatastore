"""A true-pixel-art pick for training data: `pref_pred` above a cutoff (§ 14fq).

Precision and recall per cutoff on the medium card's post-TRUE_SINCE answers
(all split-deck re-asks of an old "pixel art", so the precision is conditional
on that - the corpus's is for a uniform deck over the pick to say), then the
live pool each cutoff would take, and how much of it P(pixel art) >= 0.5 keeps.

    .venv/bin/python probes/true_rule.py
"""
import sys

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod, medium, util  # noqa: E402

CUTS = (2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0)

db = dbmod.connect()
rows = db.execute(
    "SELECT DISTINCT ON (a.image_id) a.value, f.value::float FROM answers a"
    " JOIN image_facts f ON f.image_id = a.image_id AND f.attr = 'pref_pred' AND f.source = 'pref_curve'"
    " WHERE a.task = 'medium' AND a.at >= ? ORDER BY a.image_id, a.at DESC, a.id DESC",
    (medium.TRUE_SINCE,)).fetchall()
t = np.array([v == medium.TRUE for v, _ in rows])
s = np.array([p for _, p in rows])
print(f"{len(t)} answers, {t.sum()} true pixel art")
for c in CUTS:
    k = s >= c
    lo, hi = util.ci(int(t[k].sum()), int(k.sum()))
    print(f"  >= {c}: precision {t[k].sum()}/{k.sum()} [{lo:.3f}, {hi:.3f}], recall {t[k].sum()}/{t.sum()}")
# one pass over the corpus: the per-band counts, summed from the top
band = db.execute(
    "SELECT floor(f.value::float * 4) / 4, count(*), count(*) FILTER (WHERE p.conf >= 0.5)"
    " FROM image_facts f JOIN images i ON i.id = f.image_id AND i.state = 'live'"
    " LEFT JOIN image_facts p ON p.image_id = f.image_id AND p.attr = ?"
    " WHERE f.attr = 'pref_pred' AND f.source = 'pref_curve' AND f.value::float >= ?"
    " GROUP BY 1", (medium.PIX, min(CUTS))).fetchall()
for c in CUTS:
    n = sum(r[1] for r in band if r[0] >= c)
    pix = sum(r[2] for r in band if r[0] >= c)
    print(f"  >= {c}: {n:,} live images, {pix:,} of them P(pixel art) >= 0.5")
