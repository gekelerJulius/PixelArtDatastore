"""Does a frozen rule still fire on the same images weeks after it froze?

A round's threshold `t` is frozen with its model, but the features it scores
are *not* frozen: `_features` builds `z` from `outliers.scores`, whose `_robust`
fits the median and scale over whatever rows are live. Only `cos` (frozen
references) and `opaque_area` (raw log10) are stable. So every retirement
shifts the median and scale, which shifts every surviving image's z, which
moves it against a fixed `t`.

The direction matters more than the rate. The rows leaving are tail members -
they are rejects, drawn from outlier tails - so removing them shrinks the
robust scale and *inflates* everyone's z. That is a mechanism for an image
which scored **below** `t` when the rule froze to cross into today's fire set
having never been in the population the rule's two certification bounds are
about. `added_at` cannot catch those: they were in the corpus all along, just
scoring lower.

This is the check that has to pass before `suspects.retire_fires` acts, and it
is not the same question as the cross-model Jaccard (different model, same
instant); this is one model, two instants.

The deck's own cards are the sample with power: every card carries the frozen
snapshot of its features at draw time, so `_fires` on the snapshot is the
freeze-time verdict and today's corpus score is the verdict now. They are drawn
from outlier tails, so they over-represent the fire region - which is the point,
since drift can only change membership near the threshold.

On 2026-09-12, for v9, immediately before its fire set was retired: 1,003 live
snapshots, 199 firing both then and now, 2 firing then but not now, and
**0 firing now but not then**. Disagreement 0.0020, all of it outward, which
only ever removes images from a retire set.

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.suspects_drift v9
"""
import json
import sys

import numpy as np

from pad import db as dbmod
from pad import suspects


def drift(db, name):
    """(both, frozen_only, today_only, neither) over every live snapshot."""
    pred = suspects.rule(name)
    ids, z, names, raw, near, ok = suspects._features(db, suspects.freeze(db))
    cos = np.array([near.get(int(i), (np.nan, ""))[0] for i in ids])
    today = ok & pred(dict(zip(names, z.T)), dict(zip(names, raw.T)), cos)
    row = {int(i): k for k, i in enumerate(ids)}

    counts = [0, 0, 0, 0]
    for i, v in db.execute(
            "SELECT p.image_id, p.value FROM image_probes p"
            " WHERE (p.attr = ?1 OR p.attr LIKE 'certify:%')"
            " AND p.image_id IN (SELECT id FROM images)", (suspects.ATTR,)):
        k = row.get(i)
        if k is None:       # live but unscored: not in `ok`'s population
            continue
        was = suspects._fires(pred, json.loads(v))
        now = bool(today[k])
        counts[(0 if was else 2) + (0 if now else 1)] += 1
    return counts


def main(name="v9"):
    db = dbmod.connect()
    both, frozen_only, today_only, neither = drift(db, name)
    n = both + frozen_only + today_only + neither
    print(f"{name}: {n:,} live snapshots")
    print(f"  fires then and now        {both:,}")
    print(f"  fired then, not now       {frozen_only:,}   (outward: shrinks a retire set)")
    print(f"  fires now, NOT then       {today_only:,}   (inward: uncertified images)")
    print(f"  neither                   {neither:,}")
    if n:
        print(f"  disagreement {(frozen_only + today_only) / n:.4f}")
    # inward drift is the only direction that can put an image into a retire
    # set that no bound was ever measured on
    print("PASS" if today_only == 0 else f"FAIL: {today_only} uncertified images drifted in")


if __name__ == "__main__":
    main(*sys.argv[1:])
