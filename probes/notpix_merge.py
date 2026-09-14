#!/usr/bin/env python
"""TODO entry 53's yardstick: `medium` already computes `notpix`'s score.

`medium._x` builds `V @ PROMPTS.T`, and `prompts()` opens with `notpix.PIXEL`
(9) then `notpix.NOT_PIXEL` (15), so `medium.notpix_of` should be
`notpix.score_vectors` on the same stored vectors. If it is, the `notpix` stage
was a second text-tower load and a second corpus pass for a number the stage
below it has for free.

Three-way, because two of the three are not the same question:

  medium  `medium.notpix_of` off the latest frozen round
  fresh   `notpix.score_vectors` with the text tower loaded *now*
  stored  what is in `stats.notpix`

    taskset -c 8-19 env PYTHONPATH=. PAD_DEVICE=cpu .venv/bin/python \\
        probes/notpix_merge.py [n]

2026-09-14, n=3,000:

  medium vs fresh    max **1.2e-07**, p50 2.2e-08 - float32 epsilon, i.e. the
                     same arithmetic. The merge is exact.
  fresh  vs stored   max **0.064**, p50 7.5e-05, and 28.5% of rows over 1e-3.

The second line is a finding, not a tolerance: `stats.notpix` is *stale*.
`emb_image` was re-embedded as one encoder on 2026-09-05 (§ 14l, § 14y) and
nothing cleared this column, whose pending set is `notpix IS NULL` - so a row
scored before the re-embed keeps a score read off the two-encoder mixture and
never re-pends. 0.064 is more than `notpix.FLOOR` itself (0.049) on a
[-0.11, +0.08] scale. Folding the write into `medium.score` repairs it as a
side effect: every round rescores the whole corpus. Repaired on 2026-09-14 by
`pad notpix --redo` (689,530 rows, ~10 min on cores 8-19 with PAD_DEVICE=cpu);
the second line now reads max 1.0e-07, p50 0.
"""
import sys

import numpy as np

from pad import embed, medium, notpix, suspects
from pad.db import connect

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000

if __name__ == "__main__":
    db = connect()
    rows = db.execute(
        "SELECT image_id, notpix FROM stats WHERE notpix IS NOT NULL"
        " AND image_id IN (SELECT image_id FROM image_probes WHERE attr = 'medium:pixel')"
        " ORDER BY random() LIMIT ?", (N,)).fetchall()
    ids = [r[0] for r in rows]
    stored = np.array([r[1] for r in rows], float)
    got = suspects.fetch(db, ids)
    keep = [k for k, i in enumerate(ids) if i in got]
    V = np.stack([got[ids[k]] for k in keep])
    stored = stored[keep]

    m = medium.load(medium.models()[-1])
    med = medium.notpix_of(medium._x(m, V))
    fresh = notpix.score_vectors(V, embed.query_text(notpix.PIXEL),
                                 embed.query_text(notpix.NOT_PIXEL))
    print(f"n={len(keep):,} of {len(ids):,} asked (the rest lost their vector)")
    for a, b, an, bn in ((med, fresh, "medium", "fresh"),
                         (fresh, stored, "fresh", "stored")):
        d = np.abs(a - b)
        print(f"  {an:7s} vs {bn:7s}  max {d.max():.4g}  p50 {np.median(d):.4g}"
              f"  over 1e-3: {(d > 1e-3).mean():.1%}")
