"""Which deck dealt each `pref` score answered before `pref_deck` was written
(2026-09-25). One pass; `browse_label.pref_save` records the deck from here on.

The scores themselves carry no deck, but the decks leave fingerprints on
`pref_pred`, which `/label?q=prefhi` reads ORDER BY conf DESC and nothing
deletes:

  * answered before `CUT`, the first `pref.score` pass: uniform - no head yet.
  * no `pref_pred` row: uniform - `prefhi` only deals rows that have one, and
    `pref` draws over every live id, arrivals after the pass included.
  * `pref_curve`, conf exactly 5.0: the ranked deck. The pass clipped to 1-5,
    so 5,627 of 4.29M rows tie at the top and `prefhi` dealt from them; a
    uniform card lands there 0.13% of the time, ~1 of the 561 below.
  * `pref_curve`, conf < 5.0: uniform. Their buckets spread over the whole
    1-5 range at 10% 4-5s, the uniform deck's rate, not the ranked 98.6%.
  * conf > 5: a `probes/gate_deck.py` deck riding `prefhi` - PREF's spriters
    (6-7, ranked) and pixilart (5-6, uniform over arrivals), NEAR, AUTHORS.

Written under source 'inferred' so the rule's rows never pass for recorded ones.
"""
import sys

sys.path.insert(0, ".")
from pad import db as dbmod, pg  # noqa: E402
from probes.pref_anneal import CUT  # noqa: E402

RULE = """
SELECT f.image_id, f.at, CASE
  WHEN f.at < ? OR p.image_id IS NULL THEN 'pref'
  WHEN p.source = 'pref_curve' AND p.conf < 5 THEN 'pref'
  WHEN p.source = 'pref_curve' AND p.conf = 5 THEN 'prefhi'
  WHEN p.source = 'pref_curve' AND p.conf <= 6 THEN 'prefhi:gate7-pixilart-uniform'
  WHEN p.source = 'pref_curve' THEN 'prefhi:gate6-spriters-ranked'
  WHEN p.source = 'gate_near' THEN 'prefhi:gate-near'
  ELSE 'prefhi:' || p.source END
FROM image_facts f
-- 39 cards carry a `pref_curve` row under their gate deck's; the higher conf
-- is the one `prefhi` dealt them by
LEFT JOIN LATERAL (SELECT * FROM image_facts p WHERE p.image_id = f.image_id
  AND p.attr = 'pref_pred' ORDER BY p.conf DESC LIMIT 1) p ON true
WHERE f.attr = 'pref' AND NOT EXISTS (SELECT 1 FROM image_facts d
  WHERE d.image_id = f.image_id AND d.attr = 'pref_deck')"""


def main():
    db = dbmod.connect()
    rows = db.execute(RULE, (CUT,)).fetchall()
    db.executemany(pg.FACT_KEEP, [(i, "pref_deck", "inferred", deck, None, at)
                                  for i, at, deck in rows])
    db.commit()
    for r in db.execute("SELECT source, value, count(*) FROM image_facts"
                        " WHERE attr = 'pref_deck' GROUP BY 1, 2 ORDER BY 1, 2"):
        print(*r)


if __name__ == "__main__":
    main()
