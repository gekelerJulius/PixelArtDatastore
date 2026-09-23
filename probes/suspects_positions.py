"""§ 14dc: does reading `_tiers`' curve off ranked cards alone move the cuts?

`next_round` used to place a card from before ranks were written by its
out-of-fold score among today's images. After a reject tier is retired every
such card the tier took sits above all of them, so it now reads only the
ranked cards (`suspects._placed`). This fits a round's model without freezing
or dealing and prints both tiers side by side: before a retire they should
agree, which is what makes dropping the unranked ones safe.

    .venv/bin/python probes/suspects_positions.py
"""
import numpy as np

from pad import db as dbmod, suspects as s

db = dbmod.connect()
m, auc = s.fit(db)
below, oof, y = m.pop("cal")
print(f"fitted on {m['n']} cards, held-out AUC {auc:.3f}", flush=True)
ids, z, names, raw, near, ok = s._features(db, s.freeze(db))
cos = np.array([near.get(int(i), (np.nan, ""))[0] for i in ids])
sc = s.score_all(db, m, ids, z, names, cos, ok)
seen = {i for i, in db.execute("SELECT image_id FROM verdicts WHERE model = ?", (s.ATTR,))}
fresh = ok & ~np.isin(ids, list(seen | s.holdout_ids(db))) & ~s._spent(db, ids, s._families(db, ids))
n = int((fresh & (sc >= 0)).sum())
asc = np.sort(sc[fresh & (sc >= 0)])

share, live = s._placed(below, n)
ranked = ~np.isnan(below)
x_old = np.where(ranked, 1 - share, 1 - np.searchsorted(asc, oof) / n)
cards = np.array(db.execute(
    "SELECT json_extract(p.value, '$.of') - json_extract(p.value, '$.rank'), v.ok"
    " FROM image_probes p JOIN verdicts v ON v.image_id = p.image_id AND v.model = ?1"
    " WHERE p.attr = ?1 AND json_extract(p.value, '$.stratum') LIKE '%:train'"
    " AND json_extract(p.value, '$.rank') >= 0", (s.ATTR,)).fetchall(), float).reshape(-1, 2)
print(f"population {n:,}; curve cards: {ranked.sum()} ranked ({(ranked & ~live).sum()} past the top),"
      f" {(~ranked).sum()} unranked, {(~ranked & (x_old <= 0)).sum()} of those above every image")
for label, x, yy in (("with unranked cards", x_old, y), ("ranked cards only", 1 - share[live], y[live])):
    tier, ceiling = s._tiers(x, yy, n)
    t = s._train_share(s._placed(cards[:, 0], n)[0], cards[:, 1], ceiling / n)
    print(f"  {label:20s} reject tier {tier:,}  train ceiling {ceiling:,}  train tier {int(t[0] * n):,}"
          f" ({t[2]}/{t[1]} rejected, ub {t[3]:.3f}, {'confirmed' if t[4] else 'NOT confirmed'})")
