"""Deal § 14en's head its own exam: cards at its top quantiles of v36's live
reject tier, not uniform over it.

The uniform deck is spent - it read 30.0% bad on 300 cards and that is step
one's answer (§ 14en). What is unmeasured is the head's *top*, where a rule
would have to fire: 12 of 13 cards there were bad, which is a 0.684 lower
bound on thirteen cards and clears nothing.

Banded rather than one cut, for `_tiers`' reason: precision per band is what
places a threshold, where cards all drawn above one guess only say whether
that guess was lucky. A cut certifies at `BAR = 0.95` only if it observes
about 0.97, so the bands have to reach well above the q0.99 already seen.
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod, pg, suspects  # noqa: E402

ATTR = "certify:head77:top2"
HEAD = ".head77.npz"
# (share of the ranked pool, cards) - the second deck. Look one read 394 bad
# of 395 and every one of its four bands cleared `BAR = 0.95` on its own, so
# these four are redealt from the rows it did not card (entry 43 wants two
# independent looks) and four more carry the search out to 40%: the widest
# band was still 100% bad, so the edge is below the deck, not in it.
# 120 a band is what certification costs - at 100% bad the one-sided 95% bound
# is 0.05**(1/n), which needs 59 cards, and 120 still clears it with one miss.
BANDS = ((0.0005, 120), (0.002, 120), (0.01, 120), (0.05, 120),
         (0.10, 120), (0.20, 120), (0.30, 120), (0.40, 120))


def main(seed=1):
    from pad import dupes
    db = dbmod.connect()
    m = np.load(HEAD)
    w, b = m["coef"][0].astype(np.float32), float(m["b"][0])

    pool = {i for i, in db.execute(
        "SELECT i.id FROM images i WHERE i.state = 'live' AND i.tier = 'reject'"
        " AND NOT EXISTS (SELECT 1 FROM verdicts v WHERE v.image_id = i.id AND v.model = ?)"
        " AND NOT EXISTS (SELECT 1 FROM image_facts p WHERE p.image_id = i.id"
        "   AND p.attr LIKE 'certify:head77:%')",
        (suspects.ATTR,))}
    print(f"pool {len(pool):,}", flush=True)

    ids, V = dupes.vectors(db, device="cpu",
                           where="image_id IN (SELECT id FROM images WHERE tier = 'reject')")
    print(f"vectors {V.shape}", flush=True)
    s = np.empty(len(ids), np.float32)
    for k in range(0, len(ids), 100_000):
        s[k:k + 100_000] = V[k:k + 100_000].numpy().astype(np.float32) @ w + b
        print(f"  scored {min(k + 100_000, len(ids)):,}", end="\r", flush=True)
    del V

    keep = np.array([int(i) in pool for i in ids])
    ids, s = ids[keep], s[keep]
    order = np.argsort(-s)
    n = len(order)
    print(f"\nranked {n:,}; score p50 {np.median(s):.3f} max {s.max():.3f}")

    rng = np.random.default_rng(seed)
    picks, lo = [], 0
    for share, cards in BANDS:
        hi = int(n * share)
        band = order[lo:hi]
        take = rng.choice(band, min(cards, len(band)), replace=False)
        p = 1 / (1 + np.exp(-s[take]))
        print(f"  band {lo:,}-{hi:,} ({share:.2%}): {len(take)} cards,"
              f" p {p.min():.3f}-{p.max():.3f}")
        picks += [(int(ids[r]), float(1 / (1 + np.exp(-s[r]))), f"{lo}-{hi}") for r in take]
        lo = hi

    now = suspects._now()
    db.executemany(pg.FACT, [
        suspects._fact(i, ATTR, json.dumps(
            {"stratum": f"{ATTR}:{band}", "tier": "reject", "p": p, "of": n}),
            float(k), "siglip2", now)
        for k, (i, p, band) in zip(rng.permutation(len(picks)), picks)])
    db.commit()
    print(f"dealt {len(picks)} cards as {ATTR}; /label?q={ATTR}")


if __name__ == "__main__":
    main()
