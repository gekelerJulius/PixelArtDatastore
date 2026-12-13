"""Cards for the arrival gate (`probes/gate_combined.py`): the population it
would judge, which no deck so far has sampled.

Every reject deck to date was drawn from somewhere a model already pointed -
a suspects tier, head77's top, medium's uncertain band - so none of them says
what share of *arrivals* is bad, or what a gate's cut costs there. `uniform`
deals UNIFORM cards uniformly over live embedded rows added in the last
DAYS days: the base rate to within ~+-5 points, an unbiased AUC for every
gate, and the training rows the combined model is otherwise missing.

`bands` is the second deck, dealt from the frozen combined gate
(`probes/gate_combined.py --freeze` writes it): SAMPLE arrivals scored, cut into
BANDS by score percentile around where an auto-reject cut would sit, PER_BAND
cards each, interleaved so a half-answered deck still covers every band. What a
band's answers say is the precision of a cut at its edge - the number the uniform
deck is too thin at the top to give.

Cards land in the reject_suspect deck (`/label?q=suspects`), ahead of its
backlog because the attr is `certify:`; keep / reject / notpix as usual.
"""
import json
import sys

sys.path.insert(0, ".")
from pad import db as dbmod, pg, reject, suspects  # noqa: E402
from probes import gate_combined  # noqa: E402

UNIFORM = 400
DAYS = 14
ATTR = "certify:arrivals:uniform"
SAMPLE = 200_000
BANDS = ((0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30))   # top-% of arrivals
PER_BAND = 120
BAND_ATTR = "certify:arrivals:band"
# The second look (TODO entry 96): the owner cut at look one's top 15%, so look
# two redeals only those three bands, from a new seed and under its own attr so
# `gate_bands.py` reads the two looks apart. By look one's *p* edges, not by
# quantile: nine hours after look one the arrivals' top 15% already began at
# p 0.921 rather than 0.856 - the window's mix moves - and the cut is a p.
LOOK2 = ("gate3", "certify:arrivals:band2",
         {"0-5": (0.973, 1.0), "5-10": (0.926, 0.973), "10-15": (0.856, 0.926)})

# The blind re-ask between the looks (TODO entry 96): look two's spriters read
# 0.614 bad where look one's read 0.899, and only asking both looks' cards
# again tells a moved standard (look one's rejects now kept) from a draw or a
# hurried session (the looks' own answers repeat). Spriters carry the gap, so
# they carry the deck; pixilart, which moved 0.889 -> 0.811, is the control.
AGAIN = {"spriters": 40, "pixilart": 20}

# Look three (TODO entry 96): v2, refit on both looks' answers, dealt by
# percentile as look one was, because v2's p keeps none of v1's edges. Four
# bands of 90: the top 20% at +-0.07 per band, around where a cut would sit.
LOOK3 = ("gate4", "certify:arrivals:band3", 90, ((0, 5), (5, 10), (10, 15), (15, 20)))

# The spriters deck (TODO entry 96): v2 ranks spriters arrivals at 0.586 even in
# its top 20%, and look three's keeps and rejects include the same kind of image
# (visual-novel portraits with expression sheets) answered both ways. Every
# decile of spriters' own p, not just the top, so a spriters refit sees both ends
# and every cut's precision can be read.
SPRITERS = ("gate5", "certify:arrivals:spriters", 60,
            tuple((lo, lo + 10) for lo in range(0, 100, 10)))

# The five-score deck (TODO entry 96, 2026-09-23): v3's cuts are read off 75
# spriters and 166 pixilart 4-5s, and two runs of one fit put pixilart's 2% edge
# at 0.68 and 0.81. The owner asked for spriters 4-5s ranked by the model, then
# scores wherever labels are thinnest - pixilart, 0.6 answers per 1,000
# arrivals against spriters' 2.0. Ranked cards find 4-5s but are the easy ones,
# so the pixilart half is uniform. They ride `prefhi` (1-5 answers) by conf:
# pref_pred's conf is a predicted score, at most 5, so spriters at 6-7 and
# pixilart at 5-6 lead the deck until `pad pref-deck` rewrites them.
PREF = {"spriters": (400, "gate6", True), "pixilart": (200, "gate7", False)}

# The near-cut deck (TODO entry 96, 2026-09-23): the 374 ranked spriters 4-5s
# all sat at v3 p < 0.5 (median 0.009), so they moved the 1% cut 0.81 -> 0.69
# without one of them being near it, and the 77 older goods that were say 5% is
# lost there. Only a 4-5 near the cut measures what the cut loses: cards spread
# evenly over v3's p range (not the arrivals' density, which is thin up there),
# asked 1-5 on `prefhi`. Their own source, so `pad pref-deck` never overwrites
# them and the p they were dealt at stays in the value; conf 7-8 leads the deck.
NEAR = {"spriters": (300, "gate8", 0.3, 0.95), "pixilart": (100, "gate9", 0.5, 0.9)}
NEAR_SOURCE = "gate_near"
# what the armed gate actually retired, asked blind on AGAIN's path: the card
# renders a retired image and the answer restores nothing, so the deck measures
# the live cut without acting on it (`--retired`)
RETIRED = (200, "gate10")
# The second read (TODO entry 96 step 4, 2026-09-25): the first 200 were all
# newest pixilart, and the backlog pass then retired 3.25M from every source on
# out-of-fold numbers alone. Per source, split at p 0.9 so a band that fails
# can be restored by `pad restore --reason` plus a p range, not the whole
# source: the near band is where the out-of-fold keeps sat (every first-read
# keep was under 0.95). 100 a band bounds a 0.9 precision at +-0.06; itch and
# knownworld are 90 rows between them, so all of them.
OLDER = {"spriters": 150, "pixilart": 100, "reddit-authors": 75, "reddit": 75,
         "pixeljoint": 50, "itch": 100, "knownworld": 100}
# Before v4 is armed corpus-wide (2026-09-23): out of fold it keeps reddit's and
# pixeljoint's 4-5s but loses 3 of reddit-authors' 112, and would retire 34% of
# that source on 112 goods. So 200 of what it would retire there, uniform over
# p >= 0.71 (the lowest cut in play) and asked 1-5 on `prefhi` under their own
# source, the p in the value so any cut above it reads off the same answers.
AUTHORS = (200, "gate11", 0.71, "gate_authors")
# The active-learning round (2026-09-29): v5 re-scores a sample of what v4
# retired and the lowest p are where v4's misses concentrate - training cards.
# A picked deck says nothing about the pool's rate, so a uniform slice rides
# with it; the loop stops when the picked cards read as few 4-5s as those.
V5LOW = ("gate13", 240, 60, 200_000)
# The border deck (2026-09-29): out of fold v5 retires 1.2% of the 4-5s that sit
# near a label and 11-23% of those past far2 0.24, where ~4% of the corpus lies
# (probes/gate_border.py). Its 60 greedy picks, with 60 uniform live unlabelled
# images as the rate they are read against.
BORDER = ("gate14", 60)
# The under-cut deck (2026-10-11, § 14id): out of fold a cut of 0.70 costs ~3%
# of a source's 4-5s, but every scored row was deck-drawn, so nothing says what
# the live rows a lower cut would retire actually are. UNDER cards per band of
# v5's p, uniform inside the band, from 0.55 up to each source's own cut: a
# cut at c retires every band above c, so its read is those bands pooled.
UNDER = ("gate15", 50, (0.55, 0.60, 0.65, 0.70))
# Its answers (§ 14ie) were 86% 1-2 in every band, so 0.55 is not yet where the
# good rows start: UNDER2 reads 0.40-0.55 the same way. Pixilart is 3.4M of the
# rows in play and held 6 of the 9 4-5s, so it gets twice the cards there and
# 50 more in each of UNDER's bands (same stratum names, so they pool).
UNDER2 = ("gate16", 50, (0.40, 0.45, 0.50), 0.55)


def near(db, sample=100_000, bins=10):
    import joblib
    from probes.gate_five import V3
    fz = joblib.load(V3)
    now, rows = dbmod.utcnow(), []
    for src, (n, seed, lo, hi) in NEAR.items():
        ids = arrivals(db, sample, seed, src)
        have = {i for i, in db.execute("SELECT image_id FROM image_facts WHERE attr = 'pref_pred'"
                                       " AND image_id = ANY(?)", (ids,))}
        ids = [i for i in ids if i not in have]
        fam = dict(db.execute("SELECT image_id, family FROM image_facets WHERE image_id = ANY(?)",
                              (ids,)))
        p = {}
        for k in range(0, len(ids), 20_000):
            p.update(reject.score(db, ids[k:k + 20_000], fz))
            print(f"  {src}: scored {len(p):,}/{len(ids):,}", flush=True)
        w = (hi - lo) / bins
        per, seen, picks = -(-n // bins), set(), []
        for b in range(bins):
            got = []
            for i in (i for i in p if lo + b * w <= p[i] < lo + (b + 1) * w):
                f = fam.get(i) or -i   # one card per recolour family
                if f not in seen and len(got) < per:
                    seen.add(f)
                    got.append(i)
            print(f"  {src} p {lo + b * w:.3f}-{lo + (b + 1) * w:.3f}: {len(got)} cards")
            picks.append(got)
        # interleaved, so a half-answered deck still covers every bin
        order = [g[k] for k in range(per) for g in picks if k < len(g)][:n]
        rows += [(i, "pref_pred", NEAR_SOURCE, json.dumps({"p": round(float(p[i]), 4)}),
                  8 - k / len(order) - (src == "pixilart") / 2 / len(order), now)
                 for k, i in enumerate(order)]
    db.executemany(pg.FACT, rows)
    db.commit()
    print(f"dealt {len(rows)} cards; /label?q=prefhi")


def pref(db, sample=100_000):
    import joblib
    import numpy as np
    from pad import medium
    from probes.gate_five import V3
    fz = joblib.load(V3)
    text = np.asarray(medium.load(fz["medium"])["text"], np.float32)
    now, rows = dbmod.utcnow(), []
    for lead, (src, (n, seed, ranked)) in zip((6, 5), PREF.items()):
        ids = arrivals(db, sample if ranked else n * 3, seed, src)
        fam = dict(db.execute("SELECT image_id, family FROM image_facets WHERE image_id = ANY(?)",
                              (ids,)))
        pred = {}
        for k in range(0, len(ids), 20_000):
            vec = suspects.vectors(db, ids[k:k + 20_000])
            got = [i for i in ids[k:k + 20_000] if i in vec]
            if got:
                V = np.stack([vec[i] for i in got]).astype(np.float32)
                pred.update(zip(got, fz["pref"].predict(medium._x({"text": text}, V))))
        order = sorted(pred, key=lambda i: -pred[i]) if ranked else [i for i in ids if i in pred]
        pick, seen = [], set()
        for i in order:   # one card per recolour family
            f = fam.get(i) or -i
            if f not in seen:
                seen.add(f)
                pick.append(i)
            if len(pick) == n:
                break
        print(f"  {src}: {len(pick)} cards, predicted score {pred[pick[-1]]:.2f}-{pred[pick[0]]:.2f}")
        rows += [(i, "pref_pred", "pref_curve", str(round(float(pred[i]), 3)),
                  lead + 1 - k / n, now) for k, i in enumerate(pick)]
    db.executemany(pg.FACT, rows)
    db.commit()
    print(f"dealt {len(rows)} cards; /label?q=prefhi")


def uniform(db, n=UNIFORM, seed="gate1"):
    ids = [i for i, in db.execute(
        "SELECT i.id FROM images i WHERE i.state = 'live' AND i.embedded_at IS NOT NULL"
        f"  AND i.added_at > now() - interval '{DAYS} days'"
        "  AND NOT EXISTS (SELECT 1 FROM verdicts v WHERE v.image_id = i.id"
        "    AND v.model LIKE 'reject%')"
        " ORDER BY md5(i.id::text || ?) LIMIT ?", (seed, n))]
    now = dbmod.utcnow()
    db.executemany(pg.FACT, [
        suspects._fact(i, ATTR, json.dumps({"stratum": ATTR, "days": DAYS}),
                       float(k), "siglip2", now) for k, i in enumerate(ids)])
    db.commit()
    print(f"dealt {len(ids)} cards as {ATTR}; /label?q=suspects")


def arrivals(db, n, seed, src=None):
    return [i for i, in db.execute(
        "SELECT i.id FROM images i WHERE i.state = 'live' AND i.embedded_at IS NOT NULL"
        f"  AND i.added_at > now() - interval '{DAYS} days'"
        + ("" if src is None else f"  AND split_part(i.source, ':', 1) = '{src}'") +
        # anything a person answered: the gate never retires it (`reject.ANSWERED`),
        # and v2 was fit on it
        f"  AND NOT {reject.ANSWERED}"
        " ORDER BY md5(i.id::text || ?) LIMIT ?", (seed, n))]


def bands(db, seed="gate2", attr=BAND_ATTR, edges=None, per=PER_BAND, cuts=BANDS,
          frozen=gate_combined.FROZEN, src=None, sample=SAMPLE):
    """Deal PER_BAND cards per band: BANDS by score percentile, or with
    `edges` ({name: (lo, hi)}) by P(bad) range, the value noting each range's
    share of the scored sample."""
    import joblib
    fz = joblib.load(frozen)
    ids = arrivals(db, sample, seed, src)
    p = {}
    for k in range(0, len(ids), 20_000):
        p.update(gate_combined.score(db, ids[k:k + 20_000], fz))
        print(f"  scored {len(p):,}/{len(ids):,}", flush=True)
    order = sorted(p, key=lambda i: -p[i])
    now, rows = dbmod.utcnow(), []
    cuts = edges or {f"{lo}-{hi}": (lo, hi) for lo, hi in cuts}
    for b, (name, (lo, hi)) in enumerate(cuts.items()):
        band = ([i for i in order if lo <= p[i] < hi or hi == 1.0 and p[i] == 1.0] if edges
                else order[len(order) * lo // 100:len(order) * hi // 100])
        pick = band[::max(1, len(band) // per)][:per]
        share = len(band) / len(order)
        print(f"  {name}: p {p[band[-1]]:.3f}-{p[band[0]]:.3f}, {share:.1%} of the sample,"
              f" dealt {len(pick)}")
        rows += [suspects._fact(i, attr, json.dumps(
            {"stratum": f"{attr}:{name}", "p": round(float(p[i]), 4), "days": DAYS,
             "share": round(share, 4)}),
            k + b / 10, "siglip2", now) for k, i in enumerate(pick)]
    db.executemany(pg.FACT, rows)
    db.commit()
    print(f"dealt {len(rows)} cards as {attr}; /label?q=suspects")


def authors(db, n=AUTHORS[0], seed=AUTHORS[1], cut=AUTHORS[2]):
    ids = [i for i, in db.execute(
        "SELECT i.id FROM images i WHERE i.state = 'live' AND i.embedded_at IS NOT NULL"
        "  AND split_part(i.source, ':', 1) = 'reddit-authors'"
        f"  AND NOT {reject.ANSWERED} ORDER BY md5(i.id::text || ?)", (seed,))]
    fam = dict(db.execute("SELECT image_id, family FROM image_facets WHERE image_id = ANY(?)",
                          (ids,)))
    p = {}
    for k in range(0, len(ids), 20_000):
        p.update(reject.score(db, ids[k:k + 20_000]))
        print(f"  scored {len(p):,}/{len(ids):,}", flush=True)
    over = [i for i in ids if p.get(i, 0) >= cut]
    pick, seen = [], set()
    for i in over:   # one card per recolour family
        f = fam.get(i) or -i
        if f not in seen and len(pick) < n:
            seen.add(f)
            pick.append(i)
    print(f"  {len(over):,} of {len(p):,} at p >= {cut}; dealt {len(pick)}")
    now = dbmod.utcnow()
    # conf 9-10 leads `prefhi`, ahead of the near-cut deck's 7-8
    db.executemany(pg.FACT, [(i, "pref_pred", AUTHORS[3], json.dumps({"p": round(float(p[i]), 4)}),
                              10 - k / len(pick), now) for k, i in enumerate(pick)])
    db.commit()
    print(f"dealt {len(pick)} cards; /label?q=prefhi")


def retired(db, n=RETIRED[0], seed=RETIRED[1]):
    """Deal `n` of the gate's own retirements (`reject.V4_REASON`, not the
    recolours that followed them), uniform, into `/label?q=again`, the
    stratum naming the source and the value its `p`. A file already purged
    cannot be a card, so it is skipped, and so is a byte copy: it carries the
    same reason but no `p` of its own (198 of the first 8,802), and would be
    the same card twice."""
    import os
    rows = [(i, s, path, p) for i, s, path, p in db.execute(
        "SELECT id, split_part(source, ':', 1), path, reject_p FROM images"
        " WHERE state <> 'live' AND reason = ? AND reject_p IS NOT NULL"
        " ORDER BY md5(id::text || ?)",
        (reject.V4_REASON, seed)) if os.path.exists(path)][:n]
    added = suspects._insert(db, [
        (i, suspects.AGAIN, json.dumps({"stratum": f"gate:v4:{s}", "path": path,
                                        "p": round(float(p), 4)}), float(k), "siglip2",
         dbmod.utcnow()) for k, (i, s, path, p) in enumerate(rows)])
    print(f"{added} retired cards dealt; answer them at /label?q=again")


def older(db, seed="gate12", split=0.9):
    """`retired`'s read over every source the backlog pass retired, OLDER cards
    per source and p band, shuffled into one order so a half-answered deck
    still covers every stratum. Same path and same blindness as `retired`."""
    import os
    import numpy as np
    rng = np.random.default_rng(12)
    picks = []
    for src, n in OLDER.items():
        for band, cond in (("near", "reject_p < ?"), ("high", "reject_p >= ?")):
            rows = [(i, path, p) for i, path, p in db.execute(
                "SELECT id, path, reject_p FROM images WHERE state <> 'live' AND reason = ?"
                " AND split_part(source, ':', 1) = ? AND " + cond +
                " ORDER BY md5(id::text || ?) LIMIT ?",
                (reject.V4_REASON, src, split, seed, 2 * n)) if os.path.exists(path)][:n]
            picks += [(i, path, p, f"gate:v4:{src}:{band}") for i, path, p in rows]
            print(f"  {src} {band}: {len(rows)}")
    order = rng.permutation(len(picks))
    added = suspects._insert(db, [
        (i, suspects.AGAIN, json.dumps({"stratum": s, "path": path, "p": round(float(p), 4)}),
         float(k), "siglip2", dbmod.utcnow()) for k, (i, path, p, s) in zip(order, picks)])
    print(f"{added} retired cards dealt; answer them at /label?q=again")


def v5low(db, seed=V5LOW[0], low=V5LOW[1], uni=V5LOW[2], sample=V5LOW[3]):
    """V5LOW's deck on `/label?q=readgate`: v4's retirements no answer or card
    has touched yet, the `low` v5 scores lowest plus `uni` uniform, shuffled."""
    import os
    import numpy as np
    rows = {i: (s, path, p4) for i, s, path, p4 in db.execute(
        "SELECT id, split_part(source, ':', 1), path, reject_p FROM images i"
        " WHERE state <> 'live' AND reason = ? AND reject_p IS NOT NULL"
        "  AND NOT EXISTS (SELECT 1 FROM answers a WHERE a.image_id = i.id AND a.task = 'f:pref')"
        "  AND NOT EXISTS (SELECT 1 FROM image_facts f WHERE f.image_id = i.id"
        "    AND f.attr IN (?, 'readgate:card'))"
        " ORDER BY md5(id::text || ?) LIMIT ?", (reject.V4_REASON, suspects.AGAIN, seed, sample))}
    ids, p = list(rows), {}
    for k in range(0, len(ids), 20_000):
        p.update(reject.score(db, ids[k:k + 20_000]))
        print(f"  scored {len(p):,}/{len(ids):,}", flush=True)
    live = (i for i in sorted(p, key=p.get) if os.path.exists(rows[i][1]))
    picks = [(i, "low") for i, _ in zip(live, range(low))]
    taken = {i for i, _ in picks}
    rest = (i for i in ids if i in p and i not in taken and os.path.exists(rows[i][1]))
    picks += [(i, "uniform") for i, _ in zip(rest, range(uni))]
    print(f"  low: v5 p {p[picks[0][0]]:.4f}-{p[picks[low - 1][0]]:.4f}")
    order = np.random.default_rng(13).permutation(len(picks))
    now = dbmod.utcnow()
    added = suspects._insert(db, [
        (i, "readgate:card", json.dumps({"stratum": f"gate:v5low:{rows[i][0]}:{kind}",
                                        "path": rows[i][1], "p": round(float(p[i]), 4),
                                        "p4": round(float(rows[i][2]), 4)}),
         float(k), "siglip2", now) for k, (i, kind) in zip(order, picks)])
    print(f"{added} cards dealt; answer them at /label?q=readgate")


def border(db, seed=BORDER[0], uni=BORDER[1]):
    """probes/gate_border.py's picks plus `uni` uniform live images no answer or
    card has touched, shuffled onto `/label?q=readgate`."""
    import numpy as np
    from probes import gate_border
    picks = [(int(i), "pick") for i in np.load(gate_border.OUT)["ids"]]
    taken = {i for i, _ in picks}
    picks += [(i, "uniform") for i, in db.execute(
        "SELECT id FROM images i WHERE state = 'live'"
        "  AND NOT EXISTS (SELECT 1 FROM answers a WHERE a.image_id = i.id)"
        "  AND NOT EXISTS (SELECT 1 FROM image_facts f WHERE f.image_id = i.id"
        "    AND f.attr IN (?, 'readgate:card'))"
        " ORDER BY md5(id::text || ?) LIMIT ?", (suspects.AGAIN, seed, uni * 2))
        if i not in taken][:uni]
    ids = [i for i, _ in picks]
    p = reject.score(db, ids)
    row = {i: (s, path) for i, s, path in db.execute(
        "SELECT id, split_part(source, ':', 1), path FROM images WHERE id = ANY(?)", (ids,))}
    order = np.random.default_rng(14).permutation(len(picks))
    now = dbmod.utcnow()
    added = suspects._insert(db, [
        (i, "readgate:card", json.dumps({"stratum": f"gate:border:{row[i][0]}:{kind}",
                                        "path": row[i][1], "p": round(float(p[i]), 4)}),
         float(k), "siglip2", now) for k, (i, kind) in zip(order, picks)])
    print(f"{added} cards dealt; answer them at /label?q=readgate")


def under(db, seed=UNDER[0], per=UNDER[1], edges=UNDER[2], top=None, srcs=None):
    """UNDER's deck on `/label?q=readgate`: live images under their source's
    cut that no answer or card has touched, `per` per band of v5's p. The last
    band ends at `top`, or at the source's cut."""
    import os
    import numpy as np
    picks = []
    for src in srcs or reject.CUT:
        cut = top or reject.CUT[src]
        # the stored reject_p is v4's on older rows, so it only narrows the pool; the band is v5's own p
        rows = {i: path for i, path in db.execute(
            "SELECT id, path FROM images i WHERE state = 'live' AND split_part(source, ':', 1) = ?"
            "  AND reject_p BETWEEN ? AND ?"
            "  AND NOT EXISTS (SELECT 1 FROM answers a WHERE a.image_id = i.id)"
            "  AND NOT EXISTS (SELECT 1 FROM image_facts f WHERE f.image_id = i.id"
            "    AND f.attr IN (?, 'readgate:card'))"
            " ORDER BY md5(id::text || ?) LIMIT 6000", (src, edges[0] - 0.05, cut, suspects.AGAIN, seed))}
        db.rollback()
        p = reject.score(db, list(rows))
        for lo, hi in zip(edges, edges[1:] + (cut,)):
            got = [i for i in rows if lo <= p.get(i, -1) < hi and os.path.exists(rows[i])][:per]
            picks += [(i, rows[i], p[i], f"gate:under:{src}:{lo:.2f}-{hi:.2f}") for i in got]
            print(f"  {src} {lo:.2f}-{hi:.3f}: {len(got)}", flush=True)
    order = np.random.default_rng(15).permutation(len(picks))
    now = dbmod.utcnow()
    added = suspects._insert(db, [
        (i, "readgate:card", json.dumps({"stratum": s, "path": path, "p": round(float(q), 4)}),
         float(k), "siglip2", now) for k, (i, path, q, s) in zip(order, picks)])
    print(f"{added} cards dealt; answer them at /label?q=readgate")


def again(db, seed=0):
    """Deal AGAIN cards per look and source, shuffled into one order, on
    `suspects.AGAIN`'s path: blind, answer kept apart, nothing retired.
    `suspects.again_tally` reads it by stratum."""
    import numpy as np
    rng = np.random.default_rng(seed)
    picks = []
    for look, attr in (("gate1", BAND_ATTR), ("gate2", LOOK2[1])):
        rows = db.execute(
            "SELECT f.image_id, split_part(i.source, ':', 1), i.path FROM image_facts f"
            " JOIN images i ON i.id = f.image_id WHERE f.attr = ?"
            # look one's 15-30 bands are below the cut, and look two dealt none
            "  AND pad_json(f.value)->>'stratum' ~ ':(0-5|5-10|10-15)$'"
            "  AND NOT EXISTS (SELECT 1 FROM image_facts q WHERE q.image_id = f.image_id"
            "    AND q.attr = ?) ORDER BY f.image_id", (attr, suspects.AGAIN)).fetchall()
        for src, n in AGAIN.items():
            pool = [(i, path) for i, s, path in rows if s == src]
            for k in rng.choice(len(pool), min(n, len(pool)), replace=False):
                picks.append((*pool[k], f"again:{look}:{src}"))
    now, order = dbmod.utcnow(), rng.permutation(len(picks))
    added = suspects._insert(db, [
        (i, suspects.AGAIN, json.dumps({"stratum": s, "path": path}), float(k), "siglip2", now)
        for k, (i, path, s) in zip(order, picks)])
    print(f"{added} cards re-dealt; answer them at /label?q=again")


if __name__ == "__main__":
    db = dbmod.connect()
    if "--v5low" in sys.argv:
        v5low(db)
    elif "--border" in sys.argv:
        border(db)
    elif "--under2" in sys.argv:
        seed, per, edges, top = UNDER2
        under(db, seed, per, edges, top)
        under(db, seed, per, edges, top, srcs=("pixilart",))     # the cards above are carded, so these are the next 50
        under(db, seed, srcs=("pixilart",))
    elif "--under" in sys.argv:
        under(db)
    elif "--authors" in sys.argv:
        authors(db)
    elif "--older" in sys.argv:
        older(db)
    elif "--retired" in sys.argv:
        retired(db)
    elif "--near" in sys.argv:
        near(db)
    elif "--pref" in sys.argv:
        pref(db)
    elif "--again" in sys.argv:
        again(db)
    elif "--spriters" in sys.argv:
        seed, attr, per, cuts = SPRITERS
        bands(db, seed, attr, per=per, cuts=cuts, frozen=gate_combined.V2[0], src="spriters",
              sample=100_000)
    elif "--look3" in sys.argv:
        seed, attr, per, cuts = LOOK3
        bands(db, seed, attr, per=per, cuts=cuts, frozen=gate_combined.V2[0])
    elif "--look2" in sys.argv:
        bands(db, *LOOK2)
    else:
        bands(db) if "--bands" in sys.argv else uniform(db)
