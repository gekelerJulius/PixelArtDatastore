"""Entry 12: is there a usable wd-tagger threshold? Precision per confidence band.

The stage keeps tag names above 0.35 and throws the probability away, and the
826 chip verdicts still valid against today's tags (tag in the current caption,
answered after it was written) say 0.844 for everything above that cut and
nothing about any band. So: re-tag a sample with `caption.tagger(scores=True)`
- the pipeline's own forward pass and BGR/pad rules, at a floor of 0.05 instead
of 0.35 - and deal cards whose chips are tags drawn to fill probability bands,
including the three below today's cut that nobody has ever been shown.

Answers are `tagc:<tag>` verdicts, not `tag:<tag>`: `bench.tag_precision` and
the tags deck's done predicate count every `tag:` row as a shipped tag, and a
0.08 tag judged wrong would read there as the tagger's precision falling.

**The yardstick, written before any card is answered.** Per band, precision
with a 95% bootstrap interval clustered by image (§ 5: a card's chips share one
image). A threshold t is usable if the precision of *every* tag at >= t has a
lower bound at or above **0.844** - what today's 0.35 cut earns on the old chips
- so moving the cut must not make the names less trustworthy than they are. If
no t below 0.35 clears it, the answer is "keep 0.35"; if 0.35 itself does not
clear it on the deck, the answer is "there is no usable threshold", and entry
12 closes on that sentence.

    ./gpu-job.sh tagconf env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.tag_confidence --draw
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.tag_confidence --tally

`--share` is the half the tally cannot give (§ 14dm): the deck is dealt to fill
bands, so it says what a 0.50 cut keeps and nothing about how much of what ships
today it drops. That needs every tag on a hash sample of the corpus, re-scored.

    ./gpu-job.sh tagshare env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.tag_confidence --share
"""
import argparse
import json
import time
from collections import Counter

import numpy as np

from pad import db as dbmod

CARD, OLD = "tagconf:card", "tagconf:old"
PREFIX = "tagc:"
FLOOR = 0.05
EDGES = (0.05, 0.15, 0.25, 0.35, 0.5, 0.7, 0.9, 1.0001)
PER_BAND = 60           # tags per band: an exact interval of about +-0.12 at 0.8
PER_CARD = 6            # chips on one image, so a band is not one image's opinion
PER_TAG = 3             # per (band, tag): "no humans" would otherwise fill the top band
SAMPLE = 3000
BAR = 0.844
SHIPPED = 0.35          # caption.tagger's thresh


def band(p):
    return int(np.searchsorted(EDGES, p, side="right")) - 1


def fill(scored, per_band=PER_BAND, per_card=PER_CARD, per_tag=PER_TAG):
    """{image: {tag: p}} dealt from `scored` - [(image, {tag: p})] in draw order -
    so each band gets `per_band` tags. Greedy in draw order, the starving band
    first within an image, so the deck stays a hash sample of images."""
    need = Counter({b: per_band for b in range(len(EDGES) - 1)})
    seen = Counter()
    cards = {}
    for i, tags in scored:
        take = {}
        for t, p in sorted(tags.items(), key=lambda tp: -need[band(tp[1])]):
            b = band(p)
            if len(take) == per_card or need[b] <= 0 or seen[b, t] >= per_tag:
                continue
            take[t] = p
            need[b] -= 1
            seen[b, t] += 1
        if take:
            cards[i] = take
        if not +need:
            break
    return cards, need


def tag(db, ids):
    """[(image, {tag: p})] for `ids`, at FLOOR, off the cleaned files."""
    from pad import caption
    paths = dict(db.execute("SELECT id, clean_path FROM images WHERE id IN (%s)"
                            % ",".join(map(str, ids))))
    order = []

    def images():
        for i in ids:
            im = caption.prepare(paths[i])
            if im is not None:
                order.append(i)
                yield im
    out, t0 = [], time.time()
    for k, (_, scores) in enumerate(caption.tagger(images(), thresh=FLOOR, scores=True)):
        out.append((order[k], scores))
        if k % 500 == 0:
            print(f"  tagged {k:,} ({k / max(1e-9, time.time() - t0):.0f} img/s)", flush=True)
    return out


def draw(db):
    old = [i for i, in db.execute(
        "SELECT DISTINCT v.image_id FROM verdicts v JOIN captions c"
        "  ON c.image_id = v.image_id AND c.model = 'wd-tagger'"
        " JOIN images i ON i.id = v.image_id"
        " WHERE v.model LIKE 'tag:%' AND v.at > c.created_at AND i.clean_path IS NOT NULL")]
    # the tags deck's own draw: the § 2c hash order, minus a person's "not pixel art"
    pool = [i for i, in db.execute(
        "SELECT i.id FROM images i WHERE i.clean_path IS NOT NULL"
        " AND NOT EXISTS (SELECT 1 FROM verdicts v WHERE v.image_id = i.id"
        "   AND v.model = 'is_pixel_art' AND v.ok = 0)"
        " AND i.id NOT IN (SELECT image_id FROM image_probes WHERE attr = ?)"
        " ORDER BY (i.id * 2654435761) % 1000003 LIMIT ?", (CARD, SAMPLE))]
    scored = tag(db, old + pool)
    now = time.time()
    rows = [(i, OLD, json.dumps({"tags": s}), 0.0, "wd-tagger", now)
            for i, s in scored if i in set(old)]
    cards, short = fill([(i, s) for i, s in scored if i not in set(old)])
    rows += [(i, CARD, json.dumps({"tags": s}), min(s.values()), "wd-tagger", now)
             for i, s in cards.items()]
    db.executemany("INSERT OR REPLACE INTO image_probes VALUES (?,?,?,?,?,?)", rows)
    db.commit()
    print(f"{len(cards)} cards, {sum(map(len, cards.values()))} chips; {len(old)} old images scored;"
          f" bands still short: {dict(+short) or 'none'}. Answer them at /label?q=tagconf")


def judged(db):
    """[(image, tag, p, ok)]: the deck's answers, and the old chips that are
    still valid, each with the probability the tagger gives today."""
    out = []
    for attr, prefix in ((CARD, PREFIX), (OLD, "tag:")):
        for i, v in db.execute("SELECT image_id, value FROM image_probes WHERE attr = ?", (attr,)):
            p = json.loads(v)["tags"]
            for m, ok in db.execute("SELECT model, ok FROM verdicts WHERE image_id = ? AND model LIKE ?",
                                    (i, prefix + "%")):
                t = m[len(prefix):]
                if t in p:
                    out.append((i, t, p[t], ok))
    return out


def interval(rows, boots=2000):
    """Precision and a 95% bootstrap interval over images, not chips."""
    by = {}
    for i, _, _, ok in rows:
        by.setdefault(i, []).append(ok)
    imgs = list(by)
    k = np.array([sum(by[i]) for i in imgs])
    n = np.array([len(by[i]) for i in imgs])
    rng = np.random.default_rng(0)
    s = [k[j].sum() / n[j].sum() for j in (rng.integers(0, len(imgs), len(imgs)) for _ in range(boots))]
    return k.sum() / n.sum(), *np.percentile(s, [2.5, 97.5])


def tally(db):
    rows = judged(db)
    print(f"{len(rows)} judged chips on {len({r[0] for r in rows})} images")
    print("  band          n   precision  95% (by image)")
    for b in range(len(EDGES) - 1):
        r = [x for x in rows if band(x[2]) == b]
        if r:
            print("  [%.2f, %.2f)  %3d  %.3f  [%.3f, %.3f]" % (EDGES[b], min(1, EDGES[b + 1]), len(r), *interval(r)))
    print("  at or above  n   precision  95% (by image)")
    usable = None
    for t in EDGES[:-1]:
        r = [x for x in rows if x[2] >= t]
        if r:
            p, lo, hi = interval(r)
            print("  >= %.2f     %4d  %.3f  [%.3f, %.3f]%s" % (t, len(r), p, lo, hi, "  clears" if lo >= BAR else ""))
            if lo >= BAR and usable is None:
                usable = t
    print(f"lowest threshold whose lower bound clears {BAR}: {usable}")


def share(db, cut=0.5):
    """What a `cut` drops of the tags shipped at SHIPPED, on SAMPLE images in
    the § 2c hash order over the whole corpus - no pixel-art filter, because
    the re-tag would not have one either."""
    from pad import bench
    pool = [i for i, in db.execute(
        "SELECT id FROM images WHERE clean_path IS NOT NULL"
        " ORDER BY (id * 2654435761) % 1000003 LIMIT ?", (SAMPLE,))]
    with bench.card() as smi:
        t0 = time.time()
        scored = tag(db, pool)
        secs = time.time() - t0
    print(f"{len(scored):,} images tagged, {len(scored) / secs:.1f} img/s"
          f" | card {smi.get('util', 0):.0f}% {smi.get('watts', 0):.0f}W")

    # the wiring check: SHIPPED on the fresh scores reproduces the stored rows
    stored = dict(db.execute("SELECT image_id, text FROM captions WHERE model = 'wd-tagger'"
                             " AND image_id IN (%s)" % ",".join(str(i) for i, _ in scored)))
    both = [(len([t for t in stored[i].split(",") if t.strip()]), sum(p >= SHIPPED for p in s.values()))
            for i, s in scored if i in stored]
    print(f"  wiring: {len(both):,} with a stored row, tags/image stored {np.mean([a for a, _ in both]):.2f}"
          f" vs fresh {np.mean([b for _, b in both]):.2f}, equal on {np.mean([a == b for a, b in both]):.3f}")

    n = np.array([sum(p >= SHIPPED for p in s.values()) for _, s in scored])
    k = np.array([sum(SHIPPED <= p < cut for p in s.values()) for _, s in scored])
    rng = np.random.default_rng(0)
    bs = [k[j].sum() / n[j].sum() for j in (rng.integers(0, len(n), len(n)) for _ in range(2000))]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"  shipped at {SHIPPED}: {n.sum():,} tags, {n.mean():.2f}/image;"
          f" {cut} drops {k.sum():,} = {k.sum() / n.sum():.3f} [{lo:.3f}, {hi:.3f}] (by image)")
    print(f"  images with no tag left: {np.mean(n == 0):.3f} at {SHIPPED}, {np.mean(n - k == 0):.3f} at {cut}")
    rows = [x for x in judged(db) if SHIPPED <= x[2] < cut]
    p, plo, phi = interval(rows)
    print(f"  the dropped band is right {p:.3f} [{plo:.3f}, {phi:.3f}] of the time (n {len(rows)}):"
          f" ~{k.sum() * p:,.0f} right and ~{k.sum() * (1 - p):,.0f} wrong tags dropped per {len(scored):,} images")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draw", action="store_true")
    ap.add_argument("--tally", action="store_true")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    db = dbmod.connect()
    if args.draw:
        draw(db)
    if args.tally:
        tally(db)
    if args.share:
        share(db)


if __name__ == "__main__":
    main()
