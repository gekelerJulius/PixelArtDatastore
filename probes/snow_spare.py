"""Does one large connected non-noise region tell art on static from a canvas?
(TODO entry 97)

For every image `snow` flags (rows over the cut in any state - the v4 gate
retired 3,028 of the live flags - and every `snow:` reject), the opaque
non-noise tiles of `snow.grid` are split into 4-connected regions by
`scipy.ndimage.label` (opaque only: a transparent margin counted as a region
spared canvases that had one), and each image is summarised by its largest
region - its share of the frame's tiles and its bounding box's height and
width as a share of the frame's - and by the spread of its noise tiles' mean
colours. The seven known art images (§ 14et) are the positives.

    taskset -c 8-19 .venv/bin/python probes/snow_spare.py      # writes OUT
    .venv/bin/python probes/snow_spare.py --deal               # the yardstick's read

`--deal` is entry 97's yardstick: 200 of what the new rule still flags, after
`pad snow --rescore`, uniform, onto `/label?q=readgate` as stratum
`snow:still:<state>`. At most 1% of them may be art.

    .venv/bin/python probes/snow_spare.py --read               # what the read said

`--read` tallies the answered cards on the 1-5 scale and asks, per card,
whether any non-noise region is compact - both sides of its bounding box at
least COMPACT tiles, which a banner strip (2 tiles high) and a chain's dots
(1x1) are not - the candidate `spared` extension for what the read found
(§ 14fm).
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod, snow, suspects  # noqa: E402
from pad.util import imap  # noqa: E402

ART = (487193, 541118, 8384957, 11371540, 11371623, 13238628, 12365137)
OUT = "probes/snow_spare.npz"
DEAL = (97, 200)   # seed, cards
COMPACT = 3


def region(g):
    """(share, bbox height, bbox width) of the largest non-noise region."""
    from scipy import ndimage
    noise, op = g[0], g[1]
    lab, n = ndimage.label(op & ~noise)
    if not n:
        return 0.0, 0.0, 0.0
    size = np.bincount(lab.ravel())[1:]
    k = int(size.argmax()) + 1
    ys, xs = np.nonzero(lab == k)
    return (size[k - 1] / noise.size, (np.ptp(ys) + 1) / noise.shape[0],
            (np.ptp(xs) + 1) / noise.shape[1])


def _job(args):
    from PIL import Image
    id_, path = args
    try:
        with Image.open(path) as im:
            g = snow.grid(im)
        if g is None or not g[1].any():
            return id_, None
        m = g[2][g[0]]   # noise tiles' mean colour: one value on static, the picture under grain
        return id_, (float(g[0][g[1]].mean()), *region(g), float(m.std(0).mean()) if len(m) else 0.0)
    except Exception:
        return id_, None


def main():
    db = dbmod.connect()
    rows = db.execute(
        "SELECT i.id, COALESCE(i.clean_path, i.path), i.state = 'live' FROM images i"
        " LEFT JOIN image_stats s ON s.image_id = i.id"
        " WHERE s.snow >= ? OR i.reason = ? OR i.id = ANY(?)",
        (snow.CUT, snow.REASON, list(ART))).fetchall()
    live = {i: l for i, _, l in rows}
    out = {i: r for i, r in imap(_job, [(i, p) for i, p, _ in rows], chunksize=8) if r}
    ids = np.array(sorted(out))
    x = np.array([out[i] for i in ids])
    np.savez(OUT, ids=ids, share=x[:, 0], big=x[:, 1], h=x[:, 2], w=x[:, 3], spread=x[:, 4],
             live=np.array([live[i] for i in ids]))
    art = np.isin(ids, ART)
    print(f"{len(ids):,} measured, {int((~art).sum()):,} not art")
    for i in ART:
        k = np.flatnonzero(ids == i)
        print(i, "missing" if not len(k) else np.round(x[k[0]], 3))
    for q in (50, 75, 90, 95, 99):
        print(f"not art p{q}: " + " ".join(f"{n} {np.percentile(v[~art], q):.3f}"
                                         for n, v in zip(("share", "big", "h", "w", "spread"), x.T)))


def deal(db, seed=DEAL[0], n=DEAL[1]):
    """DEAL's cards: rows still over the cut, live or a `snow:` reject, that no
    answer or card has touched."""
    rows = db.execute(
        "SELECT i.id, i.path, i.state FROM images i JOIN image_stats s ON s.image_id = i.id"
        " WHERE s.snow >= ? AND (i.state = 'live' OR i.reason = ?)"
        "  AND NOT EXISTS (SELECT 1 FROM answers a WHERE a.image_id = i.id)"
        "  AND NOT EXISTS (SELECT 1 FROM image_facts f WHERE f.image_id = i.id"
        "    AND f.attr IN (?, 'readgate:card'))"
        " ORDER BY md5(i.id::text || ?) LIMIT ?",
        (snow.CUT, snow.REASON, suspects.AGAIN, str(seed), n)).fetchall()
    now = dbmod.utcnow()
    added = suspects._insert(db, [
        (i, "readgate:card", json.dumps({"stratum": f"snow:still:{st}", "path": path}),
         float(k), "siglip2", now) for k, (i, path, st) in enumerate(rows)])
    print(f"{added} cards dealt; answer them at /label?q=readgate")


def read(db):
    from collections import Counter
    from PIL import Image
    from scipy import ndimage
    rows = db.execute(
        "SELECT p.image_id, COALESCE(i.clean_path, i.path), i.state, i.reason,"
        "  (SELECT a.value FROM answers a WHERE a.image_id = p.image_id AND a.deck = 'readgate'"
        "   ORDER BY a.at DESC LIMIT 1)"
        " FROM image_facts p JOIN images i ON i.id = p.image_id"
        " WHERE p.attr = 'readgate:card' AND p.value LIKE '%snow:still%'").fetchall()
    got = Counter()
    for i, path, state, reason, v in rows:
        with Image.open(path) as im:
            noise, op, _ = snow.grid(im)
        lab, _ = ndimage.label(op & ~noise)
        compact = any(sl[0].stop - sl[0].start >= COMPACT and sl[1].stop - sl[1].start >= COMPACT
                      for sl in ndimage.find_objects(lab))
        v = "1" if v in ("notpix", None) else v
        got[v, compact] += 1
        if v != "1":
            print(f"  {i} scored {v}, compact {compact}, now {state} {reason or ''}")
    for v in sorted({k[0] for k in got}):
        print(f"score {v}: {got[v, True] + got[v, False]} cards, {got[v, True]} with a compact region")


if __name__ == "__main__":
    if "--deal" in sys.argv:
        deal(dbmod.connect())
    elif "--read" in sys.argv:
        read(dbmod.connect())
    else:
        main()
