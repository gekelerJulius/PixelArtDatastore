#!/usr/bin/env python
"""Does a `seam` that compares the step across the wrap with the steps inside
the image find tiles? (entry 57, docs/measured/bookkeeping.md § 14it)

The kill-gate for a second corpus pass. § 14is found that `seam = 0` is edge
*equality*, which is what a frame has; a tile's last column is the *neighbour*
of its first. So `wrap` is the share of pixels that change across the wrap over
the mean share that changes between two adjacent lines, the worse axis of the
two: 1 is "the wrap is an ordinary step". `border` is the share of the four
edge lines that is not their commonest colour, because a sprite on a ground
wraps for free.

Nobody has labelled a tile, and the titles do not: `--titles` prints which
packs say "seamless". So the read is two contact sheets, each file drawn 2x2,
and the count on them is one eyeball's.

    taskset -c 8-19 env PYTHONPATH=. .venv/bin/python probes/geom_tiles.py OUT_DIR
"""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

from pad import geom, pg
from pad.db import connect
from pad.util import ci, imap

WRAP, BORDER = 1.0, 0.1
RX = r"\m(seamless|tileable|tilable)"
GATED = (" FROM images JOIN image_stats s ON s.image_id = images.id %s"
         f" WHERE images.state = 'live' AND {pg.gate_sql()} AND s.fill >= 1")


def score(im):
    """(wrap, border) of one open image; exact colour inequality, no tolerance,
    because the files are lossless on their native grid."""
    a = np.asarray(im.convert("RGBA")).copy()
    a[a[..., 3] == 0, :3] = 0                  # the RGB under alpha=0 is not a colour
    p = a.view(np.uint32)[..., 0]
    r = [(b[:, 0] != b[:, -1]).mean() / ((b[:, 1:] != b[:, :-1]).mean() + 1e-9) for b in (p, p.T)]
    e = np.concatenate([p[0], p[-1], p[:, 0], p[:, -1]])
    return float(max(r)), float(1 - np.unique(e, return_counts=True)[1].max() / e.size)


def _job(args):
    from PIL import Image
    id_, path = args
    try:
        with Image.open(path) as im:
            return (id_, path, *score(im)) if min(im.size) >= 4 else None
    except Exception:
        return None


def sheet(rows, dst, cell=200, cols=8, n=48):
    """`n` of `rows` by md5(id), each tiled 2x2 so a seam is a visible line."""
    from PIL import Image
    rows = sorted(rows, key=lambda r: hashlib.md5(str(r[0]).encode()).hexdigest())[:n]
    out = Image.new("RGB", (cols * cell, -(-len(rows) // cols) * cell), (40, 0, 60))
    for i, r in enumerate(rows):
        im = Image.open(r[1]).convert("RGB")       # opaque rows only (fill = 1)
        w, h = im.size
        t = Image.new("RGB", (2 * w, 2 * h))
        for x in (0, w):
            for y in (0, h):
                t.paste(im, (x, y))
        k = (cell - 4) / max(t.size)
        out.paste(t.resize((max(1, int(t.width * k)), max(1, int(t.height * k))), Image.NEAREST),
                  (i % cols * cell + 2, i // cols * cell + 2))
    out.save(dst)
    print(f"  {dst}: {len(rows)} files")


def titles(db):
    print("opaque gated rows whose title or description says seamless/tileable, by title:")
    for r in db.execute(
            "SELECT images.source, d.meta->>'title', count(*), count(*) FILTER (WHERE s.seam = 0)"
            + GATED % "JOIN image_side d ON d.image_id = images.id"
            + f" AND (d.meta->>'title' ~* '{RX}' OR d.artist_text ~* '{RX}')"
            " GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 8").fetchall():
        print(f"  {r[2]:>4}  seam=0 {r[3]:>3}  {r[0]}  {(r[1] or '')[:60]}")


def cards(db):
    """`edge = flat` against the owner's `bg` (scene or canvas) and `fg`
    (is there a main subject) answers that already exist."""
    print("the owner's cards by border (opaque rows):")
    for attr, bad in (("bg", "scene"), ("fg", "nosubject")):
        for r in db.execute(
                "SELECT COALESCE(e.value, 'seam > 0'), count(*), count(*) FILTER (WHERE h.value = ?)"
                " FROM image_facts h JOIN image_stats s ON s.image_id = h.image_id AND s.fill >= 1"
                f" LEFT JOIN image_facts e ON e.image_id = h.image_id AND e.attr || '' = '{geom.EDGE}'"
                f" AND e.source = '{geom.SRC}'"
                " WHERE h.source = 'human' AND h.attr = ? GROUP BY 1 ORDER BY 1", (bad, attr)).fetchall():
            lo, hi = ci(r[2], r[1])
            print(f"  {attr} {r[0]:<9} {bad} {r[2]:>3} / {r[1]:>3} = {r[2] / r[1]:.3f} [{lo:.3f}, {hi:.3f}]")


def main():
    out = Path(sys.argv[1])
    db = connect()
    titles(db)
    cards(db)
    # id % 450: a uniform ~6,000 of the 2.7M opaque gated rows without a sort
    rows = db.execute("SELECT images.id, COALESCE(clean_path, path)" + GATED % ""
                      + " AND s.image_id % 450 = 7").fetchall()
    t = time.time()
    got = [r for r in imap(_job, [tuple(r) for r in rows], chunksize=8) if r]
    n = len(got)
    print(f"{n:,} opaque gated rows read, {len(rows) / (time.time() - t):.0f} rows/s")
    for border in (0, BORDER, 0.25, 0.5):
        for wrap in (0.5, WRAP, 1.5):
            k = sum(r[2] <= wrap and r[3] >= border and r[3] > 0 for r in got)
            lo, hi = ci(k, n)
            print(f"  border >= {border:<4} wrap <= {wrap}: {k:>4} = {k / n:.4f} [{lo:.4f}, {hi:.4f}]")
    sheet([r for r in got if r[2] <= WRAP and r[3] >= BORDER], out / "tiles-rule.png")
    sheet([r for r in got if WRAP < r[2] <= 1.5 and r[3] >= 0.5], out / "tiles-busy.png")


if __name__ == "__main__":
    main()
