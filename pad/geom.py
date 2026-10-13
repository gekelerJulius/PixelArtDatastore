"""Tile and sprite geometry: the four facts a canvas holds before any model
reads it (TODO entry 57).

Everything is read off the native grid, and any shrink is NEAREST: pixel art is
not a photo, and an averaging filter invents colours that were never in the
palette - the same reason `features.fit` downscales NEAREST.

None of it is a model. A seamless tile, its unit, and where the subject sits are
all answerable from the pixels the `measure` stage already decodes, which is why
they are four columns of `image_stats` and not a stage of their own.
"""
import numpy as np

# The units pixel art is drawn on. A canvas whose sides are not both a multiple
# of 8 is not a tile, and `seam` says nothing about it.
UNITS = (64, 32, 16, 8)
COLS = ["seam", "tile_unit", "bbox", "fill"]


def _strip(im, box):
    """One edge of `im` as an int16 RGBA array. Cropped first, then converted,
    so a big canvas is never copied twice for two of its rows."""
    return np.asarray(im.crop(box).convert("RGBA"), np.int16)


def seam(im):
    """The share of the wrap that does not match: 0 is seamless, 1 is opposite
    colours on both edges.

    A tile that repeats has its last column as the neighbour of its first, so
    the two edges are one line read twice. Only the edges are read, which is
    2w + 2h pixels against the w x h the rest of the stage reads.

    RGB counts only where both sides are opaque: the RGB under alpha=0 is
    whatever the encoder left there (5.5% of live files), so comparing it made
    a transparent border read as noise, and the alpha is the only part of the
    edge that means anything on those files.
    """
    w, h = im.size
    return float((_wrap(_strip(im, (0, 0, w, 1))[0], _strip(im, (0, h - 1, w, h))[0])
                  + _wrap(_strip(im, (0, 0, 1, h)), _strip(im, (w - 1, 0, w, h))))
                 / (2 * 4 * 255))


def _wrap(a, b):
    """L1 distance of two edge strips: alpha always, RGB where both sides are opaque."""
    d = np.abs(a[..., 3] - b[..., 3]).mean()
    m = (a[..., 3] > 0) & (b[..., 3] > 0)
    return d + (np.abs(a[..., :3] - b[..., :3])[m].sum() / m.sum() if m.any() else 0.0)


def unit(w, h):
    """The largest of 64/32/16/8 that divides both sides, or None.

    `w` and `h` are the native sides: `clean` collapses the upscale before
    `measure` sees the file, so the derived image's size is the grid the art is
    drawn on, not the size it was uploaded at.
    """
    return next((u for u in UNITS if w % u == 0 and h % u == 0), None)


def _alpha(im):
    """The alpha channel as a byte array, or None when the file has none.

    `getchannel` copies one byte per pixel where `convert("RGBA")` copies four,
    and the whole measurement is one comparison per pixel. A palette image with
    a transparency record has no alpha band to read, so it is the one case that
    pays the convert.
    """
    if "A" in im.getbands():
        return np.asarray(im.getchannel("A"))
    if "transparency" in im.info:
        return np.asarray(im.convert("RGBA"))[..., 3]
    return None


def of(im):
    """(seam, tile_unit, bbox, fill) of one open image on its native grid.

    `bbox` is [x0, y0, x1, y1] exclusive, the same convention as `bg._box`, so
    the student's box and the file's own box are comparable. A file with no
    alpha fills its canvas: the subject is the canvas, and `fill` is 1.
    """
    w, h = im.size
    a = _alpha(im)
    if a is None:
        return seam(im), unit(w, h), [0, 0, w, h], 1.0
    m = a > 127
    ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    return (seam(im), unit(w, h),
            [int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1] if len(ys) else None,
            float(m.mean()))


def _job(args):
    """Pool worker for `backfill`: (seam, tile_unit, bbox, fill, id), or None
    for a file that will not open."""
    import json

    from PIL import Image
    id_, path = args
    try:
        with Image.open(path) as im:
            s, u, b, f = of(im)
        return s, u, json.dumps(b) if b is not None else None, f, id_
    except Exception:
        return None


def backfill(db, limit=None, batch=2000):
    """Fill the four columns on rows `measure` stamped before they existed;
    yields (filled, unreadable, last id) per batch.

    Its own pass and not a wider `pg.PENDING["measure"]`: re-pending re-runs the
    whole stage at 37.6 ms/img for 0.26 ms of geometry, and recomputes `snow` on
    the rows where it is NULL, which `pixels.run` then hands to `snow.retire`
    (docs/measured/bookkeeping.md § 14hl, § 14is).

    Keyset on the two primary keys, so a re-run walks past what is done on an
    index. An unreadable file keeps its NULLs and is read again by the next
    run: this is a pass, not a stage, and nothing waits below it.
    """
    from .util import imap
    done = bad = last = 0
    while limit is None or done + bad < limit:
        rows = db.execute(
            "SELECT i.id, COALESCE(i.clean_path, i.path) FROM image_stats s"
            " JOIN images i ON i.id = s.image_id"
            # both keys bounded so neither index is walked from its start. The
            # rate is the files' size and not the query: reddit's ids average
            # 1.2 Mpx and ran at ~300 rows/s, the whole pass at 481 (§ 14is)
            " WHERE i.state = 'live' AND s.seam IS NULL AND s.image_id > ? AND i.id > ?"
            " ORDER BY s.image_id LIMIT ?",
            (last, last, min(batch, limit - done - bad) if limit else batch)).fetchall()
        if not rows:
            return
        last = rows[-1][0]
        out = [r for r in imap(_job, [tuple(r) for r in rows], chunksize=32) if r]
        db.executemany("UPDATE image_stats SET seam=?, tile_unit=?, bbox=?::jsonb, fill=?"
                       " WHERE image_id=? AND seam IS NULL", out)
        db.commit()
        done, bad = done + len(out), bad + len(rows) - len(out)
        yield done, bad, last


# A zero `seam` says the edges wrap, and a flat border wraps with itself: on
# 1,500 opaque seam-0 files with a tile unit 95.6% [94.4%, 96.6%] had a
# one-colour edge - sprites on a solid ground, not tiles (§ 14is). So the
# border's colour count splits the two, and each value is a flag of its own:
# `flat` is a background alpha cannot remove. `wraps` is frames and sheets, and
# the step across the wrap finds no tiles either: at most 5 of 48 flagged
# (§ 14it), so nothing here is a tile flag.
EDGE, SRC = "edge", "geom"


def edge(im):
    """'flat' when the top row and left column hold one colour, else 'wraps'.
    Asked only of a seam-0 file, whose other two edges are the same pixels."""
    w, h = im.size
    e = np.concatenate([_strip(im, (0, 0, w, 1))[0], _strip(im, (0, 0, 1, h))[:, 0]])
    return "flat" if (e == e[0]).all() else "wraps"


def _edge_job(args):
    from PIL import Image
    id_, path = args
    try:
        with Image.open(path) as im:
            return id_, edge(im)
    except Exception:
        return None


def edges(db, limit=None, batch=2000):
    """Write the `edge` fact on every live opaque seam-0 row without one;
    yields (flat, wraps, unreadable, last id) per batch.

    A pass like `backfill`, re-run for arrivals: 0.29 of opaque rows are asked,
    so it is not worth a second decode inside `measure` for the rest.
    """
    from . import pg
    from .db import utcnow
    from .util import imap
    flat = wraps = bad = last = 0
    while limit is None or flat + wraps + bad < limit:
        rows = db.execute(
            "SELECT i.id, COALESCE(i.clean_path, i.path) FROM image_stats s"
            " JOIN images i ON i.id = s.image_id"
            " WHERE i.state = 'live' AND s.seam = 0 AND s.fill >= 1"
            # `attr || ''`: with no statistics for a new attr the planner
            # expected one `edge` row, materialised them all through
            # idx_facts_attr_only and looped each batch against the lot. The
            # concatenation hides that index, so it probes the primary key
            " AND s.image_id > ? AND i.id > ? AND NOT EXISTS (SELECT 1 FROM image_facts f"
            " WHERE f.image_id = i.id AND f.attr || '' = ? AND f.source = ?)"
            " ORDER BY s.image_id LIMIT ?",
            (last, last, EDGE, SRC, min(batch, limit - flat - wraps - bad) if limit else batch)).fetchall()
        if not rows:
            return
        last = rows[-1][0]
        out = [r for r in imap(_edge_job, [tuple(r) for r in rows], chunksize=32) if r]
        now = utcnow()
        db.executemany(pg.FACT, [(i, EDGE, SRC, v, None, now) for i, v in out])
        db.commit()
        f = sum(v == "flat" for _, v in out)
        flat, wraps, bad = flat + f, wraps + len(out) - f, bad + len(rows) - len(out)
        yield flat, wraps, bad, last
