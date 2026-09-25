"""Snow: a canvas of random pixels (TV static), retired as a rule about the file.

Pixilart's "EVERYBODY ADD A PIXEL" and "ANYONE WHO READS MUST ADD A DOT"
chains are a canvas of uniform random colour with a banner on top, and they
were reaching `/outliers` by the thousand to be rejected one click at a time.
No threshold on an outlier axis separates them: `noise`, `edge_density` and
`colorfulness` are high for them and for grain overlays, dithered gradients
and busy paintings alike.

What only noise does is carry no information about its neighbour. So per 16px
tile of the native grid: the mean L1 distance between neighbouring pixels,
over the mean distance between the tile's pixels and a shuffle of themselves.
Any drawing is well under 1 - neighbours resemble each other more than
strangers do. Noise is 1. A checkerboard dither is ~2, not 1, so it is not
caught. A tile is static when that ratio is in [0.9, 1.15], >=95% of its
neighbour pairs differ, and the shuffle distance is over 80. Only fully opaque
tiles count: a textured sprite on transparency scored 0.5 over its
partly-clear edge tiles and is a drawing.

Two vetoes came from the first live hour, when 2 of the 13 arrivals it
retired were drawings. A CRT or scanline filter over a drawing (a truck, a
Baldi face) is ~1 at lag 1 as well, but it is periodic: the tile shifted by
2-4 px is within 0.03-0.21 of itself where noise stays near 1, so a tile must
also be >0.7 at every lag. A room whose walls were a +-15 grain texture was
not periodic (0.95) but is low-amplitude: its noise tiles had a median shuffle
distance of 100, where 99% of 3,126 canvases were over 187, so the floor went
from 40 to 80. Together they drop 22 of those 3,126 - the CRT drawings,
periodic stripe glitches that are trash but not noise, and a few drawings on
a grain background - all of which are a person's call.

An image is static when >=60% of its tiles are, or all of them when it has
fewer than 16 (32x32 canvases are 4 tiles). On 2026-09-23 that caught 10 of
18,273 measurable random live rows, all 10 canvases (0 false positives, 95%
ub 1.6e-4), and 3,129 in the outlier-heavy set. A random 48 of its weakest,
60-80%, were all canvases. The 25-60% band is mixed (a CRT-filtered Mario
title screen, a painting with a grain overlay) and stays with a person
(docs/measured/pixels-and-sheets.md § 14et, probes/snow.py).
"""
import numpy as np

T = 16
MAX_TILES = 1024      # a strided sample; the share is what is read, +-1.5%
CUT = 0.6
REASON = f"snow: >={CUT:.0%} of tiles are random noise"
_PERM = np.random.default_rng(0).permutation(T * T)


def _l1(x):
    # per channel, not `.sum(-1)`: numpy's reduce along a 3-wide axis is a
    # generic loop per pixel (the same finding as outliers.measure's edges)
    x = np.abs(x)
    return x[..., 0] + x[..., 1] + x[..., 2]


def of(im):
    """The share of opaque 16px tiles that are random noise, or None when the
    image has no whole opaque tile. `im` is on the native grid: noise scaled
    up 2x without `clean` restoring it has equal neighbours and reads as art."""
    a = np.asarray(im.convert("RGBA"))   # P+transparency to alpha, not colour
    h, w = a.shape[0] // T * T, a.shape[1] // T * T
    if not h or not w:
        return None
    # the sampled tiles only: tiling the whole frame first was a copy of it,
    # most of this function's time on a phone photo
    k = np.arange(0, (h // T) * (w // T), -(-(h // T) * (w // T) // MAX_TILES))
    y, x = (k // (w // T) * T)[:, None, None], (k % (w // T) * T)[:, None, None]
    r = np.arange(T)
    t = a[y + r[:, None], x + r[None, :]]
    t = t[(t[..., 3] > 127).all((1, 2))][..., :3].astype(np.int16)
    if not len(t):
        return None
    d = np.concatenate([_l1(np.diff(t, axis=2)).reshape(len(t), -1),
                        _l1(np.diff(t, axis=1)).reshape(len(t), -1)], 1)
    px = t.reshape(len(t), -1, 3)
    rd = _l1(px - px[:, _PERM]).mean(1)
    ratio = d.mean(1) / np.maximum(rd, 1e-6)
    lag = np.min([_l1(t[:, :, s:] - t[:, :, :-s]).mean((1, 2)) for s in (2, 3, 4)]
                 + [_l1(t[:, s:] - t[:, :-s]).mean((1, 2)) for s in (2, 3, 4)], 0)
    noise = ((rd > 80) & (ratio > 0.9) & (ratio < 1.15) & ((d > 0).mean(1) > 0.95)
             & (lag > 0.7 * rd))
    share = float(noise.mean())
    # a small canvas has too few tiles for a share to mean much: all or nothing
    return share if len(t) >= 16 or share == 1 else min(share, CUT / 2)


def retire(db, id_, share):
    """Retire `id_` if `share` is over the cut. The caller commits."""
    from . import ingest
    if share is not None and share >= CUT:
        ingest.retire(db, {"id": id_}, REASON, commit=False)
        return True
    return False


# Rows measured before `snow` existed hold NULL, and a re-decode of 6.5M files
# is not worth it: every static image in the measured sets above had
# edge_density >= 0.79 (noise's neighbours all differ), so the backfill reads
# the ~150k live rows over 0.5 and leaves the rest NULL.
BACKFILL = "s.snow IS NULL AND s.edge_density >= 0.5"


def _job(args):
    from PIL import Image
    id_, path = args
    try:
        with Image.open(path) as im:
            return id_, of(im)
    except Exception:
        return id_, None


def backfill(db, chunk=2000):
    """Measure `snow` for BACKFILL's rows. Resumable: a measured row leaves the
    set. Yields (done, total, static)."""
    from .util import imap
    rows = db.execute(
        "SELECT i.id, COALESCE(i.clean_path, i.path) p FROM images i"
        f" JOIN image_stats s ON s.image_id = i.id WHERE i.state = 'live' AND {BACKFILL}"
        " ORDER BY i.id").fetchall()
    hit = 0
    for k in range(0, len(rows), chunk):
        out = list(imap(_job, [(r["id"], r["p"]) for r in rows[k:k + chunk]], chunksize=16))
        # -1, not NULL, when `of` cannot judge (undecodable, or no whole opaque
        # tile - 46,902 spriters sheets): NULL is the pending set
        db.executemany("UPDATE image_stats SET snow=? WHERE image_id=?",
                       [(-1.0 if s is None else s, i) for i, s in out])
        db.commit()
        hit += sum((s or 0) >= CUT for _, s in out)
        yield min(k + chunk, len(rows)), len(rows), hit


def live(db):
    """Ids of live rows whose stored `snow` is over the cut."""
    return [r[0] for r in db.execute(
        "SELECT s.image_id FROM image_stats s JOIN images i ON i.id = s.image_id"
        " WHERE i.state = 'live' AND s.snow >= ? ORDER BY 1", (CUT,))]


def retire_all(db, batch=500):
    """Retire every live row over the cut. Returns how many."""
    ids = live(db)
    for k, i in enumerate(ids, 1):
        retire(db, i, CUT)
        if k % batch == 0:
            db.commit()
    db.commit()
    return len(ids)
