"""Undo lossy-compression damage to pixel art.

A 16-colour sprite saved as JPEG comes back with thousands of colours and
ringing around every edge. The original is recoverable because pixel art is
piecewise constant on a grid: find the grid, take a per-block median (immune to
ringing, unlike a mean), then merge the colour cloud back down to the palette
it came from.

How hard to merge depends on how hard the file was compressed, and a JPEG
states that itself in its quantization tables — no estimation heuristic and no
palette metadata required. Everything here works from the image alone.
"""
import json
import os
from math import gcd

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import db, features
from .util import WORKERS, imap

MAX_SCALE = 64
FLAT_TOL = 8.0        # per-block deviation (0-255) still counted as "one colour"
FLAT_Q = 0.9          # ...required of this fraction of blocks, not just the median one
MIN_MERGE, MAX_MERGE = 6.0, 48.0
MERGE_BASE, MERGE_SLOPE = 8.5, 0.37   # merge distance as a function of JPEG severity
WEBP_MERGE = 18.0     # lossy webp carries no quantization table to read
MAX_PALETTE = 256
# detect_scale keeps several float32 copies of the whole array live at once, so
# cost is ~40 bytes/pixel: a 20000x20000 canvas from a scraped archive asked for
# 90 GB and got the pipeline oom-killed. features.fit caps the decode at the one
# ceiling ingest uses, so nothing that big reaches detect_scale any more.


def _blocks(a, k):
    h, w = a.shape[:2]
    return a.reshape(h // k, k, w // k, k, a.shape[2]).transpose(0, 2, 1, 3, 4) \
            .reshape(h // k, w // k, k * k, a.shape[2])


def detect_scale(a, tol=FLAT_TOL):
    """Largest k where the image is (approximately) constant on k x k blocks.

    The tolerant twin of features.pixel_scale. The quantile matters: judging by
    the median block lets half the image disagree, which happily "finds" a grid
    3x too coarse whenever the background is flat.
    """
    h, w = a.shape[:2]
    g = gcd(w, h)
    f = None
    for k in range(min(g, MAX_SCALE), 1, -1):
        if g % k:
            continue
        if f is None:                 # one copy for the whole search, not one per k
            f = a.astype(np.float32)
        b = _blocks(f, k)
        med = np.median(b, axis=2, keepdims=True)
        if np.quantile(np.abs(b - med).mean(axis=(2, 3)), FLAT_Q) <= tol:
            return k
    return 1


def downscale(a, k):
    """Per-block median — the ringing is outvoted by the flat interior."""
    if k == 1:
        return a
    return np.median(_blocks(a.astype(np.float32), k), axis=2).astype(np.uint8)


def merge_distance(im):
    """How far apart two colours can be and still be the same colour.

    Read from the JPEG quantization table, which encodes compression severity
    directly: quality 95 tables average ~6 and want a merge of ~10, quality 50
    tables average ~58 and want ~30. Fitted on sprites with known palettes.
    """
    q = getattr(im, "quantization", None)
    if not q:
        return WEBP_MERGE
    return float(np.clip(MERGE_BASE + MERGE_SLOPE * np.mean(q[0]),
                         MIN_MERGE, MAX_MERGE))


def recover_palette(a, merge_dist, max_colors=MAX_PALETTE):
    """Greedy frequency-ordered merge: real palette entries are common, and
    JPEG's invented in-between colours are rare and close to a real one."""
    # np.unique(..., axis=0) sorts structured rows and was the largest single
    # cost in the lossy path; packing RGBA into one uint32 is the same answer an
    # order of magnitude faster (restore() already does this for the colour
    # count, and the two had drifted).
    flat = a.reshape(-1, a.shape[-1])
    packed, counts = np.unique(features._as_uint32(flat), return_counts=True)
    order = np.stack([packed >> 24, (packed >> 16) & 255,
                      (packed >> 8) & 255, packed & 255], 1)[np.argsort(-counts)]
    pal, n, d2 = np.empty((max_colors, order.shape[1]), np.float32), 0, merge_dist ** 2
    for c in order:   # one small numpy op per colour, not one per palette entry
        if n and (((pal[:n, :3] - c[:3]) ** 2).sum(1) < d2).any():
            continue
        pal[n] = c
        n += 1
        if n >= max_colors:
            break
    return pal[:n]


def _assign(flat, palette):
    """Nearest palette entry per pixel; alpha weighted like a colour channel.

    A KD-tree over <=256 points in 4D, not a broadcast: the naive
    pixels x palette x channels difference is both 54 GB and 150 s for a 13 Mpx
    image, while the tree answers the same query in seconds across all cores.
    """
    return cKDTree(palette).query(flat, workers=KD_THREADS)[1]


def refine(a, palette):
    """One median pass: each entry becomes the median of the pixels that chose
    it. The greedy pick lands a few units off true because it inherits one
    ringing-contaminated colour; the cluster median is closer."""
    flat = a.reshape(-1, a.shape[-1]).astype(np.float32)
    idx = _assign(flat, palette)
    # one sort, then contiguous slices. The boolean mask per entry re-scanned
    # every pixel once per palette entry - 256 full passes over the image.
    order = np.argsort(idx, kind="stable")
    edge = np.searchsorted(idx[order], np.arange(len(palette) + 1))
    return np.array([np.median(flat[order[edge[i]:edge[i + 1]]], axis=0)
                     if edge[i + 1] > edge[i] else p
                     for i, p in enumerate(palette)], np.float32)


def quantize(a, palette):
    flat = a.reshape(-1, a.shape[-1]).astype(np.float32)
    return palette[_assign(flat, palette)].astype(np.uint8).reshape(a.shape)


def restore(path, tol=FLAT_TOL, merge_dist=None):
    """Returns (cleaned RGBA image at native resolution, info dict).

    Uses nothing but the file itself. Lossless sources are only downscaled to
    their native grid; lossy ones additionally get their palette rebuilt.
    """
    with Image.open(path) as im:
        lossy = im.format in ("JPEG", "MPO", "WEBP")
        if merge_dist is None:
            merge_dist = merge_distance(im)   # reads the table, before any resize
        # same cap and same downscale as ingest, so the derived PNG matches the
        # width/height the row already carries
        a = np.asarray(features.fit(im).convert("RGBA"))

    # tolerance exists only to survive compression noise. Applied to a lossless
    # file it invents a grid that isn't there, and the block median then mixes
    # neighbouring colours into new ones.
    k = detect_scale(a, tol if lossy else 0.0)
    small = downscale(a, k)
    if (len(np.unique(features._as_uint32(small.reshape(-1, 4))))
            > len(np.unique(features._as_uint32(a.reshape(-1, 4))))):
        k, small = 1, a   # a real upscale factor can only ever remove colours

    if lossy:
        small = quantize(small, refine(small, recover_palette(small, merge_dist)))
        small[..., 3] = np.where(small[..., 3] > 127, 255, 0)  # alpha is binary here
    # np.unique(..., axis=0) sorts structured rows and dominates the runtime on
    # large images; packing RGBA into one uint32 is the same answer ~10x faster
    colors = np.unique(features._as_uint32(small.reshape(-1, 4)))
    return Image.fromarray(small), {
        "native_w": small.shape[1], "native_h": small.shape[0],
        "scale": k, "true_colors": len(colors),
        "true_palette": json.dumps([f"#{c:08x}" for c in colors[:32].tolist()]),
        "was_lossy": int(lossy), "merge_dist": round(merge_dist, 1),
    }


DERIVED = str(db.STORE / "derived")   # absolute: `db` is shadowed by the arg in run()
# restore() is pure CPU and single-threaded, so one core cleaned ~40 images/min
# while the scraper added ~200/min. The pool and its ceilings live in util, so
# the stats stage shares the same workers instead of spawning a second set.
KD_THREADS = max(1, (os.cpu_count() or 2) // WORKERS)   # don't oversubscribe


def _restore_to(args):
    """Worker: clean one file and write its PNG. Returns (id, info, error)."""
    id_, path, out = args
    try:
        img, info = restore(path)
        # tmp + rename, not a direct save: a crash between the write and the
        # row's commit left 79 truncated PNGs that every later stage then failed
        # to open forever. After a rename the final path is whole or absent.
        img.save(out + ".tmp", "PNG")   # named, not inferred: ".tmp" is not a format
        os.replace(out + ".tmp", out)
    except (Exception, MemoryError) as e:   # RLIMIT_AS hit -> keep the original
        # with_traceback(None), or the returned exception keeps restore()'s frames
        # alive - and their locals are the several float32 copies of the image
        # that just hit the limit. loky then pickles that to send it home and
        # dies of a second MemoryError inside _sendback_result, losing a warm
        # worker (and the rest of its chunk) instead of one image.
        return id_, None, e.with_traceback(None)
    return id_, info, None


def run(db, limit=None, where="1", root=None):
    """Clean every image that has not been cleaned yet. Resumable.

    Writes a lossless PNG of the artwork at its native resolution and points
    the row at it; every later stage reads COALESCE(clean_path, path). If the
    cleaned pixels differ from what was already embedded, the stale vector is
    dropped so the pipeline recomputes it.

    The cleaning runs in a process pool; every db write stays here in the
    parent, so sqlite still sees exactly one writer.
    """
    # Hoisted out of the loop: this pulls torch in, and down there the first
    # lossy row paid that 4-second import between its UPDATE and its commit -
    # with the write lock held the whole time. Function-local still, per the
    # module rule; `pad clean` now pays it up front instead of mid-row, and in
    # the pipeline the GPU lane has already imported embed anyway.
    from . import embed
    root = root or DERIVED
    os.makedirs(root, exist_ok=True)
    rows = db.execute(
        f"SELECT id, path FROM images WHERE ({where}) AND clean_path IS NULL"
        + (f" LIMIT {int(limit)}" if limit else "")
    ).fetchall()
    if not rows:
        return
    jobs = [(r["id"], r["path"], os.path.join(root, f"{r['id']}.png")) for r in rows]
    for id_, info, err in imap(_restore_to, jobs):
        if err is not None:
            # an unreadable file must not be retried forever: the pipeline picks
            # the cheapest stage with pending work, so a permanent failure here
            # would starve every later stage. Point at the original and move on.
            db.execute("UPDATE images SET clean_path=path WHERE id=?", (id_,))
            db.commit()
            yield id_, None, err
            continue
        db.execute(
            "UPDATE images SET clean_path=?, native_w=?, native_h=?, true_colors=?,"
            " true_palette=?, was_lossy=? WHERE id=?",
            (os.path.join(root, f"{id_}.png"), info["native_w"], info["native_h"],
             info["true_colors"], info["true_palette"], info["was_lossy"], id_))
        if info["was_lossy"] or info["scale"] > 1:
            # the file it was embedded from is gone - and so is everything
            # else measured off those pixels: `stats` was computed from them
            # and the `align` cosines were scored against the vector this drops.
            embed.forget(db, id_)
            db.execute("DELETE FROM stats WHERE image_id=?", (id_,))
            db.execute("DELETE FROM align WHERE image_id=?", (id_,))
        db.commit()   # per row: the scraper writes to this db too, and a chunk-long
                      # write transaction locks it out past its busy_timeout
        yield id_, info, None
