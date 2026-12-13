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

import numpy as np
from PIL import Image, ImageSequence
from scipy.spatial import cKDTree

from . import db, dupes, features, pg
from .util import WORKERS, imap
from .db import utcnow

MAX_SCALE = 64
FLAT_TOL = 8.0        # per-block deviation (0-255) still counted as "one colour"
FLAT_Q = 0.9          # ...required of this fraction of the blocks holding content
MIN_MERGE, MAX_MERGE = 6.0, 48.0
MERGE_BASE, MERGE_SLOPE = 8.5, 0.37   # merge distance as a function of JPEG severity
WEBP_MERGE = 18.0     # lossy webp carries no quantization table to read
MAX_PALETTE = 256

# An animation, as one still. Every stage below opens the path without seeking,
# so a GIF is embedded, hashed, captioned and tier-scored as whatever frame 0
# happens to be - and 53% of animated GIFs hold a frame below 0.95 cosine from
# it, 21% below 0.80, where two *unrelated* images sit at p50 0.6208 (§ 14dv).
# A keyframe is a frame differing from the last kept one on at least MIN_CHANGE
# of its pixels - one test, which collapses exact repeats as its zero case.
# Below MIN_KEY the file stays the still it is today (77.5% of files pass it);
# above MAX_CELLS the montage samples evenly with first and last always in
# (probes/gif_keyframes.py, entry 66). MAX_READ and MAX_MONTAGE are the two
# ceilings the workers need: they run under RLIMIT_AS and a 54,028-frame file
# is real.
MIN_CHANGE = 0.01
MIN_KEY = 4
MAX_CELLS = 25        # the owner, 2026-09-20
MAX_READ = 400
MAX_MONTAGE = features.MAX_PIXELS
# detect_scale keeps several float32 copies of the whole array live at once, so
# cost is ~40 bytes/pixel: a 20000x20000 canvas from a scraped archive asked for
# 90 GB and got the pipeline oom-killed. features.fit caps the decode at the one
# ceiling ingest uses, so nothing that big reaches detect_scale any more.


# A candidate k is first judged on a sample of this many of its content blocks,
# and rejected there if the sample fails FLAT_Q by more than SAMPLE_Z standard
# errors. Only a k the sample cannot rule out pays the whole-image median. It
# was one float32 block median of the whole image per divisor of gcd(w, h):
# 2.6s a lossy image and 77.6s of 345 over 250 pending rows, nearly all of it
# spent proving that k=63, 56, 48 ... were not the grid of a phone photo. A
# rejection the full test would have accepted needs the sample to sit 3 SE
# above a rate that passes, p < 0.0014 per k, and costs a smaller k rather
# than a wrong one - that k's own test still has to pass.
SAMPLE_BLOCKS = 512
SAMPLE_Z = 3.0


def _block_dev(blocks, tol):
    """Blocks (n, k, k, 4) uint8 -> the fraction whose mean deviation from
    their own median is over `tol`, and the medians."""
    b = blocks.reshape(len(blocks), -1, blocks.shape[-1]).astype(np.float32)
    med = np.median(b, axis=1, keepdims=True)
    return (np.abs(b - med).mean(axis=(1, 2)) > tol), med[:, 0]


def _align(a, k, dy, dx):
    """`a` edge-padded so its k-blocks start at (0, 0) and tile it whole: a
    partial block at a border becomes a whole one of its own pixels, so the
    stride in restore() needs no offset."""
    h, w = a.shape[:2]
    top, left = (k - dy) % k, (k - dx) % k
    pad = ((top, -(h + top) % k), (left, -(w + left) % k)) + ((0, 0),) * (a.ndim - 2)
    return np.pad(a, pad, mode="edge") if any(map(any, pad)) else a


def _detect(a, tol=FLAT_TOL):
    """(k, the k x k block medians of `a`, or None at k=1). See detect_scale.

    The medians are the downscaled image: `downscale` computed exactly this
    array again, a second whole-image median, on the k just found.
    """
    # tol, not equality: on a JPEG the flat background is not one colour any
    # more, and an exact test would call every block content and restore the
    # canvas-wide quantile this replaces.
    vals, counts = np.unique(features._as_uint32(a.reshape(-1, 4)), return_counts=True)
    top = int(vals[counts.argmax()])
    bg = np.array([top >> 24, (top >> 16) & 255, (top >> 8) & 255, top & 255], np.int16)
    content = np.abs(a.astype(np.int16) - bg).max(-1) > tol
    rng = np.random.default_rng(0)
    # Flatness alone is not evidence of a grid: _block_dev reads a block's
    # *mean* deviation, so a 32 px block of a smooth photo is "one colour", and
    # 9 of 30 live JPEGs restored at k > 1 were a photo, a painting or a wrong
    # k - a cat photo at k 32, 1152 px to 36, read by the medium gate at
    # pix_conf 0.93. Every one of the 9 had under 0.9 of its strong changes on
    # the block lattice, every real grid of the 17 over it (pixels-and-sheets
    # § 14jz). The edge test is dither_grid's, and it also finds the phase: a
    # cropped screenshot's grid does not start at (0, 0), 15 of 400 live k=1
    # JPEGs (0.038 [0.021, 0.061]). A drawing upscaled by a non-integer
    # factor (4 of the 30) fails it, its edges at chance on every lattice, and
    # keeps its own size and noise - a lost denoise, where a false grid loses
    # the image. On luma, which JPEG
    # keeps at full resolution: 4:2:0 chroma smears a colour edge across the
    # boundary, and on RGB an 8x upscale at q95 read k=1. On luma 80 of 80
    # such upscales share 1.00, the 17 real grids >= 0.96, the 9 false <= 0.59.
    ny, nx = _strong((a[..., :3] @ np.array([0.299, 0.587, 0.114]))[..., None])
    for k in range(MAX_SCALE, 1, -1):
        (dy, ey), (dx, ex) = _phase(ny, k), _phase(nx, k)
        if min(ey, ex) >= DITHER_EDGE:
            aligned = _align(a, k, dy, dx), _align(content, k, dy, dx)
            if (med := _flat(*aligned, k, tol, rng)) is not None:
                return k, med
    return 1, None


def _flat(a, content, k, tol, rng):
    """The k x k block medians of `a` if its content blocks are flat, else None."""
    h, w = a.shape[:2]
    grid = a.reshape(h // k, k, w // k, k, a.shape[2])
    c = content.reshape(h // k, k, w // k, k).any((1, 3))
    # an all-background image has no evidence for any grid, so it keeps its
    # own resolution rather than being handed the largest k that divides it
    by, bx = np.nonzero(c)
    if not len(by):
        return None
    if len(by) > SAMPLE_BLOCKS:
        pick = rng.choice(len(by), SAMPLE_BLOCKS, replace=False)
        bad, _ = _block_dev(grid[by[pick], :, bx[pick]], tol)
        q = 1 - FLAT_Q
        if bad.mean() > q + SAMPLE_Z * (q * (1 - q) / SAMPLE_BLOCKS) ** 0.5:
            return None
    # the exact test, over every content block - and the full median, which
    # is the downscale if it passes
    bad, med = _block_dev(grid.transpose(0, 2, 1, 3, 4).reshape(-1, k, k, a.shape[2]), tol)
    if bad.reshape(c.shape)[c].mean() <= 1 - FLAT_Q:
        return med.reshape(h // k, w // k, a.shape[2])
    return None


# A GIF re-encoded by a video-style tool is a lossless file holding lossy
# pixels: a full 200-256 colour palette and near-colour dither on every frame.
# The exact grid reads it as k = 1, and the medium gate retired 6VCR's two
# 4x-drawn Reddit GIFs at p 0.44 on that reading. clean's own tolerant test is
# blind to it (90% of blocks within tol 8; theirs were 86% / 78%), so these get
# their own: the largest k whose block medians reproduce DITHER_NEAR of the
# pixels within DITHER_TOL, with DITHER_EDGE of the strong colour changes on
# the block boundaries. Without that edge test a flat canvas carried a vector
# drawing, a sprite at 1 px, or twice the true k through the 97% on background
# alone. On 400 + 400 live animated GIFs, restore finds a grid on 0.090
# [0.064, 0.122] of reddit/itch at >= 200 colours (frame 0 alone: 0.122, every
# one pixel art by eye) and on 0 of pixeljoint
# (docs/measured/pixels-and-sheets.md § 14ju, probes/gif_dither.py).
# ponytail: one grid phase for the whole keyframe montage, so a frame whose
# width is not a multiple of k shifts the grid per column and 11 of frame 0's
# 49 fall back to k = 1; a per-cell phase in `montage` is the upgrade.
DITHER_COLOURS = 200   # the encoder's signature; a 12-colour GIF is a pixel tool's
DITHER_TOL = 16        # dither moves a pixel by about this; WEBP_MERGE then merges it
DITHER_NEAR = 0.97
DITHER_EDGE = 0.9
DITHER_STRONG = 48     # a change over this is the drawing's, not the dither's


def _strong(a):
    """Strong changes between line i and i + 1, down and across. Once per
    image: inside _phase it was 1.37s of a k=1 JPEG's 16-k scan."""
    return tuple((np.abs(np.diff(a.astype(np.int16), axis=ax)).max(-1) > DITHER_STRONG).sum(1 - ax)
                 for ax in (0, 1))


def _phase(n, k):
    """(the block boundary's offset along one axis of `_strong`, the share of
    strong changes on it). In an upscale every strong change lands on a
    boundary, so the offset is the phase mod k holding most of them, and a
    share under 1 is detail finer than the grid: a vector curve, 1 px of
    sprite, a non-integer upscale."""
    at = (np.arange(len(n)) + 1) % k      # a change after line i is a boundary at i + 1
    c = np.bincount(at, weights=n, minlength=k)
    return int(c.argmax()), float(c.max() / max(c.sum(), 1))


def _near(a, k, dy, dx):
    """(share of pixels within DITHER_TOL of their k x k block's median, share
    equal to it), blocks starting at (dy, dx); partial border blocks left out."""
    a = a[dy:, dx:]
    h, w = a.shape[0] // k, a.shape[1] // k
    if h < 8 or w < 8:
        return 0.0, 0.0
    b = a[:h * k, :w * k].reshape(h, k, w, k, 4).transpose(0, 2, 1, 3, 4).reshape(h * w, k * k, 4).astype(np.int16)
    d = np.abs(b - np.median(b, 1, keepdims=True)).max(-1)
    return float((d <= DITHER_TOL).mean()), float((d == 0).mean())


def dither_grid(a, edge=DITHER_EDGE):
    """(k, dy, dx, exact agreement) of a dithered upscale, or (1, 0, 0, None)."""
    ny, nx = _strong(a)
    for k in range(16, 1, -1):
        (dy, ey), (dx, ex) = _phase(ny, k), _phase(nx, k)
        if min(ey, ex) < edge:
            continue   # and fall through: twice the true k fails here, the true k does not
        n, e = _near(a, k, dy, dx)
        if n >= DITHER_NEAR:
            return k, dy, dx, e
    return 1, 0, 0, None


def _lossy(im):
    """Whether the file's codec threw pixels away.

    WebP is two codecs in one container, and the format name says nothing about
    which: 83% of live WebP originals are VP8L, lossless (289 sampled,
    2026-09-28, nearly all pixilart). Called lossy by format, they went through
    the tolerant detector and a palette merge at WEBP_MERGE - exact pixels had
    close shades merged, and a proved 12x grid came back k=1 when the tolerant
    test overshot to 24 and the colour guard below threw the grid away
    (docs/measured/pixels-and-sheets.md § 14fk). Pillow does not report the
    codec, so this reads the first image chunk, inside an animation frame
    (ANMF, 16 bytes of header) or after the extended header (VP8X).
    """
    if im.format != "WEBP":
        return im.format in ("JPEG", "MPO")
    fp = im.fp
    at = fp.tell()
    try:
        fp.seek(12)
        while True:
            head = fp.read(8)
            if len(head) < 8:
                return True
            tag, n = head[:4], int.from_bytes(head[4:], "little")
            if tag == b"ANMF":
                fp.seek(16, 1)
                continue
            if tag in (b"VP8 ", b"VP8L"):
                return tag == b"VP8 "
            fp.seek(n + (n & 1), 1)
    finally:
        fp.seek(at)


def detect_scale(a, tol=FLAT_TOL):
    """Largest k where the *content* is (approximately) constant on k x k blocks.

    The tolerant twin of features.pixel_scale, for lossy files only - a lossless
    one gets the exact detector, because tolerance applied to it invents a grid
    that isn't there.

    Judged over the blocks that hold something other than the background, not
    over the canvas: a 100x150 sprite whose canvas is 91.3% flat blue passed
    FLAT_Q at k=10 with every block of the actual sprite misaligned, and came
    out of the block median as three dark squares. 206,508 rows - 20% of the
    corpus - were downscaled below their own pixel grid this way.
    """
    return _detect(a, tol)[0]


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


def _colours(a):
    """(distinct RGBA colours as float32, each pixel's index into them)."""
    vals, inv = np.unique(features._as_uint32(a.reshape(-1, 4)), return_inverse=True)
    return (np.stack([vals >> 24, (vals >> 16) & 255, (vals >> 8) & 255, vals & 255],
                     1).astype(np.float32), inv.ravel())


def _assign(cols, palette):
    """Nearest palette entry per pixel; alpha weighted like a colour channel.

    A KD-tree over <=256 points in 4D, not a broadcast: the naive
    pixels x palette x channels difference is both 54 GB and 150 s for a 13 Mpx
    image, while the tree answers the same query in seconds across all cores.
    Asked once per distinct colour (`_colours`) and fanned back out, because
    identical pixels have identical answers: 12M pixels of a phone photo are a
    few hundred thousand colours, and the per-pixel query was 19.6s of 345
    over 250 pending rows.
    """
    vals, inv = cols
    return cKDTree(palette).query(vals, workers=KD_THREADS)[1][inv]


def refine(a, palette, cols=None):
    """One median pass: each entry becomes the median of the pixels that chose
    it. The greedy pick lands a few units off true because it inherits one
    ringing-contaminated colour; the cluster median is closer."""
    flat = a.reshape(-1, a.shape[-1]).astype(np.float32)
    idx = _assign(cols or _colours(a), palette)
    # one sort, then contiguous slices. The boolean mask per entry re-scanned
    # every pixel once per palette entry - 256 full passes over the image.
    order = np.argsort(idx, kind="stable")
    edge = np.searchsorted(idx[order], np.arange(len(palette) + 1))
    return np.array([np.median(flat[order[edge[i]:edge[i + 1]]], axis=0)
                     if edge[i + 1] > edge[i] else p
                     for i, p in enumerate(palette)], np.float32)


def quantize(a, palette, cols=None):
    return palette[_assign(cols or _colours(a), palette)].astype(np.uint8).reshape(a.shape)


def keyframes(im, thr=MIN_CHANGE, max_read=MAX_READ):
    """The frames of `im` worth keeping, as RGBA arrays.

    Converted per frame, not once: GIF disposal means frame n is a patch over
    the canvas and the raw frame is transparent everywhere else.
    """
    keep, last = [], None
    for n, fr in enumerate(ImageSequence.Iterator(im)):
        if n >= max_read:
            break
        a = np.asarray(fr.convert("RGBA"))
        # a pixel compared as one uint32, not as four bytes and an any():
        # the same fraction for a quarter of the work
        if last is None or (a.view(np.uint32) != last.view(np.uint32)).mean() >= thr:
            keep.append(a)
            last = a
    return keep


def montage(frames, cap=MAX_CELLS, budget=MAX_MONTAGE):
    """`frames` laid out in reading order, or None if it would not fit.

    Evenly spaced when there are more than `cap`, first and last always in.
    """
    if len(frames) > cap:
        frames = [frames[i] for i in
                  np.linspace(0, len(frames) - 1, cap).round().astype(int)]
    h, w = frames[0].shape[:2]
    cols = int(np.ceil(np.sqrt(len(frames))))
    rows = int(np.ceil(len(frames) / cols))
    if rows * h * cols * w > budget:
        return None
    out = np.zeros((rows * h, cols * w, 4), np.uint8)
    for i, a in enumerate(frames):
        r, c = divmod(i, cols)
        # a coalesced frame is canvas-sized, but a truncated gif can differ
        out[r * h:r * h + a.shape[0], c * w:c * w + a.shape[1]] = a[:h, :w]
    return Image.fromarray(out), rows, cols, len(frames)


def restore(path, tol=FLAT_TOL, merge_dist=None):
    """Returns (cleaned RGBA image at native resolution, info dict).

    Uses nothing but the file itself. Lossless sources are only downscaled to
    their native grid; lossy ones additionally get their palette rebuilt.
    """
    grid = None
    with Image.open(path) as im:
        lossy = _lossy(im)
        gif = im.format == "GIF"
        if merge_dist is None:
            merge_dist = merge_distance(im)   # reads the table, before any resize
        was = im.size
        src = im
        if getattr(im, "n_frames", 1) > 1:
            keep = keyframes(im)
            m = montage(keep) if len(keep) >= MIN_KEY else None
            # keyframes() leaves the file seeked to the last frame it read,
            # and a still is frame 0 to every other stage: without this a GIF
            # of under MIN_KEY keyframes was cleaned (and, now, measured and
            # signed) as its *last* frame while everything else read its first
            im.seek(0)
            if m is not None:
                src, rows, cols, cells = m
                grid = {"rows": rows, "cols": cols, "cells": cells}
                was = src.size   # the montage is the artwork now, not the frame
        # same cap and same downscale as ingest, so the derived PNG matches the
        # width/height the row already carries
        a = np.asarray(features.fit(src).convert("RGBA"))
        capped = src.size != was   # fit() shrank it: the original is not the artwork

    # tolerance exists only to survive compression noise. Applied to a lossless
    # file it invents a grid that isn't there, and the block median then mixes
    # neighbouring colours into new ones - so a lossless file gets the exact
    # detector itself, not the tolerant one with its tolerance set to zero:
    # FLAT_Q let 10% of the blocks disagree by any amount even at tol=0.
    if lossy:
        k, med = _detect(a, tol)
        small = a if k == 1 else med.astype(np.uint8)
        if k > 1 and (len(np.unique(features._as_uint32(small.reshape(-1, 4))))
                      > len(np.unique(features._as_uint32(a.reshape(-1, 4))))):
            k, small = 1, a   # a real upscale factor can only ever remove colours
    else:
        # features.grid proved every k x k block constant, so its median is its
        # top-left pixel - a stride, where `downscale` sorted every block. Nor
        # can a stride add a colour, so the check above does not apply.
        k, dy, dx = features.grid(a)
        small = np.ascontiguousarray(_align(a, k, dy, dx)[::k, ::k]) if k > 1 else a
        if k == 1 and gif and len(np.unique(features._as_uint32(a.reshape(-1, 4)))) >= DITHER_COLOURS:
            k, dy, dx, _ = dither_grid(a)
            if k > 1:   # a lossy file in a lossless container: medians, then the palette rebuild
                lossy = True
                g = _align(a, k, dy, dx)
                g = g.reshape(g.shape[0] // k, k, g.shape[1] // k, k, 4)
                small = np.median(g, (1, 3)).round().astype(np.uint8)

    if lossy:
        cols = _colours(small)
        small = quantize(small, refine(small, recover_palette(small, merge_dist), cols), cols)
        small[..., 3] = np.where(small[..., 3] > 127, 255, 0)  # alpha is binary here
    # np.unique(..., axis=0) sorts structured rows and dominates the runtime on
    # large images; packing RGBA into one uint32 is the same answer ~10x faster
    colors = np.unique(features._as_uint32(small.reshape(-1, 4)))
    img, info = Image.fromarray(small), {
        "native_w": small.shape[1], "native_h": small.shape[0],
        "scale": k, "true_colors": len(colors),
        "true_palette": json.dumps([f"#{c:08x}" for c in colors[:32].tolist()]),
        "was_lossy": bool(lossy), "merge_dist": round(merge_dist, 1),
        # nothing happened: no palette rebuild, no grid to collapse, no cap. The
        # derived PNG would be a re-encode of the file we already have, and
        # 2.66M of them were 327 GB of the store's 1.34 TB - 71% of derived/.
        # `clean_path = path` is the state an unreadable file already lands in,
        # so every reader (COALESCE(clean_path, path), and the two that skip
        # fit() - variants.signature, groups.cells - which is why `capped`
        # is part of the test) is already correct for it.
        "noop": not lossy and k == 1 and not capped and grid is None,
    }
    if grid is not None:
        # cell size after fit() and the grid collapse, so `split` never has to
        # look at the montage again and /image can slice it.
        grid["cw"] = small.shape[1] // grid["cols"]
        grid["ch"] = small.shape[0] // grid["rows"]
        info["grid"] = grid
    return img, info


DERIVED = str(db.STORE / "derived")   # absolute: `db` is shadowed by the arg in run()
# restore() is pure CPU and single-threaded, so one core cleaned ~40 images/min
# while the scraper added ~200/min. The pool and its ceilings live in util, so
# the stats stage shares the same workers instead of spawning a second set.
KD_THREADS = max(1, (os.cpu_count() or 2) // WORKERS)   # don't oversubscribe


# WebP lossless, not PNG: 0.373x the bytes on the same 300 derived files
# (133 GB -> 48 GB over the corpus) and *faster* to read back, 3.8ms against
# 4.3ms, because every stage below decodes a third of the file. `exact` is the
# whole trap - without it libwebp zeroes the RGB under fully transparent pixels,
# which is visually nothing and changes 4% of the `variants.signature` hashes
# (8/200 sampled, every one of them only under alpha=0). It costs no bytes and
# no time. WEBP_MAX is libwebp's own ceiling; 639 derived images are over it and
# stay PNG rather than failing the stage.
#
# method 1 / quality 0 is the encoder's effort, not the image's fidelity - it is
# lossless at every setting. 65ms a derived image against 192 at method 2 /
# quality 100, for 1.24x the bytes (158 derived files, 2026-09-23; method 1 q25
# was 93ms at 1.10x, method 0 44ms at 1.73x). The owner took the bytes.
WEBP_MAX = 16383
WEBP = {"lossless": True, "quality": 0, "method": 1, "exact": True}


def _ext(w, h):
    return "png" if max(w, h) > WEBP_MAX else "webp"


def _save(img, out):
    """Write `img` to `out + '.tmp'`, in whatever format `out` is named for."""
    ext = out.rsplit(".", 1)[1]
    img.save(out + ".tmp", ext.upper(), **(WEBP if ext == "webp" else {}))


def _derive(img, info, source):
    """What `measure`, `sign` and `split` would each have decoded this image
    again to compute, off the pixels in hand.

    Those three stages opened COALESCE(clean_path, path) - the file this
    worker has just written, bit for bit (`exact` WebP), or the original when
    nothing changed, which is these pixels too. Three more decodes, two of
    them on the pipeline parent's threads: `sign` ran at 16 rows/s behind the
    GIL and sat 2.1M rows behind, `split` at 23 and 2.65M behind (2026-09-23).
    Each part fails on its own and leaves its column NULL, so its stage picks
    the row up the way it always did.
    """
    from . import groups, pixels, variants
    a = np.asarray(img)
    try:
        info["stats"] = pixels.of_image(img)
    except Exception:
        pass
    try:
        info["sig"] = variants.signature_of(a)[:2]
    except Exception:
        pass
    if "grid" not in info:            # a montage has recorded its own
        try:
            g = groups.geometry(a, source)
            if g != groups.WEAK:      # only the vector can answer that one
                info["sheet"] = g
        except Exception:
            pass


def _restore_to(args):
    """Worker: clean one file and write it. Returns (id, info, error)."""
    id_, path, out, source = args
    try:
        img, info = restore(path)
        _derive(img, info, source)
        if info["noop"]:
            return id_, info, None
        out += "." + _ext(*img.size)
        # tmp + rename, not a direct save: a crash between the write and the
        # row's commit left 79 truncated PNGs that every later stage then failed
        # to open forever. After a rename the final path is whole or absent.
        _save(img, out)
        os.replace(out + ".tmp", out)
        info["out"] = out
    except (Exception, MemoryError) as e:   # RLIMIT_AS hit -> keep the original
        # with_traceback(None), or the returned exception keeps restore()'s frames
        # alive - and their locals are the several float32 copies of the image
        # that just hit the limit. loky then pickles that to send it home and
        # dies of a second MemoryError inside _sendback_result, losing a warm
        # worker (and the rest of its chunk) instead of one image.
        return id_, None, e.with_traceback(None)
    return id_, info, None


def run(db, limit=None, where="true", root=None, redo=False):
    """Clean every image that has not been cleaned yet. Resumable.

    Writes a lossless PNG of the artwork at its native resolution and points
    the row at it; every later stage reads COALESCE(clean_path, path). If the
    cleaned pixels differ from what was already embedded, the stale vector is
    dropped so the pipeline recomputes it.

    The cleaning runs in a process pool; every db write stays here in the
    parent, so the pool never holds a connection or a transaction.
    """
    # Hoisted out of the loop: this pulls torch in, and down there the first
    # lossy row paid that 4-second import between its UPDATE and its commit -
    # with the write lock held the whole time. Function-local still, per the
    # module rule; `pad clean` now pays it up front instead of mid-row, and in
    # the pipeline the GPU lane has already imported embed anyway.

    from . import embed, groups, pixels, snow, variants

    root = root or DERIVED
    os.makedirs(root, exist_ok=True)
    if redo:
        # after a detector change: put the rows back in the pending set. The
        # derived PNG is overwritten in place, so nothing is unlinked - and
        # native_w is left alone, because it is what tells the loop below
        # whether this pass actually changed the pixels.
        db.execute(f"UPDATE images SET clean_path=NULL WHERE ({where})")
        db.commit()
    rows = db.execute(dupes.first(
        "SELECT id, path, native_w, source FROM images i",
        f"({where}) AND {pg.pending('clean')}", limit)).fetchall()
    if not rows:
        return
    jobs = [(r["id"], r["path"], os.path.join(root, str(r["id"])), r["source"])
            for r in rows]
    was = {r["id"]: r["native_w"] for r in rows}
    row_path = {r["id"]: r["path"] for r in rows}
    for id_, info, err in imap(_restore_to, jobs):
        if err is not None:
            # an unreadable file must not be retried forever: the pipeline picks
            # the cheapest stage with pending work, so a permanent failure here
            # would starve every later stage. Point at the original and move on.
            db.execute("UPDATE images SET clean_path=path WHERE id=?", (id_,))
            db.commit()
            yield id_, None, err
            continue
        # `palette_at` is computed from `true_colors` and `true_palette`, both
        # rewritten here, so the stamp goes with them (the rule every writer of
        # a stored input follows, and § 14hm's reason for the stamp).
        db.execute(
            "UPDATE images SET clean_path=?, native_w=?, native_h=?, true_colors=?,"
            " was_lossy=?, palette_at=NULL WHERE id=?",
            (row_path[id_] if info["noop"] else info["out"],
             info["native_w"], info["native_h"],
             info["true_colors"], info["was_lossy"], id_))
        # `true_palette` is wide and read only by a detail page, so it lives in
        # `image_side` (pg.py § 2): a filter over 6.6M rows wants the core to
        # fit in shared_buffers.
        db.execute("INSERT INTO image_side (image_id, true_palette) VALUES (?, ?)"
                   " ON CONFLICT (image_id) DO UPDATE"
                   " SET true_palette = EXCLUDED.true_palette",
                   (id_, info["true_palette"]))
        # ...and what it is, is whether these pixels differ from the ones the
        # rest of the store was computed from. cmd_clean reports it, so a
        # --redo pass that turns k=10 back into k=1 does not print "0 restored".
        info["rewrote"] = bool(info["was_lossy"] or info["scale"] > 1
                               or "grid" in info
                               or info["native_w"] != (was[id_] or info["native_w"]))
        if "grid" in info:
            # the montage *is* a sprite sheet, so record it the way `split`
            # would and skip the re-examination (groups.record_grid, entry 74).
            db.execute("UPDATE images SET sheet=?, has_meta=true WHERE id=?",
                       (info["grid"]["cells"], id_))
            db.execute(
                "INSERT INTO image_side (image_id, meta) VALUES (?, ?)"
                " ON CONFLICT (image_id) DO UPDATE SET meta ="
                " coalesce(image_side.meta, '{}'::jsonb) || EXCLUDED.meta",
                (id_, json.dumps({"grid": info["grid"]})))
        if info["rewrote"]:
            # the file it was embedded from is gone - and so is everything
            # else measured off those pixels: `stats` was computed from them
            # and the `align` cosines were scored against the vector this drops.
            # The width test is what makes --redo safe: a row re-cleaned from
            # k=10 to k=1 is lossless and scale 1, so the first two conditions
            # call it untouched while every stored vector is of other pixels.
            embed.forget(db, id_)
            db.execute("DELETE FROM image_stats WHERE image_id=?", (id_,))
            db.execute("DELETE FROM align WHERE image_id=?", (id_,))
            # the stamps go with what they stamped, in the same transaction:
            # a row holding no measurement and no `measured_at` is one the
            # merged stage will redo, which is the point (pg.py, § 5). The
            # reject gate's p read both the vector and the stats, and 5 of the
            # 720 band cards had been re-cleaned under it within hours.
            # `pix_conf` is a score of that same vector and `medium_at` its
            # pending set: left set, the captioners' gate kept reading the
            # answer for pixels that no longer exist. `tier_at` went the same
            # way until nothing pended on it (todo/done/136).
            db.execute("UPDATE images SET measured_at=NULL, aligned_at=NULL,"
                       " reject_at=NULL, medium_at=NULL"
                       " WHERE id=?", (id_,))
            # `dupes.cos` is that same vector's dot product with another one,
            # and `veto`'s pending set is `cos IS NULL`, so leaving it means
            # the table keeps a cosine of pixels that no longer exist and
            # nothing ever recomputes it. That is not hypothetical: every one
            # of the 417,268 retirements of 2026-08-31 was decided on
            # pre-re-clean pixels, and on the 12,930 the audit calls `different
            # canvas` the old cleaner had rendered both sides to the *same*
            # blank - cosine 1.0000 between unrelated drawings, 0.8673 once
            # cleaned properly (§ 14bz). Both sides are indexed, so this is two
            # index seeks per rewritten row.
            db.execute("UPDATE dupe_edges SET cos=NULL WHERE a_id=? OR b_id=?",
                       (id_, id_))
            # the variant signatures are hashes of these pixels too, and their
            # pending set is `shape_sha IS NULL` - a re-cleaned row would
            # otherwise keep the signature of the file it no longer is. The
            # family it is already in is *not* dropped here: `_attach_one`
            # only places rows in no family yet, so re-placing them
            # is `pad variants --group`, which re-elects representatives in
            # one pass instead of leaving families without one.
            db.execute("UPDATE images SET pix_sha=NULL, shape_sha=NULL WHERE id=?",
                       (id_,))
        # ...and then, for most rows, their new values straight away: the
        # worker measured, signed and judged the grid of the pixels it wrote
        # (_derive). Whatever it could not answer stays NULL and pending.
        if "stats" in info:
            db.execute(pixels._SQL, (id_, *info["stats"]))
            db.execute("UPDATE images SET measured_at=? WHERE id=?", (utcnow(), id_))
            # by name: `geom` joined the end of the stats tuple, so the last
            # column is `fill` and `snow.retire` would retire every opaque row
            snow.retire(db, id_, info["stats"][pixels.SNOW])
        if "sig" in info:
            db.execute("UPDATE images SET pix_sha=?, shape_sha=? WHERE id=?",
                       (*info["sig"], id_))
        if isinstance(info.get("sheet"), tuple):
            groups.record_grid(db, id_, info["sheet"])   # commits
        elif "sheet" in info:
            db.execute("UPDATE images SET sheet=? WHERE id=?", (info["sheet"], id_))
        db.commit()   # per row: the scraper writes to this db too, and a chunk-long
                      # write transaction locks it out past its busy_timeout
        if "sig" in info:
            # into its family, as `sign` does - once the signature is
            # committed, so the next recolour of it in this chunk finds it
            variants.attach(db, [id_])
        yield id_, info, None
