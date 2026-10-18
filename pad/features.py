"""Deterministic features: everything we can know without a model."""
import hashlib
import io
import json
from math import gcd
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

# The scraper pulls arbitrary files off the internet, and a 12428x12377 png in
# the reddit dump peaked this process at 6.4 GB: RGBA array + uint32 view +
# np.unique's sort + a copy per imagehash, all at 4 bytes/px. Cap it here, where
# every ingest path routes through, not at the callers. Same ceiling clean.py
# uses - above it nothing downstream would touch the image anyway.
# This is a memory guard, not a judgement, and nothing is rejected for tripping
# it: `fit` downscales instead. At 4096^2 it threw away perfectly good 5000x5000
# sheets, so it sits where ~40 bytes/px still fits a worker (~2.8 GB peak, 10 of
# them on a 93 GB box).
MAX_PIXELS = 8192 * 8192
# PIL's own bomb guard is off: it refuses to decode at all, and a file we can
# decode we want, downscaled. The ceiling that remains is RLIMIT_DATA per worker
# (util._limit_worker), which turns a real bomb into a MemoryError the caller
# already handles, after `fit` has capped everything downstream of the decode.
Image.MAX_IMAGE_PIXELS = None
PALETTE_SAMPLE = 16  # top-N colours stored

# Files that decode fine and contain nothing. Scrapers hit these constantly:
# a dead imgur link returns a 200 with a picture of the words "the image you are
# requesting does not exist" (993 copies in this corpus, all byte-identical).
# ponytail: exact sha256 only. It is zero-false-positive and covers every case
# seen so far; if a host starts serving the placeholder at varying sizes, match
# on phash distance gated by (width, height) instead.
BAD_SHA = {
    # imgur, 161x81 black-on-white "does not exist or is no longer available"
    "9b5936f4006146e4e1e9025b474c02863c0b5614132ad40db4b925a10e8bfbb9",
}


# A minimum-size rule was tried and removed once, for eating 1px palette strips
# and 6x3 sprites. Reinstated at 16 because that is not what it catches here: of
# 1.25M rows, 47k fall below it and 46.5k of those are 8x8 cells cut off sheets,
# showing nothing legible at any zoom. 3.8% of the corpus, and
# `pad restore --reason "too small"` reverses it if the judgement was wrong.
MIN_SIDE = 16


def reject(row) -> str | None:
    """Why this image is not worth keeping, or None to keep it.

    Judged from the extracted features alone, so it costs nothing on top of
    ingest and the same rule can re-scan rows already in the db. Deliberately
    conservative: every rule here fires only on images with no content at all,
    because a wrongly dropped sprite is unrecoverable and a kept dud is not -
    with one exception, MIN_SIDE, judged worth it on the numbers above it.
    """
    if row["sha256"] in BAD_SHA:
        return "placeholder"
    if min(row["width"], row["height"]) < MIN_SIDE:
        return "too small"
    if row["alpha_ratio"] == 1.0:
        return "blank"      # fully transparent
    if row["n_colors"] <= 1:
        return "blank"      # one solid colour, alpha included
    return None


MAX_SCALE = 64


def _edges(a, axis):
    """Positions i along `axis` where line i differs from line i - 1.

    One comparison pass per axis, then every k is arithmetic on the result: a
    whole-image block compare per candidate k cost 18.2s of 345 over
    clean+measure+sign on 250 pending rows.
    """
    b = a if axis == 0 else a.swapaxes(0, 1)
    same = (b[1:] == b[:-1]).all(axis=tuple(range(1, b.ndim)))
    return np.flatnonzero(~same) + 1


def grid(a: np.ndarray) -> tuple[int, int, int]:
    """(k, dy, dx): the largest k where the image is a lossless k-times upscale,
    with its blocks starting at row dy and column dx (partial blocks at the
    borders included). Native art returns (1, 0, 0).

    A block is constant iff every line not on a block boundary repeats the one
    before it, so the boundaries are exactly the lines that differ from their
    predecessor, and k is the gcd of their spacing on both axes. This asked,
    until 2026-09-28, only "is every k dividing gcd(w, h) a grid from (0, 0)",
    which missed 1.2% of the lossless rows `clean` left at full size - a crop by
    a non-multiple of k, a border strip, a canvas one pixel off
    (docs/measured/pixels-and-sheets.md § 14fk). That old answer - k dividing
    the canvas and every edge - is kept for an image whose edges have no
    spacing to read (a flat fill, one stripe): it divides every spacing, so it
    is never larger than the new one when both exist.
    """
    if a.ndim == 3 and a.shape[2] == 4 and a.dtype == np.uint8:
        # one uint32 per pixel, a free view: the compare was half of a scan's
        # 0.046s an image, and four byte compares plus an all() were most of it
        a = np.ascontiguousarray(a).view(np.uint32)[..., 0]
    ey, ex = _edges(a, 0), _edges(a, 1)
    k = gcd(int(np.gcd.reduce(np.diff(ey))) if len(ey) > 1 else 0,
            int(np.gcd.reduce(np.diff(ex))) if len(ex) > 1 else 0)
    if k < 2:
        k = int(np.gcd.reduce(np.r_[a.shape[0], a.shape[1], ey, ex]))
        ey = ex = ()   # anchored at the corner
    # a divisor of a grid's k is a grid too; past MAX_SCALE the proof rests on
    # a handful of edges, so keep the largest divisor under it
    k = max(d for d in range(1, min(k, MAX_SCALE) + 1) if k % d == 0)
    if k < 2:
        return 1, 0, 0
    return (k, int(ey[0] % k) if len(ey) else 0, int(ex[0] % k) if len(ex) else 0)


def pixel_scale(a: np.ndarray) -> int:
    """Largest k where the image is a lossless k-times upscale of a k-th size one.

    A 32x32 sprite saved at 512x512 returns 16. Native art returns 1.
    """
    return grid(a)[0]


def fit(im: Image.Image) -> Image.Image:
    """Downscale in place until the image fits MAX_PIXELS. Returns it.

    NEAREST, not the usual box filter: every other stage reads this as pixel
    art, and an averaging filter invents thousands of in-between colours that
    wreck n_colors, the palette and clean.py's palette recovery. `thumbnail`
    rather than `resize` because it drafts JPEGs down during the decode, so an
    oversize JPEG never holds its full size in memory at all.
    """
    if im.width * im.height > MAX_PIXELS:
        f = (MAX_PIXELS / (im.width * im.height)) ** 0.5
        im.thumbnail((max(1, int(im.width * f)), max(1, int(im.height * f))),
                     Image.NEAREST)
    return im


def on_black(im: Image.Image) -> Image.Image:
    """`im` as RGB composited onto black, which `convert("RGB")` is not: that
    reads the junk under alpha=0 as colour and a semi-transparent pixel at full
    strength. Masking those pixels out instead cost `aa` -0.056 [-0.102,
    -0.018] AUC on the owner's edges answers, because a sprite on transparency
    anti-aliases *through* alpha; on black that edge stays a ramp, +0.009
    [-0.002, +0.030] (docs/measured/attributes.md § 14jg).
    """
    if "A" not in im.getbands() and "transparency" not in im.info:
        return im.convert("RGB")
    im = im.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", im.size, (0, 0, 0, 255)), im).convert("RGB")


def small(im: Image.Image, cap: int) -> np.ndarray:
    """`im` as an int16 RGB array, at most `cap` on its long side.

    NEAREST for `fit`'s reason, and int16 because every caller subtracts two
    pixels. Shared so that one decode can answer several local measurements:
    dither and aa are one stage because of it (pad/pixels.py).
    """
    if max(im.size) > cap:
        f = cap / max(im.size)
        im = im.resize((max(4, int(im.width * f)), max(4, int(im.height * f))),
                       Image.NEAREST)
    return np.asarray(im, np.int16)


def _as_uint32(a: np.ndarray) -> np.ndarray:
    """RGBA pixels -> one uint32 each (R in the top byte), so np.unique stays
    fast on big images.

    A big-endian view of the four bytes, not the integer `dot` it was: the same
    values, but the dot was 24.7s of 345 over clean+measure+sign on 250 pending
    rows - an integer matmul per pixel for what is a reinterpretation.
    """
    if a.dtype == np.uint8 and a.shape[-1] == 4:
        return np.ascontiguousarray(a).view(">u4")[..., 0].astype(np.uint32)
    return a.astype(np.uint32).dot(np.array([1 << 24, 1 << 16, 1 << 8, 1], np.uint32))


def extract(path, data=None) -> dict:
    """`data` lets a caller that already holds the bytes skip the read - the
    scraper has just downloaded them, and re-reading the file it wrote was the
    smaller half of why this ran on its main thread."""
    data = Path(path).read_bytes() if data is None else data
    # decode from the bytes already in hand: opening the path again read every
    # file twice, and ingest is the one stage that touches every scraped file
    with Image.open(io.BytesIO(data)) as im:
        fmt = im.format
        # `frames` was a stage, and it is one getattr inside a decode this
        # function already pays: +0.49ms on a GIF and nothing measurable on
        # PNG or WebP (probes/frames_in_extract.py), which over a corpus 5.6%
        # GIF is 0.027ms an image - against a stage whose ordering SELECT
        # alone cost ~6.5s a call (redesign § 8).
        n_frames = getattr(im, "n_frames", 1)
        # capped before the convert, so the RGBA copy is already small. Every
        # feature below - width and height included - describes the image at
        # this size, so the row stays internally consistent; the original file
        # is untouched on disk.
        im = fit(im).convert("RGBA")
        a = np.asarray(im)
        # hash the converted image, not a fromarray() copy of it: two copies of
        # a large array were a third of the peak
        ph, dh = imagehash.phash(im), imagehash.dhash(im)

    flat = _as_uint32(a.reshape(-1, 4))
    colors, counts = np.unique(flat, return_counts=True)
    top = colors[np.argsort(-counts)[:PALETTE_SAMPLE]]
    alpha = a[..., 3]

    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "width": a.shape[1],
        "height": a.shape[0],
        "pixel_scale": pixel_scale(a),
        "n_colors": len(colors),
        "palette": json.dumps([f"#{c >> 8:06x}{c & 0xFF:02x}" for c in top.tolist()]),
        # a bool, not the 0/1 it was: the column is BOOLEAN now and psycopg
        # does not coerce a smallint into one
        "has_alpha": bool((alpha < 255).any()),
        "alpha_ratio": float((alpha == 0).mean()),
        "format": fmt or "",
        "bytes": len(data),
        "n_frames": n_frames,
        # imagehash gives unsigned 64-bit; shift into a signed bigint's range
        "phash": int(str(ph), 16) - (1 << 63),
        "dhash": int(str(dh), 16) - (1 << 63),
    }
