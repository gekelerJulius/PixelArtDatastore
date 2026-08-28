"""Deterministic features: everything we can know without a model."""
import hashlib
import io
import json
from math import gcd

import imagehash
import numpy as np
from PIL import Image

# The scraper pulls arbitrary files off the internet, and a 12428x12377 png in
# the reddit dump peaked this process at 6.4 GB: RGBA array + uint32 view +
# np.unique's sort + a copy per imagehash, all at 4 bytes/px. Cap it here, where
# every ingest path routes through, not at the callers. Same ceiling clean.py
# uses - above it nothing downstream would touch the image anyway.
# This is a memory guard, not a judgement: at 4096^2 it was throwing away
# perfectly good 5000x5000 sheets, so it sits where ~40 bytes/px still fits a
# worker (~2.8 GB peak, 10 of them on a 93 GB box) and only real bombs trip it.
MAX_PIXELS = 8192 * 8192
Image.MAX_IMAGE_PIXELS = MAX_PIXELS * 2   # PIL's own bomb guard, one step above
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


def reject(row) -> str | None:
    """Why this image is not worth keeping, or None to keep it.

    Judged from the extracted features alone, so it costs nothing on top of
    ingest and the same rule can re-scan rows already in the db. Deliberately
    conservative: every rule here fires only on images with no content at all,
    because a wrongly dropped sprite is unrecoverable and a kept dud is not.
    A minimum-size rule was tried and removed - it ate 1px-tall palette strips
    and 6x3 sprites, and a 1x1 tracking pixel is already caught as blank.
    """
    if row["sha256"] in BAD_SHA:
        return "placeholder"
    if row["alpha_ratio"] == 1.0:
        return "blank"      # fully transparent
    if row["n_colors"] <= 1:
        return "blank"      # one solid colour, alpha included
    return None


def _divisors(n, cap=64):
    return [k for k in range(min(n, cap), 0, -1) if n % k == 0]


def pixel_scale(a: np.ndarray) -> int:
    """Largest k where the image is a lossless k-times upscale of a k-th size one.

    A 32x32 sprite saved at 512x512 returns 16. Native art returns 1.
    """
    h, w = a.shape[:2]
    for k in _divisors(gcd(w, h)):
        if k == 1:
            return 1
        # a wrong k is nearly always contradicted within the first few blocks,
        # so try a small k-aligned crop before comparing the whole image
        probe = (min(h, 8 * k), min(w, 8 * k))
        for hh, ww in dict.fromkeys([probe, (h, w)]):
            blocks = a[:hh, :ww].reshape(hh // k, k, ww // k, k, -1)
            # every pixel in a block must equal the block's top-left pixel
            if not (blocks == blocks[:, :1, :, :1]).all():
                break
        else:
            return k
    return 1


def _as_uint32(a: np.ndarray) -> np.ndarray:
    """RGBA pixels -> one uint32 each, so np.unique stays fast on big images."""
    return a.astype(np.uint32).dot(np.array([1 << 24, 1 << 16, 1 << 8, 1], np.uint32))


def extract(path, data=None) -> dict:
    """`data` lets a caller that already holds the bytes skip the read - the
    scraper has just downloaded them, and re-reading the file it wrote was the
    smaller half of why this ran on its main thread."""
    data = open(path, "rb").read() if data is None else data
    # decode from the bytes already in hand: opening the path again read every
    # file twice, and ingest is the one stage that touches every scraped file
    with Image.open(io.BytesIO(data)) as im:
        if im.width * im.height > MAX_PIXELS:
            raise ValueError(f"{im.width}x{im.height} > MAX_PIXELS: too big to ingest")
        fmt = im.format
        im = im.convert("RGBA")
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
        "has_alpha": int((alpha < 255).any()),
        "alpha_ratio": float((alpha == 0).mean()),
        "format": fmt or "",
        "bytes": len(data),
        # imagehash gives unsigned 64-bit; shift into sqlite's signed INTEGER range
        "phash": int(str(ph), 16) - (1 << 63),
        "dhash": int(str(dh), 16) - (1 << 63),
    }
