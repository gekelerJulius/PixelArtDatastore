"""Deterministic feature extraction and the ingest filter it feeds."""
import json

import numpy as np
from PIL import Image

from pad.features import BAD_SHA, MAX_PIXELS, extract, grid, pixel_scale, reject


def test_extract_and_reject(tmp):
    rng = np.random.default_rng(0)
    art = rng.integers(0, 255, (8, 8, 4), dtype=np.uint8)
    art[..., 3] = 255

    assert pixel_scale(art) == 1
    assert pixel_scale(np.kron(art, np.ones((16, 16, 1), np.uint8))) == 16

    p = tmp / "t.png"
    Image.fromarray(np.kron(art, np.ones((4, 4, 1), np.uint8))).save(p)
    f = extract(p)
    assert (f["width"], f["height"]) == (32, 32), f
    assert f["pixel_scale"] == 4, f
    assert f["n_colors"] == len(np.unique(art.reshape(-1, 4), axis=0)), f
    assert f["has_alpha"] == 0 and f["alpha_ratio"] == 0.0, f
    assert len(json.loads(f["palette"])) == 16 and f["format"] == "PNG"
    assert -(1 << 63) <= f["phash"] < 1 << 63

    # transparency + a flat 1-colour image (gcd edge case: scale caps at 64)
    art[0, 0, 3] = 0
    Image.fromarray(art).save(p)
    assert extract(p)["alpha_ratio"] == 1 / 64
    Image.fromarray(np.zeros((128, 128, 4), np.uint8)).save(p)
    assert extract(p)["pixel_scale"] == 64 and extract(p)["n_colors"] == 1
    # an oversize file is downscaled, not refused - but it must never be decoded
    # at full size, which is what peaked the scraper at 6.4 GB. Written 1-bit so
    # the file on disk stays tiny.
    big = tmp / "big.png"
    Image.new("1", (MAX_PIXELS // 4096 + 8, 4096)).save(big)
    f = extract(big)
    assert f["width"] * f["height"] <= MAX_PIXELS, (f["width"], f["height"])
    assert f["width"] > f["height"], f   # aspect kept
    # the ingest filter: fires on empty images, never on small-but-real ones
    assert reject(extract(p)) == "blank"                      # 128x128 all zero
    Image.fromarray(np.zeros((64, 64, 4), np.uint8)).save(p)  # fully transparent
    assert reject(extract(p)) == "blank"
    # below MIN_SIDE nothing is legible at any zoom, palette strips included
    for wh in [(1, 32), (6, 3), (2, 8), (15, 64)]:
        Image.fromarray(rng.integers(0, 255, (*wh, 4), dtype=np.uint8)).save(p)
        assert reject(extract(p)) == "too small", wh
    Image.fromarray(rng.integers(0, 255, (16, 16, 4), dtype=np.uint8)).save(p)
    assert reject(extract(p)) is None
    assert reject({"sha256": next(iter(BAD_SHA)), "width": 161, "height": 81,
                   "alpha_ratio": 0.0, "n_colors": 2}) == "placeholder"

    print("ok")



def test_grid_found_off_the_corner():
    """A cropped or padded upscale keeps its grid. The old test tried divisors
    of gcd(w, h) from (0, 0) only, and 1.2% of lossless live rows it called
    native were upscales cut a pixel off (docs/measured/pixels-and-sheets.md § 14fk)."""
    rng = np.random.default_rng(1)
    art = rng.integers(0, 256, (20, 30, 4), dtype=np.uint8)
    up = np.kron(art, np.ones((8, 8, 1), np.uint8))
    assert grid(up) == (8, 0, 0)
    assert grid(up[3:, 5:]) == (8, 5, 3)
    assert grid(np.zeros((40, 40, 4), np.uint8)) == (40, 0, 0)   # as before: canvas-bound
