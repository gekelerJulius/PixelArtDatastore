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
