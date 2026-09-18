#!/usr/bin/env python
"""What merging `stats` and `pixels` into one stage buys: the second decode.

Both stages open COALESCE(clean_path, path) and both write columns of `stats`.
`outliers.measure` wants fit()+RGBA; `pixels._job` wants RGB capped at 1200 and
512. That is two decodes of the same file for one row, the same shape that
`dither`+`aa` already paid (probes/pixels_decode.py, 1.35x).

    taskset -c 8-19 env PYTHONPATH=. .venv/bin/python probes/stats_pixels_decode.py
"""
import sys
import time

import numpy as np
from PIL import Image

from pad import outliers, pixels
from pad.db import connect
from pad.features import fit, small

N = int(sys.argv[1]) if len(sys.argv) > 1 else 400


def separate(path):
    return outliers.measure(path), pixels._job((0, path))[1:]


def merged(path):
    """One open. pixels' arrays come off the un-fit image, exactly as today;
    fit() mutates in place with thumbnail, so it runs second."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        a = {cap: small(rgb, cap) for _, _, cap in pixels.COLS}
        vals = tuple(fn(a[cap]) for _, fn, cap in pixels.COLS)
        arr = np.asarray(fit(im).convert("RGBA"))
    return outliers._stats_of(arr) if hasattr(outliers, "_stats_of") else None, vals


if __name__ == "__main__":
    db = connect()
    paths = [r[0] for r in db.execute(
        "SELECT COALESCE(clean_path, path) FROM images WHERE clean_path IS NOT NULL"
        " ORDER BY random() LIMIT ?", (N,))]

    def decode_twice(p):
        with Image.open(p) as im:
            np.asarray(fit(im).convert("RGBA"))
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            [small(rgb, cap) for _, _, cap in pixels.COLS]

    def decode_once(p):
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            [small(rgb, cap) for _, _, cap in pixels.COLS]
            np.asarray(fit(im).convert("RGBA"))

    for name, fn in (("separate", separate), ("decode x2", decode_twice),
                     ("decode x1", decode_once)) * 2:
        t0 = time.perf_counter()
        for p in paths:
            try:
                fn(p)
            except Exception:
                pass
        dt = time.perf_counter() - t0
        print(f"{name:10s} {dt / len(paths) * 1000:6.2f} ms/img  ({len(paths) / dt:6.1f}/s)")
