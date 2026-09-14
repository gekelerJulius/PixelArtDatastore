#!/usr/bin/env python
"""What merging `dither` and `aa` into one stage buys: the second decode.

Both scores are local pixel relations over the same file, so the only thing
two stages bought was a second `Image.open` + `convert` + downscale. Run over a
uniform sample of live images, and check the merged form answers identically.

    taskset -c 8-19 env PYTHONPATH=. .venv/bin/python probes/pixels_decode.py

2026-09-14, n=400 uniform: separate 29.8ms/img, merged 22.0ms/img (1.35x), and
max |difference| 0.0 on both columns over 120 images.
"""
import sys
import time

from pad import aa, dither, pixels
from pad.db import connect

N = int(sys.argv[1]) if len(sys.argv) > 1 else 400


def separate(path):
    return dither.score(path), aa.score(path)


def merged(path):
    _, d, a = pixels._job((0, path))
    return d, a


if __name__ == "__main__":
    db = connect()
    paths = [r[0] for r in db.execute(
        "SELECT COALESCE(clean_path, path) FROM images WHERE clean_path IS NOT NULL"
        " ORDER BY random() LIMIT ?", (N,))]
    for name, fn in (("separate", separate), ("merged", merged)) * 2:
        t0 = time.perf_counter()
        for p in paths:
            try:
                fn(p)
            except Exception:
                pass
        dt = time.perf_counter() - t0
        print(f"{name:9s} {dt / len(paths) * 1000:6.2f} ms/img  ({len(paths) / dt:5.1f}/s)")
    worst = [0.0, 0.0]
    for p in paths[:120]:
        for i, (v, w) in enumerate(zip(separate(p), merged(p))):
            worst[i] = max(worst[i], abs(v - w))
    print(f"max |dither diff| {worst[0]}  max |aa diff| {worst[1]}")
