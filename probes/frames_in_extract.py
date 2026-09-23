#!/usr/bin/env python
"""What `frames` costs if it moves into `features.extract`: one getattr.

`groups.frames` is `getattr(im, "n_frames", 1)` on an image `extract` already
has open (features.py line 136), so the stage's whole file cost is a header
walk PIL can do inside the ingest decode. This times extract() with and without
that read, over a sample weighted to the animated formats that actually pay
(PIL walks a GIF's frame chain to answer).

    taskset -c 8-19 env PYTHONPATH=. .venv/bin/python probes/frames_in_extract.py
"""
import io
import sys
import time

from PIL import Image

from pad import features
from pad.db import connect

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300


def plain(data):
    with Image.open(io.BytesIO(data)) as im:
        im.format
        features.fit(im).convert("RGBA")


def with_frames(data):
    with Image.open(io.BytesIO(data)) as im:
        im.format
        getattr(im, "n_frames", 1)
        features.fit(im).convert("RGBA")


if __name__ == "__main__":
    db = connect()
    for fmt in ("GIF", "WEBP", "PNG"):
        paths = [r[0] for r in db.execute(
            "SELECT path FROM images WHERE format=? ORDER BY random() LIMIT ?", (fmt, N))]
        blobs = []
        for p in paths:
            try:
                blobs.append(open(p, "rb").read())
            except Exception:
                pass
        if not blobs:
            print(f"{fmt}: no files")
            continue
        out = []
        for name, fn in (("plain", plain), ("+n_frames", with_frames)) * 2:
            t0 = time.perf_counter()
            for b in blobs:
                try:
                    fn(b)
                except Exception:
                    pass
            out.append((name, (time.perf_counter() - t0) / len(blobs) * 1000))
        print(f"{fmt:5s} n={len(blobs):4d}  " + "  ".join(f"{k} {v:6.2f}ms" for k, v in out))
