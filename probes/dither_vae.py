"""Does klein's VAE lose dithering faster than it loses the rest of a drawing?

Reads the round trips § 14jn's probe already wrote (probes/klein_vae_roundtrip.py,
under its OUT): no card needed. Each decode is block-medianed at the true scale
and every pixel is snapped to the nearest colour of the *true* palette - the
most generous reading, the VAE alone with an oracle scale and palette. Then,
per scale, it compares two kinds of 2x2 window of the truth:

* `dither` - near-colour checkerboards (`dither.of`'s footprint, same NEAR);
* `other` - every other window holding two or more colours (flat windows are
  excluded: they survive trivially and would flatter the baseline).

A window survives if all four of its pixels come back as their true palette
entry. Rows count when they hold at least MIN_WIN dither windows.

    .venv/bin/python probes/dither_vae.py
"""
import glob
import os
import sys
from collections import defaultdict

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, ".")
from pad import dither, util
from probes.klein_vae_roundtrip import OUT

MIN_WIN = 20


def windows(t):
    tl, tr, bl, br = t[:-1, :-1], t[:-1, 1:], t[1:, :-1], t[1:, 1:]
    d = ((tl == br).all(-1) & (tr == bl).all(-1) & (tl != tr).any(-1)
         & (np.abs(tl - tr).sum(-1) <= dither.NEAR))
    flat = (tl == tr).all(-1) & (tl == bl).all(-1) & (tl == br).all(-1)
    return d, ~d & ~flat


def main():
    surv = defaultdict(lambda: [[], []])    # k -> ([dither share], [other share]) per row
    for f in sorted(glob.glob(f"{OUT}/*.truth.npy")):
        id_ = os.path.basename(f).split(".")[0]
        t = np.load(f).astype(np.int16)
        d, o = windows(t)
        if d.sum() < MIN_WIN or not o.any():
            continue
        pal = np.unique(t.reshape(-1, 3), axis=0)
        tree = cKDTree(pal.astype(float))
        h, w = t.shape[:2]
        for p in glob.glob(f"{OUT}/{id_}.x*.png"):
            k = int(p.rsplit(".x", 1)[1][:-4])
            out = np.asarray(Image.open(p).convert("RGB"), np.float32)[:h * k, :w * k]
            raw = np.median(out.reshape(h, k, w, k, 3), axis=(1, 3))
            snap = pal[tree.query(raw.reshape(-1, 3))[1]].reshape(t.shape)
            ok = (snap == t).all(-1)
            win = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
            surv[k][0].append(win[d].mean())
            surv[k][1].append(win[o].mean())
    print(f"rows with >= {MIN_WIN} near-colour checkerboard windows; 2x2 windows coming back"
          " exact (oracle scale, true palette)")
    for k in sorted(surv):
        a, b = map(np.array, surv[k])
        lo, hi = util.boot(lambda u, v: float(np.mean(u - v)), a, b)
        print(f"  x{k:<2} n={len(a):>3}  dither {a.mean():.3f}  other {b.mean():.3f}  "
              f"diff {np.mean(a - b):+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
