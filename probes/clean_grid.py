"""What the old flat-block rule accepted as a pixel grid, and what the new one does.

The evidence behind docs/measured/pixels-and-sheets.md § 14bd. `clean.detect_scale` accepted a
grid k when at most 10% of *all* blocks deviated, largest k first - and a block
of empty canvas agrees at every k, so an image more than 90% background passed
at a grid far coarser than its own and the block median wiped the drawing out.

Two things it prints, and they are the two halves of that sentence:

* `--id <id> ...`: the flat-block fraction at the k the old rule chose, which
  is the number that has to sit just above FLAT_Q for the bug to fire (174686:
  0.9133 at k=10, 316 colours down to 5).
* no arguments: old rule against new on a random sample of lossy rows, which is
  the only place the tolerant search still runs. The new rule is strictly more
  conservative here - 183 unchanged, 67 smaller, never larger, of 250 - and
  under-restoring is a file we still have.

Run: .venv/bin/python -m probes.clean_grid [--id ID ...] [--n 250]
"""
import sys
from math import gcd

import numpy as np
from PIL import Image

from pad import clean, db, features


def old_detect(a, tol):
    """detect_scale as it was before § 14bd: the quantile over every block."""
    h, w = a.shape[:2]
    g, f = gcd(w, h), None
    for k in range(min(g, clean.MAX_SCALE), 1, -1):
        if g % k:
            continue
        if f is None:
            f = a.astype(np.float32)
        b = clean._blocks(f, k)
        med = np.median(b, axis=2, keepdims=True)
        if np.quantile(np.abs(b - med).mean(axis=(2, 3)), clean.FLAT_Q) <= tol:
            return k
    return 1


def load(d, id_):
    r = d.execute("SELECT path, format FROM images WHERE id=?", (id_,)).fetchone()
    with Image.open(r[0]) as im:
        lossy = im.format in ("JPEG", "MPO", "WEBP")
        return np.asarray(features.fit(im).convert("RGBA")), lossy


def explain(d, id_):
    a, lossy = load(d, id_)
    tol = clean.FLAT_TOL if lossy else 0.0
    ko = old_detect(a, tol)
    kn = clean.detect_scale(a, clean.FLAT_TOL) if lossy else features.pixel_scale(a)
    print(f"{id_}: {a.shape[1]}x{a.shape[0]} {'lossy' if lossy else 'lossless'}"
          f"  old k={ko}  new k={kn}")
    if ko > 1:
        b = clean._blocks(a.astype(np.float32), ko)
        dev = np.abs(b - np.median(b, axis=2, keepdims=True)).mean(axis=(2, 3))
        print(f"   at the old k: {float((dev == 0).mean()):.4f} of blocks exactly flat"
              f" (FLAT_Q is {clean.FLAT_Q}), q90 {float(np.quantile(dev, .9)):.2f}")


def sample(d, n):
    rows = d.execute("SELECT id FROM images WHERE was_lossy=1 AND native_w>0"
                     f" ORDER BY random() LIMIT {int(n)}").fetchall()
    same = smaller = bigger = 0
    for (id_,) in rows:
        try:
            a, _ = load(d, id_)
        except Exception:
            continue
        ko, kn = old_detect(a, clean.FLAT_TOL), clean.detect_scale(a, clean.FLAT_TOL)
        same += ko == kn
        smaller += kn < ko
        bigger += kn > ko
        if kn != ko:
            print(f"  {id_}: old k={ko:3d} -> new k={kn:3d}  {a.shape[1]}x{a.shape[0]}")
    print(f"lossy sample: {same} unchanged, {smaller} smaller, {bigger} larger")


if __name__ == "__main__":
    d = db.connect()
    args = sys.argv[1:]
    ids = [int(x) for x in args[args.index("--id") + 1:]] if "--id" in args else []
    if ids:
        for i in ids:
            explain(d, i)
    else:
        n = int(args[args.index("--n") + 1]) if "--n" in args else 250
        sample(d, n)
