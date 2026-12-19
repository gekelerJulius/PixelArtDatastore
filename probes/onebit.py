"""Detailed 1-bit art: black and white only, shading made of dithering.

`stats.dither` cannot find these. Its checkerboard has to join two *near*
colours (dither.NEAR), and black against white is as far apart as two colours
get, so every 1-bit image scores 0 (probes/dither_ncol.py).

`scan` reads the 56,014 live still images with 2-3 colours (transparency is
one) at 64x64 native or more. It keeps the 14,236 whose opaque pixels are one
dark colour (luma <= 64) and one light (>= 192). `write` tags the dithered
ones: at least 2% of 2x2 windows are a checkerboard, and at least 500 4x4
blocks are 20-80% light, i.e. shaded rather than flat or outline. That is
1,186 images, 991 of them neutral black and white. By eye about 27 of a
random 32 are the target (2026-10-01). The misses are photos run through a
dithering filter, MacPaint screenshots, and font and tile sheets.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/onebit.py scan
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/onebit.py write

`write` puts `image_facts` attr `onebit`, source `probe:onebit` (conf: checkerboard
coverage), which /images filters on with "1-bit dithered".
"""
import json
import sys
from multiprocessing import Pool
import numpy as np
from PIL import Image
from pad import db as dbmod


def feat(row):
    i, p = row
    try:
        a = np.asarray(Image.open(p).convert("RGBA"))
    except Exception:
        return None
    op = a[..., 3] > 127
    if op.sum() < 4096:
        return None
    rgb = a[..., :3][op].astype(np.int32)
    u = np.unique(rgb[:, 0] << 16 | rgb[:, 1] << 8 | rgb[:, 2])
    if len(u) != 2:
        return None
    lum = [((c >> 16 & 255) * 299 + (c >> 8 & 255) * 587 + (c & 255) * 114) // 1000 for c in u]
    if min(lum) > 64 or max(lum) < 192:
        return None
    hi = u[int(np.argmax(lum))]
    b = (a[..., 0].astype(np.int32) << 16 | a[..., 1].astype(np.int32) << 8 | a[..., 2]) == hi
    m4 = op[:-1, :-1] & op[1:, :-1] & op[:-1, 1:] & op[1:, 1:]
    x, y, z, w = b[:-1, :-1], b[:-1, 1:], b[1:, :-1], b[1:, 1:]
    checker = (x == w) & (y == z) & (x != y) & m4
    # isolated: differs from all 4 neighbours
    c = b[1:-1, 1:-1]
    iso = (c != b[:-2, 1:-1]) & (c != b[2:, 1:-1]) & (c != b[1:-1, :-2]) & (c != b[1:-1, 2:]) & op[1:-1, 1:-1]
    # midtone 4x4 blocks: both colours, 20-80% light -> shading rather than flat/line
    H, W = (b.shape[0] // 4) * 4, (b.shape[1] // 4) * 4
    blk = b[:H, :W].reshape(H // 4, 4, W // 4, 4).mean((1, 3))
    bop = op[:H, :W].reshape(H // 4, 4, W // 4, 4).all((1, 3))
    mid = ((blk >= .2) & (blk <= .8) & bop)
    n = int(op.sum())
    pure = all(abs(int(v >> s & 255) - int(u[k] >> 16 & 255)) < 24 for k in (0, 1) for v, s in ((u[k], 8), (u[k], 0)))
    return dict(id=i, w=a.shape[1], h=a.shape[0], opaque=n, pure=bool(pure), light=float(b[op].mean()),
                checker=float(checker.sum() / max(m4.sum(), 1)), iso=float(iso.sum() / n),
                mid=float(mid.sum() / max(bop.sum(), 1)), mid_n=int(mid.sum()))

OUT = "scratchpad/onebit.json"


def write(db):
    from pad import pg
    from pad.db import utcnow
    sel = [r for r in json.load(open(OUT)) if r["checker"] >= 0.02 and r["mid_n"] >= 500]
    db.executemany(pg.FACT, [(r["id"], "onebit", "probe:onebit", "dithered", r["checker"], utcnow())
                             for r in sel])
    db.commit()
    print(f"{len(sel):,} tagged onebit")


def scan(db):
    rows = db.execute("SELECT id, clean_path FROM images WHERE state='live' AND true_colors IN (2,3)"
                      " AND native_w*native_h >= 4096 AND coalesce(n_frames,1)=1 AND clean_path IS NOT NULL").fetchall()
    print(len(rows), "candidates", flush=True)
    out = []
    with Pool(12) as pool:
        for k, r in enumerate(pool.imap_unordered(feat, [tuple(r) for r in rows], chunksize=64)):
            if r:
                out.append(r)
            if k % 5000 == 0:
                print(k, len(out), flush=True)
    json.dump(out, open(OUT, "w"))
    print(len(out), "dark+light 1-bit")


if __name__ == "__main__":
    {"scan": scan, "write": write}[sys.argv[1]](dbmod.connect())
