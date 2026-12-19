"""TODO 87: grids the two detectors cannot see.

`features.pixel_scale` (lossless) and `clean.detect_scale` (lossy) only try
factors of gcd(w, h), anchored at the top-left pixel. So an upscale that was
cropped by a non-multiple of k, padded, or given a border strip is stored at
k times its drawn size with `pixel_scale = 1`. This draws live rows the
detectors called native (`native_w = width AND native_h = height`, at least
128 wide), reads the
original file the way `clean.restore` does (`features.fit`, RGBA), and tries
every k in 2..16 at every offset (dy, dx) in [0, k)^2 on the image cropped to
whole blocks, with the detector the row's file would have got.

`pixel_scale = 1` is not that filter: the column is the exact detector run on
the original, so it is 1 on every JPEG, and `clean`'s own k shows only as
`native_w < width`. The first run used it and counted 27 of 33 lossy rows,
most of them grids `clean` had already found.


* lossless: exact, every block constant - `pixel_scale`'s column/row repeat
  masks, read at the offset instead of at 0;
* lossy (`clean._lossy`, which reads a WebP's codec): `clean._detect`'s test at a fixed k - FLAT_Q of the content blocks
  within FLAT_TOL, sampled first, then every block, then the rule that a real
  upscale can only remove colours.

A hit at offset (0, 0) is a k the gcd rule never asked about; any other offset
is a shifted grid. The kill bar (entry 87) is < 1% of the sample with an upper
bound < 2%. GIFs are left out: `restore` reads a montage of their keyframes,
which is not the file.

    env -u PYTHONPATH PYTHONPATH=. taskset -c 8-19 .venv/bin/python probes/grid_offset.py [N] [where]

`regress [N]` is the fix's yardstick: on lossless single-frame live rows,
`features.grid` against HEAD's (8ee7aea) `pixel_scale` on the same pixels. The
new k must never be smaller (the old one divides every edge spacing), and the
rows where it is larger are the ones a re-clean changes.

    ... probes/grid_offset.py regress [N]

`scan` is the same comparison over every lossless single-frame live row,
against the k its row already holds (`width / native_w`), appending the rows
whose k moved to logs/grid-scan.tsv - resumable from its last id - so the
re-clean touches those and not every scaled row, which `clean.run` would
re-embed whether or not the pixels moved.

    ./gpu-job.sh grid-scan env PYTHONPATH=. .venv/bin/python probes/grid_offset.py scan
"""
import functools
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from pad import clean, features, util
from pad.db import connect

KS = range(16, 1, -1)   # largest first: a k-grid at an offset also passes its divisors


def exact(a, k):
    h, w = a.shape[:2]
    col = np.ones(w, bool)
    row = np.ones(h, bool)
    col[1:] = (a[:, 1:] == a[:, :-1]).all(axis=(0, 2))
    row[1:] = (a[1:] == a[:-1]).all(axis=(1, 2))
    for dy in range(k):
        ny = (h - dy) // k
        if ny < 2:
            continue
        ry = row[dy:dy + ny * k].reshape(ny, k)[:, 1:].all()
        if not ry:
            continue
        for dx in range(k):
            nx = (w - dx) // k
            if nx >= 2 and col[dx:dx + nx * k].reshape(nx, k)[:, 1:].all():
                return dy, dx
    return None


def tolerant(a, k, content, rng):
    q = 1 - clean.FLAT_Q
    ncol = len(np.unique(features._as_uint32(a.reshape(-1, 4))))
    for dy in range(k):
        for dx in range(k):
            h, w = (a.shape[0] - dy) // k * k, (a.shape[1] - dx) // k * k
            if h < 2 * k or w < 2 * k:
                continue
            crop = a[dy:dy + h, dx:dx + w]
            grid = crop.reshape(h // k, k, w // k, k, 4)
            c = content[dy:dy + h, dx:dx + w].reshape(h // k, k, w // k, k).any((1, 3))
            by, bx = np.nonzero(c)
            if not len(by):
                continue
            if len(by) > clean.SAMPLE_BLOCKS:
                pick = rng.choice(len(by), clean.SAMPLE_BLOCKS, replace=False)
                bad, _ = clean._block_dev(grid[by[pick], :, bx[pick]], clean.FLAT_TOL)
                if bad.mean() > q + clean.SAMPLE_Z * (q * (1 - q) / clean.SAMPLE_BLOCKS) ** 0.5:
                    continue
            bad, med = clean._block_dev(
                grid.transpose(0, 2, 1, 3, 4).reshape(-1, k, k, 4), clean.FLAT_TOL)
            if bad.reshape(c.shape)[c].mean() > q:
                continue
            small = med.astype(np.uint8)
            if len(np.unique(features._as_uint32(small))) > ncol:
                continue
            return dy, dx
    return None


def probe(path):
    try:
        with Image.open(path) as im:
            if getattr(im, "n_frames", 1) > 1:
                return None
            lossy = clean._lossy(im)
            a = np.asarray(features.fit(im).convert("RGBA"))
    except Exception:
        return None
    if lossy:
        vals, counts = np.unique(features._as_uint32(a.reshape(-1, 4)), return_counts=True)
        top = int(vals[counts.argmax()])
        bg = np.array([top >> 24, (top >> 16) & 255, (top >> 8) & 255, top & 255], np.int16)
        content = np.abs(a.astype(np.int16) - bg).max(-1) > clean.FLAT_TOL
        rng = np.random.default_rng(0)
    for k in KS:
        hit = tolerant(a, k, content, rng) if lossy else exact(a, k)
        if hit:
            # the row can be stale rather than the detector blind: `clean`'s
            # error branch parks an unreadable file at clean_path = path, and a
            # later fix to restore() never re-pends it. Ask today's restore.
            try:
                now = clean.restore(path)[1]["scale"]
            except Exception:
                now = -1
            return path, lossy, k, hit, a.shape[1], a.shape[0], now
    return path, lossy, 1, None, a.shape[1], a.shape[0], None


OLD = "8ee7aea"   # the last commit with the gcd-only, (0, 0)-anchored pixel_scale


@functools.cache
def _old():
    import subprocess
    import types
    m = types.ModuleType("features_old")
    exec(subprocess.check_output(["git", "show", f"{OLD}:pad/features.py"]), m.__dict__)
    return m


def _regress(path):
    import time
    try:
        with Image.open(path) as im:
            if clean._lossy(im) or getattr(im, "n_frames", 1) > 1:
                return None
            a = np.asarray(features.fit(im).convert("RGBA"))
    except Exception:
        return None
    t = time.perf_counter()
    k0 = _old().pixel_scale(a)
    t0 = time.perf_counter() - t
    t = time.perf_counter()
    k1 = features.grid(a)[0]
    return path, k0, k1, t0, time.perf_counter() - t


def regress(n=2000):
    rows = connect().execute(
        "SELECT path FROM images TABLESAMPLE BERNOULLI (1) WHERE state = 'live'"
        " AND COALESCE(n_frames, 1) = 1 AND format NOT IN ('JPEG', 'MPO', 'GIF')"
        " ORDER BY random() LIMIT ?", (n,)).fetchall()
    with ProcessPoolExecutor(12) as ex:
        got = [g for g in ex.map(_regress, [r[0] for r in rows], chunksize=8) if g]
    m = len(got)
    for label, xs in (("same k", [g for g in got if g[1] == g[2]]),
                      ("new k larger", [g for g in got if g[2] > g[1]]),
                      ("new k smaller", [g for g in got if g[2] < g[1]])):
        lo, hi = util.ci(len(xs), m)
        print(f"  {label:14s} {len(xs):4d} / {m} {len(xs) / m:.4f} [{lo:.4f}, {hi:.4f}]")
    t0, t1 = np.array([g[3] for g in got]), np.array([g[4] for g in got])
    print(f"  seconds/image: old mean {t0.mean():.4f} p90 {np.quantile(t0, .9):.4f},"
          f" new mean {t1.mean():.4f} p90 {np.quantile(t1, .9):.4f}")
    for g in got:
        if g[1] != g[2]:
            print("   ", g[1], "->", g[2], g[0])


SCAN = "logs/grid-scan.tsv"


def _scan(r):
    id_, path, clean_path, k0, exact = r
    try:
        if exact:
            # an exact stride (width = k0 * native_w on both axes; 1 row in 300
            # was not, from an older cleaner) is the original at k0 from (0, 0), so
            # the original's edges are k0 times its edges and its grid k0 times
            # this one - read at 1/k0^2 of the pixels. 70% of the rows scanned
            # have k0 > 1.
            with Image.open(clean_path) as im:
                k1 = k0 * features.grid(np.asarray(im.convert("RGBA")))[0]
            k1 = max(d for d in range(1, min(k1, features.MAX_SCALE) + 1) if k1 % d == 0)
        else:
            with Image.open(path) as im:
                if clean._lossy(im) or getattr(im, "n_frames", 1) > 1:
                    return None
                k1 = features.grid(np.asarray(features.fit(im).convert("RGBA")))[0]
    except Exception:
        return None
    return (id_, k0, k1) if k1 != k0 else None


def scan(batch=20000):
    import os
    import time
    db = connect()
    last, seen, moved = 0, 0, 0
    if os.path.exists(SCAN):
        with open(SCAN) as f:
            for line in f:
                if line.startswith("#"):
                    last = max(last, int(line.split()[1]))
                else:
                    moved += 1
    t = time.time()
    with ProcessPoolExecutor(os.cpu_count()) as ex, open(SCAN, "a") as out:
        while True:
            rows = db.execute(
                "SELECT id, path, clean_path, CASE WHEN native_w > 0 THEN width / native_w ELSE 1 END"
                ", native_w > 0 AND clean_path <> path AND width / native_w > 1"
                " AND width = width / native_w * native_w AND height = width / native_w * native_h"
                " FROM images WHERE id > ? AND state = 'live' AND clean_path IS NOT NULL"
                " AND COALESCE(n_frames, 1) = 1 AND format NOT IN ('JPEG', 'MPO', 'WEBP')"
                " ORDER BY id LIMIT ?", (last, batch)).fetchall()
            db.rollback()   # no transaction held open across the batch
            if not rows:
                break
            for g in ex.map(_scan, [tuple(r) for r in rows], chunksize=64):
                if g:
                    out.write("%d\t%d\t%d\n" % g)
                    moved += 1
            seen += len(rows)
            last = rows[-1][0]
            out.write(f"# {last}\n")
            out.flush()
            print(f"id {last}: {seen} read, {moved} moved, {seen / (time.time() - t):.0f}/s",
                  flush=True)


def main(n=400, where="state='live'"):
    db = connect()
    rows = db.execute(
        "SELECT path FROM images TABLESAMPLE BERNOULLI (1)"
        f" WHERE {where} AND native_w = width AND native_h = height AND native_w >= 128"
        " AND COALESCE(n_frames, 1) = 1 ORDER BY random() LIMIT ?", (n,)).fetchall()
    with ProcessPoolExecutor(12) as ex:
        got = [g for g in ex.map(probe, [r[0] for r in rows], chunksize=4) if g]
    m = len(got)
    hits = [g for g in got if g[2] > 1]
    print(f"{where}: {len(rows)} drawn, {m} read, "
          f"{sum(g[1] for g in got)} lossy")
    blind = [g for g in hits if g[6] == 1]
    for label, xs in (("missed grid, any offset", hits),
                      ("  restore finds it today", [g for g in hits if g[6] and g[6] > 1]),
                      ("  restore fails today", [g for g in hits if g[6] == -1]),
                      ("  no detector finds it", blind),
                      ("    at (0,0), k not | gcd", [g for g in blind if g[3] == (0, 0)]),
                      ("    shifted", [g for g in blind if g[3] != (0, 0)]),
                      ("    lossless", [g for g in blind if not g[1]]),
                      ("    lossy", [g for g in blind if g[1]])):
        lo, hi = util.ci(len(xs), m)
        print(f"  {label:26s} {len(xs):4d} {len(xs) / m:.4f} [{lo:.4f}, {hi:.4f}]")
    for g in hits:
        print("   ", g[2], g[3], f"{g[4]}x{g[5]}", "lossy" if g[1] else "lossless",
              "restore k", g[6], g[0])


if __name__ == "__main__":
    if sys.argv[1:2] == ["scan"]:
        scan()
    elif sys.argv[1:2] == ["regress"]:
        regress(*map(int, sys.argv[2:3]))
    else:
        main(*([int(sys.argv[1])] if sys.argv[1:] else []), *sys.argv[2:3])
