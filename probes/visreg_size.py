"""Entry 78: size the palette cache and time both of its ends on a sample.

    taskset -c 8-19 env PAD_CLEAN_WORKERS=12 .venv/bin/python probes/visreg_size.py [n]

Builds shards for a random sample of live rows in a scratch root (not the real
cache), then reports the build rate, the compressed bytes per image scaled to
the corpus, and what one loader worker spends per image on read + zstd + all
eight views.
"""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

from pad import db, viscache


def main(n=3000):
    c = db.connect()
    live = c.execute("SELECT count(*) FROM images WHERE state='live'"
                     " AND clean_path IS NOT NULL").fetchone()[0]
    r = c.execute("SELECT id, clean_path, coalesce(source,''), coalesce(sheet,0) FROM images"
                  " TABLESAMPLE SYSTEM(0.2) WHERE state='live' AND clean_path IS NOT NULL"
                  f" ORDER BY random() LIMIT {n}").fetchall()
    root = Path(tempfile.mkdtemp(prefix="visreg-size-", dir=viscache.STORE))
    viscache.ROOT = root
    np.savez(root / "rows.npz", ids=np.array([x[0] for x in r], np.int64),
             paths=np.array([x[1] for x in r]), sources=np.array([x[2] for x in r]),
             sheets=np.array([x[3] for x in r], np.int32))
    t = time.time()
    viscache.build(c)
    dt = time.time() - t
    z = np.load(root / "shard-0000.npz")
    b = np.diff(z["off"])
    raw = z["hw"].prod(1) * np.where(z["npal"] > 256, 2, 1) + 4 * z["npal"]
    print(f"build: {len(b)} in {dt:.1f}s = {len(b) / dt:.0f} img/s"
          f" -> {live / (len(b) / dt) / 3600:.1f}h over {live:,}")
    print(f"size: {b.mean() / 1e3:.1f} kB/img (p50 {np.median(b) / 1e3:.1f}, p99"
          f" {np.percentile(b, 99) / 1e3:.0f}), zstd x{raw.sum() / b.sum():.1f}"
          f" -> {b.mean() * live / 1e9:.0f} GB corpus; wide {np.mean(z['npal'] > 256):.3f},"
          f" sheets with cells {np.mean(z['gri'] >= 0):.3f}, unreadable {len(z['bad'].item()) > 2}")
    cache = viscache.Cache(root)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(cache))
    t = time.time()
    for i in order:
        cache.get(i)
    tg = (time.time() - t) / len(cache)
    t = time.time()
    for i in order:
        viscache.views(*cache.get(i), rng)
    tv = (time.time() - t) / len(cache)
    print(f"loader, one process: read+zstd {tg * 1e3:.2f} ms, +views {tv * 1e3:.2f} ms/img"
          f" -> {12 / tv:.0f} img/s on 12 workers")
    for f in root.iterdir():
        f.unlink()
    root.rmdir()


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
