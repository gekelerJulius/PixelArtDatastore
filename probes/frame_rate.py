"""Per-format cost of `groups.frames` - the `frames` stage's whole per-row cost.

Quoted in `groups.count_frames` and TODO entry 66: it is what says every format
can be read rather than trusting `images.format` to rule animation out. An APNG
is a PNG, and 0.17ms is cheaper than being wrong about which rows those are.

    taskset -c 8-19 .venv/bin/python probes/frame_rate.py
"""
import time

from pad import db as d
from pad import groups

c = d.connect()
for fmt, n in (("GIF", 300), ("PNG", 2000), ("WEBP", 300), ("JPEG", 300)):
    rows = [r[0] for r in c.execute(
        "SELECT path FROM images WHERE format=? ORDER BY id LIMIT ?", (fmt, n))]
    t = time.time()
    tot = multi = 0
    for path in rows:
        k = len(groups.frames(path))
        tot += k
        multi += k > 1
    dt = time.time() - t
    print(f"{fmt:5} {len(rows):5} files  {dt / len(rows) * 1000:7.2f} ms/file  "
          f"{multi / len(rows):5.1%} animated  mean {tot / len(rows):7.1f} frames",
          flush=True)
