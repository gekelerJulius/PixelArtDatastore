"""The split stage's standalone rate once it stopped cutting (entry 74).

The yardstick the entry was booked on: rows/s over a 2,000-row sample against
the 23.2 rows/s it ran at when a sheet became cell files and rows, and the
count of `images` rows the pass inserts, which must be 0.

    env -u PYTHONPATH .venv/bin/python probes/split_rate.py [n]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pad import db as _db, groups


def main(n=2000):
    d = _db.connect()
    before = d.execute("SELECT count(*) FROM images").fetchone()[0]
    t = time.time()
    seen = cells = suspect = 0
    for _, v in groups.run(d, limit=n, where="embedded_at IS NOT NULL"):
        seen += 1
        cells += max(v, 0)
        suspect += v == groups.SUSPECT
    el = time.time() - t
    after = d.execute("SELECT count(*) FROM images").fetchone()[0]
    print(f"{seen} rows in {el:.1f}s = {seen / el:.1f} rows/s;"
          f" {cells} cells detected, {suspect} suspect")
    print(f"images {before:,} -> {after:,} ({after - before} inserted)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
