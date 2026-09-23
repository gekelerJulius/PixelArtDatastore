"""Every row whose `sheet` verdict the § 14bd re-clean changed, by id (entry 38).

The sample (docs/measured/pixels-and-sheets.md § 14bo) priced the three passes; this names their
rows, so `--redo` can be given a list instead of a class-wide sweep - which
matters because two of the three classes create cells, and a class-wide sweep
also re-cuts the 72% of positives that come back the same grid for nothing.

Read-only, no GPU, ~8 minutes of one core beside a running pipeline. Writes a
csv of the flips only: id,old,new (new is a grid "RxC" or "not"/"suspected").
It defaults into the store beside `prerepair.db` because /cuts reads it: the
judging queue is this list, and a file under `scratchpad/` is one `rm -rf` from
the page going empty.

    .venv/bin/python -m probes.sheet_dry [prerepair.db] [out.csv]
"""
import collections
import sys
import time

import numpy as np
from PIL import Image

from pad import db, groups, util
from probes.repair_changed import CHANGED
from probes.sheet_redo import klass

FLIPS = "sheet_flips.csv"    # /cuts reads this; see browse.cut_queue

COLS = "SELECT id, path, clean_path, source, license, meta, sheet FROM images WHERE id=?"


def decode(row):
    try:
        return row, np.asarray(Image.open(row["clean_path"]).convert("RGBA"))
    except Exception as e:
        return row, e


def main(old, out):
    d = db.connect()
    d.execute("ATTACH DATABASE ? AS old", (old,))
    d.execute(f"CREATE TEMP TABLE changed AS {CHANGED}")
    ids = [r[0] for r in d.execute(
        "SELECT i.id FROM images i JOIN changed c ON c.id = i.id"
        " WHERE i.clean_path IS NOT NULL"
        "   AND json_extract(i.meta,'$.sheet_of') IS NULL")]
    print(f"{len(ids):,} repaired top-level rows", flush=True)

    rows = (d.execute(COLS, (i,)).fetchone() for i in ids)
    flips = collections.Counter()
    t0 = time.time()
    with open(out, "w") as f:
        f.write("id,old,new\n")
        for j, (row, a) in enumerate(util.tmap(decode, rows, workers=8), 1):
            if isinstance(a, Exception):
                flips["undecodable"] += 1
                continue
            v = groups.verdict(d, row, a)
            new = f"{len(v[0])}x{len(v[1])}" if isinstance(v, tuple) else klass(v)
            was = klass(row["sheet"])
            flips[(was, "sheet" if isinstance(v, tuple) else new)] += 1
            if was != ("sheet" if isinstance(v, tuple) else new):
                f.write(f"{row['id']},{was},{new}\n")
            if j % 5000 == 0:
                print(f"  {j:,}/{len(ids):,} ({time.time()-t0:.0f}s)", flush=True)
    print(f"\n{time.time()-t0:.0f}s")
    for k, c in sorted(flips.items(), key=lambda kv: -kv[1]):
        print(f"  {k} {c:>8,}" + ("  [unchanged]" if k[0] == k[1] else ""))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(db.STORE / "prerepair.db"),
         sys.argv[2] if len(sys.argv) > 2 else str(db.STORE / FLIPS))
