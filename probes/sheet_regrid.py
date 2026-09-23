"""The repaired sheets that stay sheets: does the repair propose a different cut?

The census (probes/sheet_dry.py) names the rows whose verdict flipped; this
names the rows whose *grid* did, which is the only part of the positives group
worth re-cutting - a re-cut retires every cell and gives the new ones fresh
ids, so proposing the grid that is already on disk costs the cells' captions,
vectors and attrs for a byte-identical cut (docs/measured/pixels-and-sheets.md § 14bp).

`dims()` reads the cut from the surviving cells, so a cell `split()` dropped as
blank or duplicate reads as a smaller grid: the control sample puts that floor
at 129/1000, which is most of the difference between this count and a real one.

Writes `sheet_regrid.csv` into the store, beside `sheet_flips.csv` and for
the same reason: /cuts reads it as a judging queue (`?q=regrid`), and a queue
that lives in `scratchpad/` is one `rm -rf` from an empty page.

    .venv/bin/python -m probes.sheet_regrid
"""
import sys

import numpy as np
from PIL import Image
from pad import db, groups
from probes.repair_changed import CHANGED
from probes.sheet_redo import dims

def main(out):
    d = db.connect()
    d.execute("ATTACH DATABASE ? AS old", (str(db.STORE / "prerepair.db"),))
    d.execute(f"CREATE TEMP TABLE changed AS {CHANGED}")
    rows = d.execute("SELECT i.* FROM images i JOIN changed c ON c.id=i.id"
                     " WHERE i.sheet > 0 AND i.clean_path IS NOT NULL").fetchall()
    # The 11,826 sheets `pad split --redo` has just cut are out of scope: this
    # detector cut them from these pixels minutes ago, so a proposed grid that
    # differs from `dims()` there is the dropped-blank floor by construction and
    # nothing else. Including them turned 388 rows into 5,842, all 5,454 of the
    # difference being sheets that had no cut to disagree with.
    fresh = {int(l.split(",")[0]) for l in
             (db.STORE / "sheet_flips.csv").read_text().splitlines()[1:]
             if "x" in l.split(",")[2]}
    rows = [r for r in rows if r["id"] not in fresh]
    same, regrid = 0, ["id,disk,proposed"]
    for n, r in enumerate(rows, 1):
        if n % 200 == 0:
            print(f"  {n}/{len(rows)}", flush=True)   # minutes, so it says where
        a = np.asarray(Image.open(r["clean_path"]).convert("RGBA"))
        v = groups.verdict(d, r, a)
        if not isinstance(v, tuple):
            continue
        old, new = dims(d, r["id"]), (len(v[0]), len(v[1]))
        if old == new:
            same += 1
        else:
            disk = f"{old[0]}x{old[1]}" if old else "?"   # no surviving cells
            regrid.append(f"{r['id']},{disk},{new[0]}x{new[1]}")
    print(f"{len(rows)} still sheets: {same} same grid, {len(regrid) - 1} re-grid")
    open(out, "w").write("\n".join(regrid) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(db.STORE / "sheet_regrid.csv"))
