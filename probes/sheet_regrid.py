"""The repaired sheets that stay sheets: does the repair propose a different cut?

The census (probes/sheet_dry.py) names the rows whose verdict flipped; this
names the rows whose *grid* did, which is the only part of the positives group
worth re-cutting - a re-cut retires every cell and gives the new ones fresh
ids, so proposing the grid that is already on disk costs the cells' captions,
vectors and attrs for a byte-identical cut (docs/measured.md § 14bp).

`dims()` reads the cut from the surviving cells, so a cell `split()` dropped as
blank or duplicate reads as a smaller grid: the control sample puts that floor
at 129/1000, which is most of the difference between this count and a real one.

    .venv/bin/python -m probes.sheet_regrid out.txt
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
    same, regrid = [], []
    for r in rows:
        a = np.asarray(Image.open(r["clean_path"]).convert("RGBA"))
        v = groups.verdict(d, r, a)
        if not isinstance(v, tuple):
            continue
        (same if (len(v[0]), len(v[1])) == dims(d, r["id"]) else regrid).append(r["id"])
    print(f"{len(rows)} still sheets: {len(same)} same grid, {len(regrid)} re-grid")
    open(out, "w").write("".join(f"{i}\n" for i in regrid))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "regrid_ids.txt")
