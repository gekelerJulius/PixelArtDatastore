"""Would the repaired pixels change `groups.run`'s sheet verdict? (entry 38)

`images.sheet` is the last column still holding a judgement computed from the
pixels the § 14bd re-clean overwrote. Re-running the stage over those rows is
cheap CPU, but a positive that is still a sheet gets unsplit and re-cut - new
ids for every cell, and its captions, vectors and attrs left on retired rows -
so the pass is booked on the flip rate, not on the row count.

This asks the verdict without the writes: `groups.verdict` is exactly what
`run()` decides on, minus the split. Read-only, no GPU, runs beside a pipeline.

A flip rate is only the repair's if the detector has not moved underneath it,
so the same sample is drawn twice: once over the rows whose pixels changed, and
once (`control`) over the rows whose did not, where every flip is the detector
disagreeing with its own past self.

    .venv/bin/python -m probes.sheet_redo [prerepair.db] [n_per_group] [control]
"""
import collections
import json
import random
import sys
import time

import numpy as np
from PIL import Image
from scipy.stats import binomtest

from pad import db, groups
from probes.repair_changed import CHANGED

CLASS = {1: "sheet", -1: "suspected", 0: "not"}


def klass(v):
    return CLASS[0 if v == 0 else (1 if v > 0 else -1)]


def dims(d, id_):
    """The (rows, cols) of the cut that is on disk, from the cells' own meta."""
    cells = [json.loads(r[0] or "{}").get("cell") for r in d.execute(
        "SELECT meta FROM images WHERE json_extract(meta,'$.sheet_of')=?", (id_,))]
    cells = [c for c in cells if c]
    return (max(c[0] for c in cells) + 1, max(c[1] for c in cells) + 1) if cells else None


def ci(k, n):
    lo, hi = binomtest(k, n).proportion_ci()
    return f"[{lo:.3f}, {hi:.3f}]"


def main(old, n, control=False):
    d = db.connect()
    d.execute("ATTACH DATABASE ? AS old", (old,))
    d.execute(f"CREATE TEMP TABLE changed AS {CHANGED}")
    # cells are out of scope by parentage, the same exclusion `redo` makes
    rows = d.execute(
        "SELECT i.id, i.sheet, json_extract(i.meta,'$.sheet_of') IS NULL AS top"
        " FROM images i LEFT JOIN changed c ON c.id = i.id"
        f" WHERE i.clean_path IS NOT NULL AND c.id IS {'NULL' if control else 'NOT NULL'}"
        ).fetchall()
    print("control: pixels the repair did NOT change" if control else
          "repaired: pixels the re-clean rewrote")
    pool = collections.defaultdict(list)
    for r in rows:
        pool[(klass(r["sheet"]), bool(r["top"]))].append(r["id"])
    for (k, top), ids in sorted(pool.items()):
        print(f"{k:<10} {'sheet' if top else 'cell ':<6} {len(ids):>8,}")

    rng = random.Random(38)
    for k in ("sheet", "suspected", "not"):
        ids = pool[(k, True)]
        sample = rng.sample(ids, min(n, len(ids)))
        flips = collections.Counter()
        regrid = novel = same = weak = novec = cells = 0
        t0 = time.time()
        for j, id_ in enumerate(sample, 1):
            row = d.execute("SELECT id, path, clean_path, source, license, meta"
                            " FROM images WHERE id=?", (id_,)).fetchone()
            try:
                a = np.asarray(Image.open(row["clean_path"]).convert("RGBA"))
            except Exception as e:
                flips[f"undecodable: {e}"] += 1
                continue
            v = groups.verdict(d, row, a)
            new = "sheet" if isinstance(v, tuple) else klass(v)
            flips[new] += 1
            if k == "sheet":
                # what a flip to "not" retires, and a re-cut retires and remakes
                cells += d.execute("SELECT count(*) FROM images WHERE"
                                   " json_extract(meta,'$.sheet_of')=?", (id_,)).fetchone()[0]
            if new == "sheet":
                shape = (len(v[0]), len(v[1]))
                if k == "sheet":
                    same += shape == dims(d, id_)
                    regrid += shape != dims(d, id_)
                else:
                    novel += shape[0] * shape[1]
                    # a weak lattice is decided by the embedding, and the
                    # re-clean re-pended embed-image: no vector, geometry alone
                    weak += groups._weak(v)
                    novec += groups.sheetness(d, id_) is None
            if j % 100 == 0:
                print(f"  {k}: {j}/{len(sample)} ({time.time()-t0:.0f}s)", flush=True)
        n_ = sum(flips.values())
        print(f"\n{k} ({len(ids):,} rows, {n_} sampled, {time.time()-t0:.0f}s)")
        for new, c in flips.most_common():
            print(f"   -> {new:<12} {c:>4}  {c/max(n_,1):6.1%} {ci(c, n_)}"
                  + ("  [unchanged]" if new == k else ""))
        if k == "sheet":
            print(f"   of those still sheets: {same} cut on the same grid,"
                  f" {regrid} on a different one; {cells:,} live cells in the sample")
        elif novel:
            print(f"   new cells implied by the flips: {novel};"
                  f" {weak} of the new sheets are weak lattices, {novec} have no vector")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(db.STORE / "prerepair.db"),
         int(sys.argv[2]) if len(sys.argv) > 2 else 200,
         len(sys.argv) > 3 and sys.argv[3] == "control")
