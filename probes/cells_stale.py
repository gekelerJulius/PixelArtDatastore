"""How many already-cut cells were cut from pixels that no longer exist.

`groups.run` cuts a sheet from the *parent's* `clean_path` (pad/groups.py:513)
and writes each cell as its own file, so the old cleaner's damage is baked into
the cell PNG. The cell's own clean stage then ran on that file and cannot undo
it - a cell cut before its parent was repaired is stale in the pixels, not just
in the grid, and everything computed from it (caption, vectors, attrs) is stale
with it.

The signal is mtime, not the grid: a cell file older than its parent's
`clean_path` was cut from pixels the § 14bd re-clean has since overwritten.
That is independent of whether the *proposed* grid differs, which is what
`/cuts?q=regrid` measures - the two sets are not the same question.
"""
import os

from pad import db

Q = ("SELECT c.id, c.path, c.clean_path, p.clean_path pclean,"
     "       json_extract(c.meta,'$.sheet_of') parent"
     "  FROM images c JOIN images p"
     "    ON p.id = json_extract(c.meta,'$.sheet_of')"
     " WHERE json_extract(c.meta,'$.sheet_of') IS NOT NULL"
     "   AND p.clean_path IS NOT NULL")


def mtime(p):
    try:
        return os.path.getmtime(p)
    except OSError:
        return None


def main():
    d = db.connect()
    rows = d.execute(Q).fetchall()
    stale, fresh, gone, parents = [], 0, 0, set()
    for i, r in enumerate(rows):
        if i % 5000 == 0:
            print(f"  {i}/{len(rows)}", flush=True)
        cell, par = mtime(r["path"]), mtime(r["pclean"])
        if cell is None or par is None:
            gone += 1
            continue
        if cell < par:
            stale.append(r["id"])
            parents.add(r["parent"])
        else:
            fresh += 1
    print(f"\ncells: {len(rows)}  stale {len(stale)}  fresh {fresh}  missing file {gone}")
    print(f"sheets with at least one stale cell: {len(parents)}")

    if not stale:
        return
    ids = ",".join(str(i) for i in stale)
    for name, sql in (
            ("captions", f"SELECT count(DISTINCT image_id) FROM captions WHERE image_id IN ({ids})"),
            ("image vectors", f"SELECT count(*) FROM emb_image WHERE image_id IN ({ids})"),
            ("attrs answers", f"SELECT count(*) FROM attributes WHERE image_id IN ({ids})"),
            ("in a variant family", f"SELECT count(*) FROM images WHERE id IN ({ids}) AND variant_id IS NOT NULL")):
        print(f"  {name:22} {d.execute(sql).fetchone()[0]}")
    p = db.STORE / "cells_stale.csv"
    p.write_text("id\n" + "".join(f"{i}\n" for i in stale))
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
