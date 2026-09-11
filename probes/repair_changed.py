"""Which rows the § 14bd re-clean actually changed, against a pre-repair backup.

"Every row the pass touched" is the wrong set: a re-clean that returns the same
grid rewrites the same pixels, and nothing measured from them is stale. The
right set is a join against a copy of the corpus from before the pass, which the
nightly `backup-db.sh` snapshot already is - `native_w`/`native_h` differing is
exactly "these pixels are not the pixels the rest of the store was computed
from".

It names 222,804 images of the 245,645 the pass rewrote (docs/measured/pixels-and-sheets.md
§ 14bf): all 204,322 lossless, the 2,186-row timing sample, and 14,590 of the
41,323 lossy rows - the other 26,733 lossy rows came back with the grid they
already had. That list is what `pad retire-captions --ids` was given.

The snapshot has to be unpacked first (it is zstd, and it is a plain database
once unpacked):

    zstd -d backups/library-20260908-0438.db.zst -o prerepair.db
    .venv/bin/python -m probes.repair_changed prerepair.db [out.txt]
"""
import sys

from pad import db

CHANGED = ("SELECT i.id FROM images i JOIN old.images o ON o.id = i.id"
           " WHERE i.native_w IS NOT NULL AND o.native_w IS NOT NULL"
           "   AND (i.native_w <> o.native_w OR i.native_h <> o.native_h)")

if __name__ == "__main__":
    old = sys.argv[1] if len(sys.argv) > 1 else str(db.STORE / "prerepair.db")
    out = sys.argv[2] if len(sys.argv) > 2 else "changed_ids.txt"
    d = db.connect()
    d.execute("ATTACH DATABASE ? AS old", (old,))
    ids = [r[0] for r in d.execute(CHANGED)]
    open(out, "w").write("".join(f"{i}\n" for i in ids))
    print(f"{len(ids):,} images whose pixels changed -> {out}")
    # what was measured from the pixels that are gone, by the stage that wrote it
    for r in d.execute(
            "SELECT c.model, count(*) FROM captions c"
            f" WHERE c.image_id IN ({CHANGED}) GROUP BY 1 ORDER BY 2 DESC"):
        print(f"   {r[0]:<24} {r[1]:,} captions")
