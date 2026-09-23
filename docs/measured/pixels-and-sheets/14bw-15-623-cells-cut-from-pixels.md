# § 14bw. 15,623 cells were cut from pixels that no longer exist, and the grid queue only covers a third of the sheets they sit under (2026-09-09)


`groups.run` cuts a sheet from the **parent's `clean_path`** (`pad/groups.py:513`)
and writes each cell as its own PNG. So the old cleaner's damage is baked into
the cell file, and the cell's own clean stage — which runs on that file, not on
the parent — cannot undo it. A cell cut before its parent was repaired by the
§ 14bd re-clean is stale *in the pixels*, and the caption and vectors computed
from it are stale with it. This was found by hand at `/cuts?q=regrid`: cells
that were blurred past recognition next to a parent that reads clean.

`probes/cells_stale.py` dates every cell file against its parent's
`clean_path` — mtime, not the grid, because the question is "were these pixels
overwritten after the cut", which is exactly what an mtime comparison is:

| | cells |
|---|---|
| cells in the corpus | 595,312 |
| **cut before the parent was repaired** | **15,623** (2.6%) |
| cut after | 579,689 |
| file missing | 0 |

They sit under **1,318 sheets**, and everything derived from them is derived
from the damaged pixels: 15,623 captions, 15,623 image vectors, 12,995 of them
placed in a variant family, 7 `attributes` answers.

The reason this matters to entry 38 is the overlap, which is lopsided:

* **378 of the 388** rows in the re-grid queue have at least one stale cell.
  Grid disagreement and pixel staleness are nearly the same rows *in that
  direction* — unsurprising, since `dims()` reads the grid back off cells the
  damaged clean produced.
* But those 378 sheets hold only **1,808** of the 15,623 stale cells. The
  other **940 sheets** are stale in the pixels and *agree* on the grid, so
  nothing in `/cuts?q=regrid` will ever propose them.

So the entry-38 pass, gated on grid precision, repairs at most a third of the
sheets that need repairing, and the yardstick it is gated on does not measure
the larger half. The two are separate passes: a lattice fix, and a re-cut of
every sheet in `cells_stale.csv` regardless of grid.

The cheap repair — overwrite the cell PNGs in place, keeping the rows, since
`split()` writes a deterministic `{id}_{r}_{c}.png` and `ingest.add` returns
`None` for a path it already holds — **does not apply here.** The damage is not
cosmetic; the affected cells are unrecognisable, so their captions and vectors
are answers about different pictures and have to go. That is `--redo`'s retire
path, and the 15,623 captions and vectors above are its bill.
