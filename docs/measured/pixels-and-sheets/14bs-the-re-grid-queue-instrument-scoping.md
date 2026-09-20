# § 14bs. The re-grid queue is an instrument, and scoping it right took it from 5,842 rows to 388 (2026-09-09)


Entry 38's remainder needed a question `/cuts` could not ask: not "is this a
sheet" but "is the proposed cut better than the one already on disk", which is
two grids and not one. `/cuts?q=regrid` is that deck - the cells as they exist
laid back out at their own `(row, col)` beside `groups.overlay`'s proposal,
one answer per image into `attributes` under `sheet_regrid`, and the readout
is `wasted re-cuts` (the share landing on the grid already there) against
`worth cutting` (its exact lower bound over the queue).

**The cut on disk cannot be drawn as a grid, so it is drawn as its cells.**
`split()` stores `meta.cell` and never the boxes it cut on, and the pixels that
grid was computed from were overwritten by the § 14bd re-clean - so there is no
"old grid" to overlay. The cells themselves are the honest half anyway: they
are exactly what a re-cut retires, and a gap in the mosaic is a cell `split()`
dropped as blank or repeated, which is the same floor `dims()` reads too small.

**Re-running the probe against the corpus the re-cut had just changed said
5,842 rows, and 5,454 of them were an artefact of asking.** `probes/sheet_regrid.py`
compares every still-a-sheet row whose pixels the repair changed - and after
§ 14br that set includes the **11,826 sheets `pad split --redo` had just cut**.
This detector cut those from these pixels minutes earlier, so a proposed grid
differing from `dims()` there is the dropped-blank floor by construction and
nothing else. Excluding them reproduces § 14br's population exactly: **1,245
still sheets, 857 proposing the grid they have, 388 proposing another one**,
7,795 cells at risk. The scoping predicate is now in the probe, with the count
it costs to omit.
