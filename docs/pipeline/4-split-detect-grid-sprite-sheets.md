# 4. `split` — detect the grid in sprite sheets. It does not cut


Finds the background lines, keeps the bands whose size matches the modal one
(sheets are often annotated; demanding every band be uniform finds no grid at
all), and extrapolates the pitch to recover cells the mask never revealed.

**The cut is gone (entry 74, docs/measured/pixels-and-sheets.md § 14ea).** Cutting
made a sheet's cells 1.43M new images to clean, embed and caption — 17.8% of
the live corpus and a 25-day pending set — and every one of them was a fragment
of an image the corpus already held. A sheet left whole groups its own parts,
is a form a generative model can learn, and makes a re-detection an UPDATE
instead of a re-ingest. `groups.record_grid` writes `images.sheet` = cells
detected and `image_side.meta.grid = {rows, cols, cw, ch}`, so anything
downstream can still cut on demand and `/cuts` can still ask a person whether
the grid is right. Measured standalone at **32.8 rows/s** over 2,000 rows
against 23.2 when it cut, with 0 rows inserted into `images`.

**Behind `embed-image`, not ahead of it as it used to be.** Deciding whether a
lattice of gutters is a sheet or a banner needs the image's own vector
(`groups.sheetness`): geometry alone called one artwork in twenty a sheet, and
the failures are all the same shapes — a nameplate banner, a comic strip, a
font specimen, a poster collage. Geometry now handles anything with a big grid
on its own, and `_weak` hands the 1×N and 2×2 cases to the embedding.

Resumable on `images.sheet`: NULL unexamined, 0 not a sheet (or is a cell of
one), −1 a grid was found but not trusted, n the cells of the grid. `pad split
--redo` re-examines everything after a detector change, and now costs one
`UPDATE` per row rather than retiring and re-ingesting a sheet's cells.

The 1,428,930 cells cut before this are retired, not deleted (entry 75), and
`probes/cells_stale.py` — every cell file's mtime against its parent's
`clean_path` — is the check that belonged to the cutting era.
