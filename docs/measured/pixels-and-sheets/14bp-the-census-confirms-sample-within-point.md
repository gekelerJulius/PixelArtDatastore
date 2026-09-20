# § 14bp. The census confirms the sample to within a point, and the subtraction is booked: 483 sheets, 7,528 cells retired (2026-09-09)


§ 14bo priced entry 38 from three 1,000-row samples. `probes/sheet_dry.py` then
ran `groups.verdict` over **every** repaired top-level row - 71,850 of them,
not the 222,800 the entry quoted, because 150,954 of the repaired rows are
cells and `redo` excludes those by parentage - and wrote the flips to a csv.
**453 seconds of one core with 8 decode threads**, half the 15 minutes the
sample's rate implied.

| was | becomes | rows | census | sampled (§ 14bo) |
|---|---|---:|---:|---:|
| `sheet` (1,728) | not a sheet | 482 | 27.9% | 27.9% |
| | `SUSPECT` | 1 | 0.1% | - |
| | still a sheet | 1,245 | 72.0% | 72.1% |
| `suspected` (5,602) | a sheet | 2,401 | 42.9% | 44.8% |
| | not a sheet | 3,078 | 54.9% | 52.6% |
| `not` (64,520) | a sheet | 9,426 | 14.6% | 14.7% |
| | `SUSPECT` | 625 | 1.0% | - |

Every class lands inside its sampled interval, which is what a correct sample
is supposed to do and is worth recording: the three exact intervals in § 14bo
were not wide, and the decision they gated was the right one to take on 3,000
rows rather than 71,850.

**The subtraction is done.** `pad split --redo` over the 483 ids that stop
being sheets: **7,528 cells retired** through `ingest.retire`, taking 15,659
captions with them, corpus 1,037,094 -> 1,029,566. Nothing was created and
nothing was deleted - `pad restore` reverses all of it. 482 rows are now
`sheet=0` and one is `SUSPECT`.

**The re-cut is 388 rows and most of that is measurement floor.**
`probes/sheet_regrid.py` compares each surviving sheet's proposed grid against
the cut on disk: of the 1,245 that stay sheets, **857 propose the grid they
already have and 388 propose a different one**. The control sample put the
floor of that comparison at 129/1000 (`dims()` reads the cut from surviving
cells, so a cell `split()` dropped as blank reads as a smaller grid), so ~163
of the 388 are that artefact and the real re-cut is **~225 rows**. Booking all
388 costs the cells of ~163 sheets their captions and vectors for a cut that
would come back identical.

**What is still unmeasured is unchanged by the census**: the *precision* of the
11,827 flips to `sheet`, 9,426 of which come from the negatives group where 36%
of the sampled new sheets are `_weak` lattices decided on a 0.02 `sheetness`
margin. A flip rate confirmed to a tenth of a point is still not evidence that
a flip is right, and this pass would cut ~264,000 raw cells out of artworks on
the strength of it.
