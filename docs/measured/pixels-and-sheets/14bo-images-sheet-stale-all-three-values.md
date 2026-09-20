# § 14bo. `images.sheet` is stale on all three of its values, and the group entry 38 called free is the one that costs 184,000 rows (2026-09-09)


Entry 38's sample, with the control it did not ask for. `probes/sheet_redo.py`
replays `groups.verdict` - the decision `run()` acts on, factored out of it so
a sample does not have to pay the pass's writes - over 1,000 rows drawn from
each verdict class of the 222,800 images the § 14bd re-clean rewrote, and then
over 1,000 drawn the same way from rows the repair did **not** touch. The
second arm is the whole point: a flip is only the repair's if the detector
would not have flipped anyway, and `_plausible`, `_weak` and `SHEETNESS_MIN`
have all moved since these verdicts were written.

**The detector reproduces itself on pixels that did not change.**

| class (control, n=1000) | unchanged | -> sheet | -> suspected | -> not |
|---|---|---|---|---|
| `sheet` (71,778) | **1.000** [0.996, 1.000] | - | 0 | 0 |
| `suspected` (2,320) | 0.909 [0.889, 0.926] | 0.074 [0.059, 0.092] | - | 0.017 |
| `not` (360,033) | 0.996 [0.990, 0.999] | **0** (ub 0.004) | 0.004 | - |

**On the repaired rows it does not.** Same code, same seed, same sample size;
the `sheet` sample is 58% of that whole group:

| class (repaired, n=1000) | unchanged | -> sheet | -> suspected | -> not |
|---|---|---|---|---|
| `sheet` (1,728) | 0.721 [0.692, 0.749] | - | 0 | **0.279** [0.251, 0.308] |
| `suspected` (5,602) | 0.026 [0.017, 0.038] | **0.448** [0.417, 0.479] | - | 0.526 [0.495, 0.557] |
| `not` (64,520) | 0.845 [0.821, 0.867] | **0.147** [0.126, 0.170] | 0.008 | - |

Every cell that matters is outside its control interval by an order of
magnitude, so the column is stale in all three directions, not just the one the
entry expected. The negatives are the entry's hypothesis confirmed with a
bound: a canvas quantised to one colour has no lattice to find, and 14.7%
[0.126, 0.170] of the repaired negatives have one now against 0/1000 on
untouched pixels.

**The entry's arithmetic on the group sizes was off by the cells.** Its
215,470 negatives are 150,949 cells and 64,520 top-level images; `redo`
excludes cells by parentage, so only the 64,520 are ever examined. `sheet` and
`suspected` are unchanged at 1,728 and 5,602. (406 rows in the control are
*cells* carrying `sheet > 0`; parentage excludes them too, and they are not
this entry's problem.)

**And the cost is inverted.** Entry 38 booked its bill against the 1,728
positives - 22,360 cells to retire, ~26,880 to re-create - and called the other
two passes free because "they cut nothing unless their verdict flips". They
flip:

| pass | rows | flip to sheet | raw grid cells implied |
|---|---|---|---|
| `not` | 64,520 | ~9,485 | **~183,700** |
| `suspected` | 5,602 | ~2,510 | ~80,400 |
| `sheet` | 1,728 | 482 *unsplit* (~6,400 cells retired, none created) | ~16,000 re-cut |

~264,000 raw grid cells is an upper bound - `split()` drops blank and repeated
cells before writing - but even at half yield this is **+13% rows on a
1,037,103-image corpus, every one of them re-pending `embed-image`, both
captioners, the merge and `attrs`**. The 22,360 cells the entry was weighing
are the small number in the table.

**What the positives' re-cut actually buys is mostly nothing.** Of the 721
sampled sheets that are still sheets, 508 cut on the same grid dimensions and
213 on different ones - but the same measure reads 871/129 on the *control*,
where the pixels did not move, because the yardstick is `max(row)+1` over the
cells on disk and a dropped trailing blank row reads as a smaller grid. Real
re-grids are the 29.5% against that 12.9% floor, so roughly one sampled sheet
in six genuinely cuts differently and the rest would be retired and re-created
identically, losing their captions and vectors for it.

**The new sheets are not being decided by geometry alone, which was the
worry.** `embed-image` has refilled far enough that **0 of the 595 sampled
flips-to-sheet had no vector** - so `sheetness()` voted wherever it was asked.
It is asked on the weak lattices, and those are 53 of 147 (36%) in the
negatives group and 5 of 448 in the suspects. A 1xN or 2x2 lattice passed on a
0.02 zero-shot margin is exactly the shape `_plausible`'s docstring lists as
the detector's remaining failure mode (a banner, a comic strip, a poster
collage), and 36% of a 9,485-row pass is ~3,400 sheets riding on it. **That
precision is unmeasured and it is the only thing between this pass and a
five-figure count of cut-up artworks**, which the module's own trade calls
worse than every sheet it misses.

**So the order flips too.** The 482 positives that stop being sheets are pure
subtraction - cells cut from a parent that is not a sheet, retired through
`ingest.retire`, nothing ingested - and they are the one part of this that is
cheap, reversible and unambiguously right. Everything that *creates* rows waits
on a hand-checked precision estimate for the flips to `sheet`. Naming the exact
rows costs one dry pass: `verdict` over all 222,800 at the sampled rate
(4s/1000 on `sheet`, 11s/1000 on `not`) is **~15 minutes of one core** and
turns `--redo --where` from a class-wide sweep into a list of ids.
