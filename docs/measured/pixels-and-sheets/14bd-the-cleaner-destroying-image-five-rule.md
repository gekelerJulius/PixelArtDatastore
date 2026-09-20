# § 14bd. The cleaner was destroying one image in five, and the rule that did it was a quantile over the canvas (2026-09-08)


`/outliers` is where it showed: the top of `brightness`, `luma_range`,
`cast_rg`, `cast_yb` and the first pages of `dom_share` are, over and over, an
image whose derived PNG is nearly blank next to an original with a drawing in
it. It is not the outlier scoring - the scores are right about the file they
were given. `clean.restore` had thrown the artwork away before `stats` ever
measured it.

**The mechanism, exactly.** `detect_scale` accepts a grid `k` when
`quantile(per-block deviation, FLAT_Q=0.9) <= tol`, i.e. when **at most 10% of
the blocks disagree**, and it tries the largest `k` first. A block of empty
canvas agrees at every `k`. So any image whose canvas is more than 90%
background - one sprite in the middle, a sheet of small assets, a wide banner -
passes at a `k` far coarser than its real pixel grid, and `downscale`'s block
median then averages the whole sprite into a few squares. Image 174686 is a
100x150 PNG of a keychain on flat blue: **91.3% of its 10x10 blocks are exactly
flat**, so k=10 passed with every block of the actual drawing misaligned, and
316 colours became 5. 201692 (1152x768, k=48) and 249765 (8192x8192, k=8) are
the same arithmetic.

The `tol` argument was not the guard it looks like. `restore` already passed
`tol=0.0` for lossless files *because* tolerance invents grids - but FLAT_Q
still let a tenth of the blocks be wrong by any amount, so a lossless file got
a tolerant answer anyway. The exact detector next door,
`features.pixel_scale`, returns 1 for all three of those images.

**Blast radius: 206,508 rows, 20% of the corpus.** That is the lossless count
where the stored grid is strictly coarser than `features.pixel_scale`
(`was_lossy=0 AND width/native_w > pixel_scale`); 182,552 of them lost colours
outright. 41,323 more lossy rows are downscaled and cannot be checked against
an exact detector at all. Everything measured off those pixels is measured off
the damage: `stats` (hence the whole outlier ranking), `emb_image`, `align`,
and 458,779 caption rows.

**The fix is two lines and one of them is a name.** A lossless file gets
`features.pixel_scale` - the exact detector, not the tolerant one with its
tolerance set to zero. A lossy file keeps the tolerant search, but the quantile
is taken over the blocks that hold **content** (any pixel further than `tol`
from the image's most common colour) instead of over the canvas, so an empty
background can no longer outvote the drawing. On JPEGs the background is not
one colour any more, which is why the content test is `> tol` and not `!= bg`.

**On lossy files it is strictly more conservative, and that costs something
real.** 250 random lossy rows: **183 unchanged, 67 smaller**, never larger.
Three checked by eye were all cases where the old answer was destruction -
550141 is a running horse at k=6 and a five-pixel blob at k=60, 606152 a demon
head sharp at k=2 and mush at k=12, 508993 a tile sheet whose deviation profile
has a clean minimum at 14 and which the old rule cleaned at 56. But 579750 is
the other direction: a genuine 8x (or 16x) upscale of four sprites whose JPEG
ringing puts >10% of its content blocks past `tol` at k=8, so the new rule
returns 1 and leaves the file uncleaned. Under-restoring is a file we still
have; over-restoring is a file we do not.

**The repair is `pad clean --redo --where ...`,** which nulls `clean_path` for
the rows named and lets the ordinary stage re-clean them. Two things had to
change for that to be safe. The invalidation test was `was_lossy or scale > 1`,
which is exactly false for a row re-cleaned from k=10 back to k=1 - lossless,
scale 1 - so the stale vector, stats and align rows would have survived a
repair of the pixels underneath them; it now also fires when `native_w` moves.
And `--redo` with no `--where` is refused, because the corpus-wide form of it
is days of CPU and a re-embed of 1.03M images.

**Rate: 1,986 rows in 31s wall on 6 workers (64 img/s), so the 247,831 rows
that need it are ~65 minutes of CPU** - these were small files, so read it as a
floor, not a promise. 2,186 rows are repaired already (the `id % 97 = 3` slice,
run as the timing sample); their `k` now equals `pixel_scale` and their colour
counts survive the pass unchanged (19 -> 19). What the repair does *not* fix is
downstream: the captions of a destroyed image describe the damage, and nothing
drops them.

`probes/clean_grid.py` reproduces both halves: `--id 174686` prints the
flat-block fraction at the k the old rule chose, and with no arguments it runs
the old rule against the new one over a random lossy sample.
`tests/test_clean.py::test_sprite_on_a_big_canvas` is the offline regression -
a sprite on a 91%-flat canvas keeps its grid, and the same picture genuinely
upscaled 5x is still found to be 5x, because "never downscale" would pass the
first half on its own.
