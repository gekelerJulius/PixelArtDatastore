# The pixels on disk: the cleaner, noise, and sprite sheets

Part of the measurement log; [the index](README.md) maps every section to its file. Append new sections at the end of the file whose question they answer, under the next free id, and correct an old one with a new one rather than editing it.

## 14ag. Entry 31 was two different bugs, and neither was the detector's threshold (2026-09-06)

The entry read "the splitter looked at a 5x6 grid of captioned sprites and said
'not a sheet'... an hour to see why, unknown to fix". Both halves of it were
misdiagnosed, in opposite directions.

**`pixelgpt-contactsheet` is not artwork.** The 151 rows' `path` is
`PixelGPT-24x24-20K-Free-v1.0/contact_sheets/categories/*.png` - the *vendor's
own index pages* over the 19,966 `pixelgpt` sprites this corpus already holds
individually. Four captions read off the first sheet's cells ("leopard frog
jumping", "frog with fly on ton", "spotted frog", "newt tail blob") each match
exactly one `source='pixelgpt'` row. Splitting them would have manufactured
duplicates of rows we have; the entry's "make `sheet` mean what it says" would
have kept 151 index pages in every embedding table and every pending set.
**Retired** through `ingest.retire` (reason: "vendor contact sheet: index page
over pixelgpt sprites already ingested individually"), so the files stay on disk
and `pad restore` reverses it. The 27 attribute answers on them survive as
orphans - `attributes` is not in retire's delete list, by the same rule that
exempts `verdicts` and `gt-%` captions.

**`hf:lpc-4view` is a detector that is 3.4% consistent on a uniform source.**
1,731 rows detected as `sheet=4`; **48,038 identically-shaped rows missed**. Not
a borderline call - the source is uniform to the pixel:

* every row is 128x128, and the 1,731 that *were* cut all cut on the same 2x2
  grid into 64x64 cells (`cell` is `[0,0] [0,1] [1,0] [1,1]`, 1,690-1,715 of
  each);
* 300 sampled missed rows: **0 with an empty quadrant**, per-quadrant mean ink
  0.215-0.265, minimum coverage over all 1,200 quadrants 0.181;
* 24 sampled visually are all one character in four views.

This is `detect_sheet`'s documented blind spot, not a tuning error - the four
views are packed edge to edge and **a packed sheet has no gutters to find**. The
seam detector that would find them was tried and removed for good reason (16
ordinary artworks flagged to win 10 real sheets). So the fix is not in the
detector at all: `groups.SOURCE_GRIDS` is one dict entry saying this source is
2x2 by construction, checked before any geometry runs. Exact where a threshold
change would have been a corpus-wide risk.

**What the split costs, measured before it was booked.** 48,032 sheets x 4 =
~192,000 new 64x64 rows. The split pass itself is **~30 minutes of CPU** (20
sheets cut in 0.6s of work). Downstream, at the rates already on this file:
embed-image + embed-naflex 2 x 192k / 61.5 img/s = **1.7h**, florence2 +
wd-tagger at ~55 img/s **~2h**, `attrs` at the pipeline's observed 137 rows/min
**23.4h** - which is +43% on the current 54h `attrs` backlog and the whole of
the cost. `caption-joycaption` inherits 192k more of an 844k backlog it has not
started (9 of the 6,807 existing lpc cells have one). **~27h of card, ~87% of it
`attrs`.** One thing that could cut it and is not yet known: `attrs` runs once
per variant family, and four views of one character may cluster into one family.

Repro:

```bash
env -u PYTHONPATH .venv/bin/python -m pad split --redo \
  --where "source='hf:lpc-4view' AND coalesce(sheet,-9) <> 4"
```

## 14ay. The "corrupted download" was reddit's preview, and the axis that finds the real thing is channel independence (2026-09-08)

Three outliers (538150, 487193, 639583, later 618033) looked like ingest damage:
heavy RGB speckle over the drawing, against a clean image on the reddit page.
Ingest is not involved. `seen.url` is the original `i.redd.it/<id>.png` in every
case, a fresh download of 487193 is **byte-identical to the stored sha256**, and
`derived/<id>.png` is `maxdiff == 0` against the original. What the reddit page
serves is `preview.redd.it`: downscaled *and* lossily re-encoded. Simulating
only that on our own file - 1920 -> 1080 Lanczos, then WebP q80 - takes the same
dark patch from median-abs-residual **12 to 5 to 3**, and the second step is the
one that matters. Random per-channel noise is the first thing a lossy codec
discards, so the clean-looking version is strictly the lossier one.

**The noise axis.** `outliers.measure` now records `noise`: the median distance
from a pixel to its own 3x3 median. Pixel art is flat between its edges, so this
is **0 at the corpus p95 and 1 at the p99** (300 random images, max 5) while the
four read 18, 12, 8, 3. Nine 192x192 windows and not the frame: **7.7ms an image
against 120**, 1.8 CPU-hours corpus-wide against 28, and one centre window is not
enough - 618033 is two Steam capsules side by side and its centre lands on the
clean seam (1 against 7 over the frame). The 40 most-dithered images in the
corpus (`stats.dither > 0.79`) all read **noise = 0**, so ordered dither is not a
false positive: it is two colours, and the 3x3 median lands on one of them.

**`clean.detect_scale` is blinded by it.** 487193 is a 128x128 drawing upscaled
15x, and `detect_scale` returns **1** at every safe tolerance (1 at tol<=16, then
64 at tol=32 - the knob has no working setting). An FFT of the per-column edge
energy finds the grid at **period 14.99, SNR 246 and 287** on the two axes,
because white noise is flat in frequency and a grid is a spike.

**The repair gate is not "the noise number went down".** Block-median at the true
grid restores 487193 exactly - and the result still measures noise 8, because the
artist's horizontal scanlines are real content that alternates row to row. What
separates a repair from a failure is what separated the grain from the drawing in
the first place: the grain is independent per channel (R-G correlation of the
residual **0.002**, lag-1 -0.15) and every real structure is not (0.38 to 1.0
over random corpus images, 0.565 for the restored 487193). Down the ladder that
correlation climbs monotonically as the grain is averaged away - 487193 reads
0.00, 0.04, 0.18, 0.22, 0.53 - while the residual *size* lies: 618033 at box /2
measures 1, which looks repaired and is entirely grain (rg +0.05).

So `probes/denoise.py` gates both ends on that correlation. Below 0.15 raw the
image is carrying injected grain and is ours; above it the high-frequency content
is the artist's and it is left alone - which is what correctly spares 538150, a
deliberate CRT filter that reads **0.48**. Above 0.50 on a candidate the grain is
out. Results: 487193 -> **grid 15, 128x128, exact and at the artist's own
resolution**; 639583 -> box /6, 320x399; 618033 -> box /6, 634x360; 538150 ->
left alone.

**The census, over all 1,032,153 measured rows.** 3,535 images sit at noise>=2,
and **3,393 of them - 96% - decline as the artist's own structure**: CRT
filters, deliberate grain, film effects. Only **142 carry injected grain**, and
91 of those are repairable: **16 exactly, on a grid, at the resolution the
artist drew at**, 75 by a lossy box downscale that keeps a median of 11% of the
pixels, 35 that nothing on the ladder cleans, and 16 already below 64px. That is
0.009% of the corpus, and it reprices the repair: the axis was the result, not
the fix. Note the interim reading was **0.606% at 434,550 rows against 0.34%
at the end** - the backfill runs in ingest order and the slice is
source-clustered, so an interim prevalence off this pass is not a prevalence.

**A grid that is not square is the content's periodicity, not the pixel grid.**
The first census reported 28 exact restorations and **11 of them were wrong**:
3x42 on an 800x800, 60x32 and 36x3 on 1920-wide screenshots, 2x3, 6x5. They pass
the chroma gate for a reason that has nothing to do with being right - averaging
over *any* block kills white noise - so the gate cannot catch them and neither
can a reconstruction check: 487193 is a true 15x upscale and still refits at
error 10, because the artist's scanlines vary inside every block. The test is
the constraint that is true of pixel art and false of a sprite sheet's rows:
**the pixels are square**, so the two axis periods must agree before rounding.
With it the 28 become 16 and the 11 fall through to the box ladder (63 -> 75).
Caught in the census, before anything was written.

**The repair is declined, and nothing has been written to `clean_path`.** A
repair changes width, height, `n_colors` and `pixel_scale` and invalidates that
row's embeddings, stats and captions, so 91 rows - 0.009% - do not pay for the
cascade, and the 75 lossy ones would be trading a real image for a judgement
call. The images stay as they are on the reading that they are not damage in any
sense that costs us: a grain overlay is a training augmentation that arrived
pre-applied, and as something to look at it is a style. What this work produced
is the axis, not the fix - `stats.noise` names the 3,393 images whose
high-frequency content **is** the artist's, which were previously scoring in the
outlier view on `n_colors` and `entropy` and were indistinguishable there from an
ordinary painting. `probes/denoise.py` stays as the evidence and as the method if
a larger class of these ever arrives.

## 14bd. The cleaner was destroying one image in five, and the rule that did it was a quantile over the canvas (2026-09-08)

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

## 14be. `notpix` is nearly blind to what the hand-rejects actually are, and the neighbour ranking cannot be read until the cleaner's damage is out of the vectors (2026-09-08)

486 `manual_review` rejects, embedded from their own files on the E-cores with
the pipeline up (~25 minutes for 486, because a dozen of them are 100-150 Mpx
originals and `caption.prepare` decodes before it caps). `ingest.retire` drops
a rejected image's vectors and must, so this is the only way to have them.

**What they are.** The 195 rejected within one hour today are one visual class:
fractal noise, glitch dumps, per-pixel colour mush, dithered gradients with no
subject. Nothing in `features.reject` can see it - that rule fires only on
`sha256` placeholders, `< 16px`, fully transparent and one-colour images, all
of which are "no content at all" by construction.

**`notpix` is not the instrument for it either.** Scored from the same vectors
against 8,000 kept images the cleaner never touched, the column separates these
rejects at **AUC 0.6594**; against the 50,000 stored `stats.notpix` scores that
survive the repair it is **0.7326** (0.6693 when first measured, against a
sample that still contained the damaged rows - the number will move again when
the GPU re-scores the 222,804). The same column scores 0.92-0.95 on
photographs, 3D screenshots and digital paintings (§ 4e). At the queue's own
cutoff of 0.000 it flags **18.9% of the rejects against 7.6% of the corpus** - a
factor of two and a half, not a filter; at `FLOOR`, 0.8% against 0.51%. The
prompt list enumerates fifteen kinds of negative and none of them is "noise",
which is what an open-set list looks like when the set it missed shows up.

**Teaching it the class is worth 0.04 and is not worth doing.** Seven candidate
phrases - "random colourful noise", "a fractal", "an abstract texture", "glitch
art", "a dense field of coloured dots with no subject", "a colourful gradient
with no subject", "a photograph of a knitted or woven fabric" - added
individually move AUC from 0.6594 to between 0.6600 and 0.6824; all seven
together reach **0.7007**, and take the fraction of the corpus above 0.000 from
13.84% to 14.36% with them. That is not enough to be worth invalidating 1.03M
stored scores and the operating point entry 13 is collecting labels against.
Ruled out, with the bound.

**And a third of what this "class" is, is our own bug.** Of the 200 most
recently hand-rejected images, **137 were shown to the reviewer as the old
cleaner's output rather than as themselves** (old grid k > new k). It is visible
in the axes: the 200 are *low* on entropy (p50 1.00 against the corpus 2.55),
colourfulness and saturation and high on `dom_share` (AUC 0.7878, the only axis
above 0.65) - the profile of a near-empty canvas, not of the colourful noise the
newest ones plainly are. `pad restore --reason manual_review` puts all 486 back
to be judged on the repaired files; nothing here decides that for the reviewer.

**The neighbour ranking is built and cannot be evaluated yet.** `pad
reject-like` scores every kept image by cosine to the nearest rejected one.
Two things came out of the first run. The cosine does not transfer: the corpus
sits at p50 **0.827**, p99 0.966 against these 486, so a 0.85 "cutoff" names
403,376 images and 0.95 names 47,030 - the command therefore keeps a **count**
of the ranking, not a threshold. And the top of the ranking is not the class at
all: the first two dozen are `true_colors = 1` rows - **10,177 images in the
corpus are a single colour after cleaning, and every one of them had more than
one colour at ingest** (§ 14bd). They are blank, their vectors are
interchangeable, and one blank reject pulls all of them to cos 0.9998. Reading
this ranking before entry 34's repair and the re-embed behind it would be
reading the cleaning bug.

The measurement to make afterwards is entry 35's: precision of the first 100
candidates, which is also the number entry 13 never got for `notpix`.

`probes/reject_class.py` (`--notpix`, `--prompts`, `--axes`, `--damaged`).

## 14bf. The repair ran, and the captions of the destroyed images were retired with it (2026-09-08)

The pass § 14bd prescribed, run on the E-cores with the pipeline stopped for a
`finetune --image` run holding the card. `pad clean --redo` over
`was_lossy=0 AND width/native_w > pixel_scale`: **204,322 rows, all rewritten,
0 failed, ~50 minutes** (8 workers, `taskset -c 8-19`). The lossy half
(`was_lossy=1 AND native_w < width`): **41,323 rows, 0 failed, ~1h50m** - those
are 2000-6000px JPEGs, ~6 rows/s against the lossless half's ~68.

**The two yardsticks the entry named, both met.** Lossless rows whose stored
grid is coarser than the exact detector: **206,508 -> 0**. Images that are a
single colour after cleaning: **10,177 -> 8**.

**What actually changed, exactly.** The 04:38 nightly backup is a pre-repair
copy of the same corpus, so the changed set is a join and not an estimate:
`i.native_w <> o.native_w OR i.native_h <> o.native_h` names **222,804
images**: the 204,322 lossless, the 2,186-row timing sample, and **14,590 of
the 41,323 lossy rows** - the other 26,733 lossy rows came back with the grid
they already had. That set - not "every row the pass touched" - is what the
rest of the repair is keyed on, and on the lossy half it is a third of it.

**518,374 captions were written from pixels that no longer exist, and they are
now out of the table** (`pad retire-captions --ids <file> --apply`, run twice -
once after each half): wd-tagger 222,804, florence2 222,804, merged 36,229,
qwen3-vl 36,299, neighbours 194, joycaption 44. They are moved, not deleted -
`<store>/retired-captions-20260908-1356.db`, a plain sqlite file that
`ATTACH ... ; INSERT OR IGNORE INTO captions SELECT * FROM bak.captions;` puts
back. Two models are exempt and stayed: **`gt-%`** (43 rows), hand-typed in
/label - the same exemption `ingest.retire` makes and for the same reason - and
**`dataset`** (1 row), the text the source shipped with the image, which
describes the artwork rather than our derived PNG and which no stage will ever
write again. Their pending sets are queries over `captions`, so the captioners
simply see 222,804 images with work to do.

**What is still stale on those rows, in numbers** (measured on the 208,214
known after the first half). `attrs` had reached only **48** of them, so the facet columns are almost untouched. **167,888** are in a
variant family and their `pix_sha`/`shape_sha` are now NULL (clean.run drops
them), so `pad variants` + `pad variants --group` re-signs and re-groups.
**All 208,214** carry a `sheet` score computed from the damaged pixels, of
which 1,670 say "sheet" - that one is deliberately *not* reset here, because
`groups.run` cuts cells into new rows and re-running it on an already-cut sheet
is not idempotent. It is a separate question with a real risk attached.

## 14bo. `images.sheet` is stale on all three of its values, and the group entry 38 called free is the one that costs 184,000 rows (2026-09-09)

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

## 14bp. The census confirms the sample to within a point, and the subtraction is booked: 483 sheets, 7,528 cells retired (2026-09-09)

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

## 14bq. Entry 38's gate has an instrument: `/cuts` asks the precision question one image at a time (2026-09-09)

§ 14bp left the entry gated on a number nothing could produce: the *precision*
of the 11,827 flips to `sheet`. `/cuts` is that instrument. It is a queue over
the census csv (`probes/sheet_dry.py` now writes it into the store beside
`prerepair.db`, because a judging queue that lives in `scratchpad/` is one `rm
-rf` from an empty page), one image per card, with the proposed cut drawn where
the detector found it by `groups.overlay` - a strip of frames and a banner are
the same picture until the gutters are drawn on them.

**No new DDL.** The answers go into `attributes` under `sheet_cut`, which is
already the human answer key and is counted everywhere `WHERE attr IN
(facets.ASKED)`, so a foreign attr changes no other deck. A migration here
would have been minutes of exclusive lock over 1.03M rows to store 100 answers.

The page reports, per group, precision with its **exact binomial lower bound**
and then the number the decision is actually made on: **(1 - bound) x the group
size**, how many artworks a booked pass would cut into cells if the true rate is
as bad as the sample still allows. `unclear` is recorded and excluded from the
denominator - it is the reviewer saying the question was not answerable, and
counting it either way answers for them.

What the queue already says without a single answer in it, from the census:

| flips from | rows | raw cells | weak lattices |
|---|---:|---:|---:|
| `suspected` | 2,401 | 78,878 | 31 (1.3%) |
| `not a sheet` | 9,426 | 189,037 | 3,222 (34.2%) |

267,915 cells against the ~264,000 estimated from the sample, and the weak
share confirms the sampled 5/448 and 53/147 on the full set. The two groups are
different questions and the cheap one is visibly the suspects.

## 14br. The gate is answered: 261 hand-judged cuts, zero artworks, and the weak lattices are 62/62 (2026-09-09)

Entry 38's yardstick, asked in `/cuts` (§ 14bq) and read off `attributes.sheet_cut`:

| flips from | judged | this is the cut | wrong lattice | an artwork | precision | 95% lower | rows wrong | artworks cut |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `suspected` | 54 | 53 | 1 | 0 | 0.981 | 0.901 | <= 237 of 2,401 | **<= 159** |
| `not a sheet` | 207 | 207 | 0 | 0 | 1.000 | 0.982 | <= 166 of 9,426 | **<= 166** |
| pooled | 261 | 260 | 1 | 0 | 0.996 | 0.986 | | **<= 166 of 11,827** |

**Not one of the 261 was a drawing.** The single miss is #2122786 - really a
sheet, proposed 6x13, cells holding more than one sprite - which the fourth
answer exists to separate, because junk cells are a re-cut and a drawing cut
into 78 pieces is not.

The stratification is the part worth quoting. Entry 38 named the risk as the
`_weak` lattices - 1xN strips and 2x2s that pass on a 0.02 `sheetness` margin
rather than on geometry, 34.2% of the negatives group - and the hash-ordered
queue drew 62 of them (60 negatives, 2 suspects) at a rate matching the
population's. **All 62 were sheets.** The embedding veto is doing the job the
detector's design assigns it, and the weak share is not a reason to hold the
negatives back.

So the trade the module is built on - a missed sheet is recoverable, an artwork
cut into 30 strips is garbage forever - is priced at **at most 166 artworks in
11,827 rows, and the point estimate is zero**. What remains against booking is
not precision: it is that 267,915 cells re-pend `embed-image`, both captioners,
the merge and `attrs`, on a backlog already 41h deep on `attrs` alone.

The 261 answers do not expire with the entry. They are the first human answer
key for sheet detection itself, on rows the detector's own uncertainty
selected, and any change to `_grid`, `_weak` or `SHEETNESS_MIN` can be scored
against them for free.

**Booked the same day.** `pad split --redo` over the 11,827 ids: **11,826 cut
into 150,664 sprites**, 0 left suspect, one row the recomputed verdict no
longer calls a sheet. The census' 267,915 was the raw lattice count and
`split()` drops the blank and repeated cells, so **the real yield is 56% of
it** - the number to use for the next estimate. Corpus 1,029,566 -> 1,180,230
(+14.6%, not the +26% the entry priced), cells 523,585 -> 674,249. Six minutes
of one core with the pipeline stopped; reversible by `pad restore`.

## 14bs. The re-grid queue is an instrument, and scoping it right took it from 5,842 rows to 388 (2026-09-09)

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

## 14bw. 15,623 cells were cut from pixels that no longer exist, and the grid queue only covers a third of the sheets they sit under (2026-09-09)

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

## 14bx. The re-cut is done: 1,328 sheets, 15,623 stale cells retired, 18,970 cut from the repaired pixels (2026-09-10)

The pass § 14bw asked for, run over the union of both problems rather than
either alone — every sheet with a stale cell (1,318) plus every row of the
re-grid queue (388), which overlap to **1,328**. Deliberately over-inclusive:
the 331 re-grid rows nobody had judged are in, and so are the 4 judged **keep**
— all four are stale in the pixels, so the lattice verdict does not spare them.

`pad split --redo` over that list, pipeline stopped, 4 minutes:

```
1328 examined, 1327 sheets cut into 18970 sprites, 1 suspected sheets left whole
```

| | |
|---|---|
| cells before | 15,623 |
| cells after | 18,970 |
| corpus | 1,180,230 → 1,183,577 |
| stale cells remaining (`probes/cells_stale.py`) | **0** of 598,659 |

The new cells carry **new ids** (2,598,754–2,617,723) and are empty: 0 captions,
0 vectors, 0 cleaned. That is the point of doing it through `--redo` rather
than overwriting the cell files in place — the old captions and vectors were
answers about blurred, unrecognisable pictures, and re-using the row would have
kept them. The 15,623 old rows are out of `images` and in `rejects` under
`unsplit: parent is not a sheet`, files intact, `pad restore` away.

**The hand-judged lattice bound, at the point the pass was run:** 57 answers,
**53 recut / 4 keep** = 0.930, exact 95% lower bound **0.830**. The ~40% waste
§ 14br predicted from `dims()`' dropped-blank floor did not appear — the floor
exists, but it is not what drives this queue, and re-cutting all 388 was the
right call even priced on the lattice alone.

One wrinkle worth knowing: `rejects.path` is the primary key and these paths
had been retired once before (the 2026-09-09 `--redo`), so a re-retired cell
keeps its **first** `at` and meta. Counting "what did this pass retire" off
`rejects.at` gives 33, not 15,623; count it off `images` instead.

## 14cf. The reject-like ranking on repaired vectors: 40 of its top 100 are byte-identical copies of a manual reject (2026-09-11)

TODO entry 35's re-run, which § 14be had deferred until the cleaner's damage
was out of the vectors. `pad reject-like` embedded the 501 `manual_review`
rejects on cores 8-19 with `PAD_DEVICE=cpu` and scored all 1,214,141 kept
vectors against them, with the pipeline up: **10.5 minutes** end to end
(13:46:56 -> 13:57:28). Each candidate row now names the reject it sits
closest to (`image_probes.value`), which is what the new deck shows beside it.

| top 5,000 by cosine to the nearest reject | |
|---|---|
| lowest cosine kept | 0.9770 |
| at or above 0.99 | 535 |
| at 1.0000 | 57 |

The head is not the blanks any more. § 14be's first run had `true_colors = 1`
rows as its top two dozen; in today's top 100, **7** have two colours or
fewer. What the head is instead:

| top 100 | |
|---|---|
| same `sha256` as the reject beside them | **40** |
| distinct rejects they sit next to | 39 |
| sources | `hf:opengameart`, `reddit:PixelArt`, `itch` |

**40 byte-identical copies of files a person rejected are still in the
corpus.** A manual reject retires one row; nothing here looked for the same
bytes under another path. Whether it should is a policy question - the
reject button is a judgement about an image, and these are the same image -
and is not answered here. The precision of the rest of the ranking is the
entry's yardstick and needs a person: `/label?q=rejectlike` walks it closest
first, records keep and reject alike, and prints the rejected fraction of the
top 25, 50 and 100 with exact intervals.

## 14ck. A person rejected 91 of the reject-like top 100 [0.836, 0.958] (2026-09-11)

TODO entry 35's yardstick, read off the answers in `/label?q=rejectlike` with
`notpix.reject_precision`:

| top k | answered | rejected | precision [exact 95%] |
|---|---|---|---|
| 25 | 25 | 21 | 0.84 [0.639, 0.955] |
| 50 | 50 | 43 | 0.86 [0.733, 0.942] |
| 100 | 100 | 91 | **0.91 [0.836, 0.958]** |

**Forty of those hundred were byte copies of the reject beside them** (§ 14cf),
and a reject now takes a file's byte copies anyway (§ 14cj). If all forty are
among the 91 rejected, what the ranking adds is 51 of 60, 0.850 [0.734, 0.929].
The three depths' intervals overlap, so this is no trend with depth. Nothing is
retired automatically, and where precision falls off below rank 100 is
unmeasured: those are simply the next cards in the same deck.

## 14cl. No single signal reaches the reject bar; a logistic ranks better than any one axis, held out (2026-09-11)

TODO entry 43's pilot: 138 `reject_suspect` cards, every one answered, 65
rejected. Figures are reject share [exact 95%] per pilot stratum, so they are
depth-band reads of the deck and not a rule's precision:

| stratum | rejected | [exact 95%] |
|---|---|---|
| cos to nearest frozen reject, top 30,000 | 21/23 | [0.720, 0.989] |
| `dom_share` high | 10/12 | [0.516, 0.979] |
| `luma_range` low | 7/9 | |
| `brightness` low / high | 4/6, 3/9 | |
| `emb_iso`, `cast_rg` high, `aspect` high | 1/6 each | |
| `n_colors` high | 0/6 | [0.000, 0.459] |
| random over the corpus | 3/20 | [0.032, 0.379] |

**Cosine alone is dead, and the pilot would not have said so.** The
`/label?q=rejectlike` answers (entry 35's deck, 523 answered, never overlapping
this one) sit where the pilot's cos band is thinnest, and read by the cosine
that deck was ranked on:

| cos >= | answered | reject share | [exact 95%] |
|---|---|---|---|
| 0.99 | 481 | 0.715 | [0.673, 0.755] |
| 0.995 | 250 | 0.836 | [0.784, 0.880] |
| 0.998 | 168 | 0.905 | [0.850, 0.945] |
| 0.9995 | 143 | 0.937 | [0.884, 0.971] |

The ranking's cosine is the frozen references' within 0.0001 at p10/p50/p90 on
its 127 surviving keeps, so the bands transfer. Even the near-identical top
misses the bar: 0.937's upper end is 0.971, and a certify cohort needs its
lower end at 0.95.

**Single colour is not junk by itself.** Raw `dom_share` = 1.0 is 14/17
[0.566, 0.962]; all three keeps are 832x1344 OpenGameArt butterfly sheets drawn
in one colour on transparency (`foremansfairywings`), and 1,423 of the 1,676
such images in `stats` are OpenGameArt.

**Held out, a logistic over 21 z-scores plus cosine beats the best single
axis**, both fitted inside each training fold, 50 x 5-fold out-of-fold
(`probes/suspects_fit.py`): AUC 0.870 [p5 0.847, p95 0.888] against 0.828, a
gain of +0.042 [+0.019, +0.060]; precision over the top 30 of the deck 0.924
[0.867, 0.967] against 0.900. The best axis was cosine in all 250 folds. The
largest standardised coefficients are cos +1.89, `area` -1.58, `dom_share`
+1.19, `n_colors` +1.18, `entropy` -0.92, `emb_iso` +0.83. A logistic cannot
be trained on the rejectlike deck as well: its rejects were retired with their
`stats` rows and its keeps were not, so "has features" would predict "kept".

**Fire sets, before any certify cohort is spent** (`--corpus`, 1,413,957 images
in the rule population). The logistic is refitted on all 138 cards; "rl keeps"
counts the rejectlike deck's 127 surviving keeps it fires on, which is a floor
on false positives and not a precision; the deck column uses the out-of-fold
mean score, so no card is scored by a fit that saw it:

| rule | fires | rl keeps | deck cards above, rejected |
|---|---|---|---|
| logistic >= 0.5 | 565,489 | 73 | 71, 55 |
| logistic >= 0.8 | 112,052 | 26 | 34, 32 |
| logistic >= 0.9 | 38,135 | 9 | 18, 18 |
| logistic >= 0.95 | 14,536 | 8 | 14, 14 |
| logistic >= 0.99 | 312 | 2 | 2, 2 |

18/18 is [0.815, 1.000] and lives on tail strata, so it says the threshold is
worth a certify cohort, not that it passes one. Raw `dom_share` = 1 fires on
1,673 in the same population, one of them a known keep.

## 14cm. Five rounds: the rule reads 99% and still cannot pass, and a third of the corpus is rejectable (2026-09-12)

The loop of § 14cl, run by a person through five decks (698 answered cards).
Each `v<N>:top` row is 100 cards drawn uniformly from where that round's frozen
model fires, none of which its fit had seen - the rule's own precision:

| round | fitted on | held-out AUC | threshold | top band | two-sided lb | one-sided lb |
|---|---|---|---|---|---|---|
| v1 | 134 | 0.853 | 0.9690 | 96/100 | 0.9007 | 0.9108 |
| v2 | 274 | 0.9032 | 0.9675 | **99/100** | 0.9455 | 0.9534 |
| v3 | 414 | 0.9271 | 0.9786 | 98/100 | 0.9296 | 0.9384 |
| v4 | 554 | 0.9493 | 0.9807 | **99/100** | 0.9455 | 0.9534 |
| v5 | 694 | 0.9358 | 0.9813 | **99/100** | 0.9455 | 0.9534 |
| v6 | 978 | 0.9346 | 0.9850 | **149/150** | **0.9634** | 0.9704 |
| v7 | 1,168 | 0.948 | 0.9861 | 150 cards, open | | |

**v6 is the first rule to clear a first look**, at the 150-card band that made
it possible; its second, independent 150 cards (`certify:v6`, fire set 5,365)
are open. Nothing retires on one look.

**The ruler is a person pressing a key, and they put their slip rate at one or
two per 150 cards.** Symmetric slips pull any measured rate toward 0.5, so they
*understate* a precision above it: at 1% the 149/150 band is really 0.9729 and
not 0.9634, and one slip in 150 is the single most likely outcome of a perfect
rule at that rate (a clean 150 has probability 0.22). The bound is therefore
read as it stands - the person's call on 2026-09-12, and the conservative one.
What it does not cover is a *lopsided* hand (reject easier to hit than keep),
which would inflate the reading instead; measuring that needs repeat cards
planted in a deck under a second verdict model, and was declined as not worth
the cards.

**Nothing has passed, and 100 cards cannot pass at the precision they read.**
The bar is the two-sided lower bound (as `dupes.low` reads one): 72/72 clean,
109/110 with one miss, 140/142 with two. 99/100 is 0.9455. The cohort is now
150 - one miss is 0.9634 there, two are 0.9527 - and no `certify:` cohort has
ever been drawn, because the gate that draws one has never been met.

**The deck's own random cards say the corpus is a third junk.** Pooled over the
pilot and four rounds, 29/100 uniform-random images were rejected
[0.204, 0.389]: **287,000 to 549,000 images**, against a rule that fires on
5,000 at a time. Per round 3, 9, 2, 6, 9 - no trend to read.

**Where the rejects come from is a stronger signal than any pixel statistic**
(`probes/suspects_groups.py`; a group is `meta.url`, the OpenGameArt
submission, else `meta.sub`, else the source). Read on the random bands only,
which are uniform over the population:

| group | random | [exact 95%] | live images |
|---|---|---|---|
| `hf:lpc-4view` | 1/18 | [0.00, 0.27] | 250,725 |
| `lpc-expanded-sit-run-jump-more` | 6/14 | [0.18, 0.71] | 193,217 |
| r/PixelArt | 2/12 | [0.02, 0.48] | 257,370 |
| `hf:opengameart` (no submission url) | 7/11 | [0.31, 0.89] | 188,772 |
| `lpc-expanded-socks-shoes` | 3/5 | [0.15, 0.95] | 54,673 |

The source is too coarse to act on - `hf:opengameart` holds both the 47% group
and the packs the person keeps - and the submission is the unit that separates
them. The 138 pilot cards predate the snapshot's `path`, so they carry no group
and are counted apart, not folded into a baseline.

A group is a rule like any other: `pad suspects --certify group:<url>` draws a
uniform cohort from that submission's live images and reads it on the same
bound, which is the only unbiased per-group number a 20-card random band per
round will not reach on its own.

**The first group cohort says the pack is not junk as a pack.** 150 cards drawn
uniformly from `lpc-expanded-sit-run-jump-more`, 144 answered (6 images were
retired as byte copies of other rejects before their card was reached, which if
anything drags the rate down): **102/144 rejected, 0.708 [0.627, 0.781]**.
Nowhere near 0.95, and the random band's 6/14 was not misleading - it was the
same number with a wider interval. Retiring the submission would take about
56,000 images the person keeps, out of 193,052 live. So a submission is a
feature, not a rule: worth giving the model, not worth acting on alone.

## 14cn. The drawing, not the canvas: one derived feature is worth 2.15x the fire set at equal precision (2026-09-12)

The person, after eight rounds: "image size as well as contrast or anti
aliasing or blur might be features... i often see myself rejecting small and/or
blurred not clearly distinguishable objects."

Two thirds of that was already in the fit. **`area` was v8's strongest
non-cosine feature at -1.526**, so "I reject small things" was not a suggestion
but a description of what the model had already learned; **`contrast` was an
axis too, at +0.015** - marginally dead, and plausibly absorbed by `entropy`
(-0.768), `colorfulness` (-0.722) and `luma_range` (-0.491), which are not.

But `area` is the size of the **canvas**, and what the person means by a small
object is usually a small sprite on a big transparent sheet. That is
`alpha_ratio`, which sat at +0.086 - and a near-dead coefficient is what a
*wrong transform* looks like as much as absent information. `area` is
log-scaled and `alpha_ratio` is linear, so a linear model over the two cannot
represent their product: 0.99 -> 0.999 alpha is ten times less sprite and 0.009
of what the fit sees. `opaque_area = log10(max(width*height*(1-alpha_ratio), 1))`
is outside the span of the other twenty-one features.

Measured on the 1,485 answered cards, 20x 5-fold, paired on the fold seed
(`probes/suspects_features.py`; no pixel pass - the cards already snapshot
`area`, `alpha_ratio` and `n_colors` as raw values):

| features | held-out AUC | dAUC vs v8 | fires on unanswered, at the cut where held-out precision holds 0.99 |
|---|---|---|---|
| v8 (21) | 0.9414 +-0.0028 | - | 17,979 |
| + `opaque_area` | 0.9553 +-0.0033 | **+0.0139 [+0.0102, +0.0174]** | **38,642** |
| + `opaque_area` + `colors_per_px` | 0.9565 +-0.0032 | +0.0152 [+0.0114, +0.0187] | 40,392 |

**AUC is the wrong yardstick here and nearly hid the result.** The cards are 85%
reject and drawn from the top of the model's own fire set, so they saturate: the
recall-at-fixed-precision *on the cards* moved +0.001, which reads as nothing. The
number that matters is corpus reach - at the same held-out cut, the feature
more than doubles the images the rule fires on, 17,979 -> 38,642.

`colors_per_px = log(n_colors) - opaque_area`, the anti-aliasing proxy (many
colours for the size of the subject), buys 1,750 more images but costs 0.030
recall and muddies the reason, so it was not taken. One feature, not two.

Refitted on all 1,485 cards, **`opaque_area` lands at -3.028** - twice the
weight of anything else, displacing `area` entirely - and `alpha_ratio` moves to
-1.077, which is the pair spanning what neither could express alone. Held-out
AUC 0.9414 -> 0.9579.

**Two caveats that the number does not carry.** The 0.99 cut is calibrated on
cards drawn from the top of v8's own fire set, so it is *not* a corpus
precision: it is a fair comparison between two models under identical bias, and
the enlarged set's true precision is unmeasured until a cohort certifies it. And
**a 22-feature model is a different rule, which starts certification over** -
v6's two passes (149/150 then 126/127 fresh, lb 0.957) do not transfer to it.

Blur and anti-aliasing proper remain unmeasured, and are now behind a harder
gate: they would cost a 1.2M-image pass, and must beat `n_colors` (+0.723),
`edge_density` and `pixel_scale` *incrementally*, since all three already proxy
them.

## 14co. The loop reaches 0.83% of the rejectable corpus, and retiring deletes the way out (2026-09-12)

Taken after v9 retired 3,642 images, across every answer given to entry 43's
fourteen rounds. `probes/suspects_instrument.py` prints all four blocks.

Base rate, pooled over every round's 20-card uniform stratum: **101/280 =
0.3607 [0.3044, 0.4200]**, so **427,562-589,873 rejectable** of 1,404,498 live.
The five certified rules' remaining eligible set is **4,212 = 0.83%** of the
point estimate. "Remaining", not lifetime recall: those fire sets already had
their rejects harvested, and v10's frozen `fires` of 5,000 is 504 live today.

**1. The threshold is a size, not a score.** `next_round` sets
`t = s[order[TOP_FIRE - 1]]`, so a rule fires on exactly its top 5,000 whatever
its precision does. Precision by rank decade, pooled across rounds as `tally`
pools it:

| rank from | cards | precision | [exact 95%] |
|---|---|---|---|
| 0 | 200/200 | 1.000 | [0.9817, 1] |
| 1,000 | 208/208 | 1.000 | [0.9824, 1] |
| 3,000 | 229/229 | 1.000 | [0.9840, 1] |
| 10,000 | 240/240 | 1.000 | [0.9847, 1] |
| 30,000 | 235/240 | 0.979 | [0.9521, 0.9932] |
| 100,000 | 211/240 | 0.879 | [0.8311, 0.9176] |
| 300,000 | 72/240 | 0.300 | [0.2427, 0.3623] |

**This profile is a shape and must not be turned into an image count.** A bin's
size is a rank range in *one* round's ordering; its precision is pooled over
seven of them, and the top-30k Jaccard across v9/v10/v11 is only 0.774-0.858. So
`N_b` and `p_b` describe different populations and `sum(N_b * p_b)` bounds
nothing - the objection applies to any such conversion, not only to a cut. What
the shape does license: the 5,000 cap is far more conservative than the evidence
under it, and per-bin retirement, which `RANK_BINS` was built for, has never
been exercised.

**2. Below the top ~100k the ranking carries no detectable signal.** The bottom
bin is 0.300 [0.243, 0.362] against a base rate of 0.361 [0.304, 0.420]: the
intervals overlap heavily, so it is uninformative and **the data cannot
distinguish it from chance** - not "below chance". That bin holds 1,046,298
images, 78% of the corpus, and at base rate most of the rejectable mass with it.
The base rate itself has not moved over fourteen rounds: slope +0.0093/round
[-0.0064, +0.0251], p=0.267, which over the fourteen is [-0.09, +0.35]
absolute - a *weak* null. 3,642 retires produced no detectable change, exactly
as 0.83% predicts, and the probe cannot exclude real drift.

**3. The fit has never seen the corpus interior.** Of 5,487 labels, **90.6% are
positive**: top 1,763 (99.1%), rank bins 1,597 (87.4%), certify cohorts 1,549
(97.0%), mid 160 (98.8%), single-feature tails 138 (47.1%), and **280 unbiased
random (36.1%)**. Trained on the 4,826 biased and scored on those 280, the
22-scalar model reads **AUC 0.8719** - real signal, and the honest number.
`fit`'s own `auc_cv` of 0.975 is cross-validated on the 90.6%-positive sample
and answers a different question: how well it separates cards, not the corpus.

**4. Retiring deletes the vector and orphans the label.** `ingest.retire` calls
`embed.forget`, so 0 of v9's 3,642 rejects keep a vector. Of 5,110 labelled
cards, 4,595 are retired and vector-less, and the 488 that still have one are
**99.2% keeps** - about four positives in the whole trainable set, so an
embedding trained on this history is not a null result but an empty positive
class. The snapshot preserves `raw` and `z`, which is why `fit` still works: the
loop can refit its 22 scalars forever and can never upgrade to a richer
representation on anything already retired.

The label is cut from its file too. Snapshots and `verdicts` are keyed by
`image_id`; `rejects` is keyed by path and has no id column (its `meta` mentions
one in 53 of 648,262 rows); the snapshot holds `cos`, `near`, `p`, `raw`,
`stratum`, `z` and no locator. Only `images` joined the two and `retire` deletes
it - and `restore` calls `add()`, which assigns a **new** id, so it does not
rejoin them either. The files are all still on disk (200/200 sampled).
Rejoining therefore needs a fingerprint out of the snapshot's own `raw`, and
only the six fields `features.extract` computes from the file alone can serve.
Measured the one honest way, on the *live* cards where the truth is known:

| key | unique + correct, of 515 |
|---|---|
| `verdicts.at` against `rejects.at`, ±0.5s | 42.4% (2,636 of 4,580 orphans ambiguous; worse widening - 0.6% at ±2s) |
| `(area, n_colors)` | 82 |
| area, true_colors/n_colors, alpha_ratio, bytes_px, pixel_scale | **363 (70.5%)**, 1 wrong, 146 ambiguous, 5 no match |

So a temporal join is dead - a person retires many images a second - and the
six-field key is a *probabilistic* join needing a confirming check, not an
identity. `clean` rewrites `n_colors` after a card is drawn, so `true_colors`
matches it better (502/515 against 476/515) and both are tried.

**5. The same deletion blinded the drift check.** Live snapshots fell 1,003 ->
515, and snapshots firing today are 5 for v7 (drift-in upper bound 0.52, which
bounds nothing) and **0 for v10, v11, v12 and v13** - no bound at all. The v9
retire consumed the sample that gave `probes/suspects_drift.py` its power, and
`retire_fires` gates on `_certified` alone and never checked drift: that was a
hand-run pre-flight. Any further retire needs a sample with power first.

## 14cp. The snapshot already named the file, and the embedding does not yet beat the scalars (2026-09-12)

Entry 44 done, entry 45 measured and **not** passed. `probes/suspects_embed.py`
prints the comparison; `pad suspects --recover` did the repair.

**1. § 14co was wrong about the locator, and it was the expensive half.** That
section read the card snapshot as holding "`cos`, `near`, `p`, `raw`, `stratum`
and no locator", and priced rejoining an orphaned label to its file at a
six-field fingerprint: 70.5% unique, one wrong match in 515, 13 minutes of CPU.
The snapshot holds **`path`**. `_card` has always written it and `suspects.py`'s
own module docstring says why - "The path is what lets a future head re-embed a
rejected card's file" - and `rejects` is keyed by path. `near` is the *reference*
reject's path, which is what the reading confused it with. So the join is by
name: **4,742 of 4,829 orphans resolve**, with no wrong match available to make.
The fingerprint was never needed; `refind` stays in the probe as the record of
the wrong turn, its numbers not re-derived.

The residue of the *path* join is 87 and fully explained: **64** cards whose
snapshot has no path (`_card` writes `row and row["path"]`, so an image already
retired when the card was drawn stores `None`), and **23** whose path is not in
`rejects` because `restore` brought the file back under a new id - the same
severing entry 44 names, seen from the other side.

**All 87 recovered anyway, and that is the sharper form of the finding.** The
recovery keys on `derived/<id>.png`, which `clean` names by the id the label
already carries, so it needs no path at all: 4,829 of 4,829, with the path only
ever a fallback. The label was never as far from its file as § 14co made it -
first the snapshot named the file, and underneath that the *id* did.

**2. What the repair cost and returned.** `ingest.retire` now writes the vector
to `emb_retired` immediately before `embed.forget`, and `--recover` re-embedded
the backlog: **4,829 of 4,829, nothing failed to decode**, ~80s of card. It
embeds `derived/<id>.png`, not the original - **4,829 of 4,829 took that branch
and none took the original-file fallback**, because `retire` deletes rows and
never files. This matters more than it looks: `embed.run_images` stores
`COALESCE(clean_path, path)`, so every vector in `emb_image` is of the *cleaned*
file, and a positive class embedded from originals would have differed from its
negatives by the cleaner rather than by what a person judged - a confound an AUC
cannot tell from signal. Counted rather than assumed, because assuming it is how
it would have got through.

The width is checked the same way: `emb_retired` holds one distinct
`length(embedding)`, **4608** = 1152 float32, identical to `emb_image`. A plain
BLOB column has no `FLOAT[1152]` to reject a mismatch the way a vec0 table
would, so a wrong-width or wrong-model vector would train and score without
complaint.

| labelled cards with a vector | reject | keep |
|---|---|---|
| before | 4 | 484 |
| after | 4,584 | 499 |

`emb_retired` is a plain table, not `emb_image` and not vec0: 0 of its rows are
live images and 0 overlap `emb_image`, so `dupes.vectors()`, `outliers.isolation`,
`dupes.veto`/`rescore`/`semantic`, `finetune` and browse's `/similar` all still
load exactly the live corpus. Pinned by `test_retire_keeps_the_vector_it_forgets`
on a fresh store - the live corpus carries 251 `emb_image` rows with no image,
one batched embed pass that raced a retirement, which predates this and is not
its.

**3. Entry 45's yardstick, and it does not clear.** Both models trained on the
biased strata and read on the unbiased random stratum alone, paired on the
identical 5,079 cards, held out **272** random (98 reject / 174 keep). `C` chosen
by CV on the training portion only, never touching the held-out cards:

| instrument | held-out AUC | C |
|---|---|---|
| 1152-d embedding | **0.8984** | 0.001 |
| 22 scalars + cos | **0.8791** | 1.0 |
| difference | **+0.0193** | |

Paired bootstrap 95% CI on the difference - one resample of the cards per
iteration with both models read on it, so their correlation is kept rather than
assumed away - is **[-0.0109, +0.0512]**. It straddles zero. Per CLAUDE.md this
is not "no difference": **this sample cannot resolve an effect smaller than
±0.0512 AUC**, and the difference observed is +0.0193, well inside it. The
scalars read 0.8791 here against § 14co's 0.8719 because the paired card set
differs - 272 held out rather than 280, and the keep-mask now admits recovered
cards.

**The binding constraint is the size of the random stratum, not the model.** The
interval's half-width is ±0.031 at n=272; resolving +0.0193 needs it under
~0.019, which is n≈**700** - about 450 more uniform cards. That is the same draw
entry 43 prices at ~3,000 for pinning the base rate, so it is a fraction of an
already-wanted sample and not a new cost. Until then the embedding is **not**
promoted: it is not worse, and the data cannot say it is better.

Nothing was retired for this. A better ranking changes what is worth asking
about, never the bar, which stays two looks at lb >= 0.95.

### 14cq. The vector beats the scalars, the two together beat the vector, and cutting the near-duplicates widens the gap rather than closing it

§ 14cp measured entry 45's yardstick at n=272, got an interval that straddled
zero, and named the remedy: half-width ±0.031, resolving +0.0193 needs n≈**700**.
450 uniform cards were dealt in one draw and hand-labelled. The prediction held.

Same form as § 14cp - every arm trains on the biased strata only, is read on the
unbiased random stratum alone, and is paired on identical cards, so no arm is
scored on what it fitted. 6,062 cards paired, **754** held out (329 reject / 425
keep). `C` by CV on the training portion, never touching the held-out cards.

| instrument | width | held-out AUC | C |
|---|---|---|---|
| 22 scalars + cos | 22 | 0.9198 | 1.0 |
| 1152-d embedding | 1,152 | 0.9430 | 0.001 |
| both, concatenated | 1,174 | **0.9441** | 0.001 |

Paired bootstrap, 2,000 resamples, all three arms read on the same resample:

| difference | point | 95% CI | |
|---|---|---|---|
| embedding − scalars | **+0.0232** | [+0.0078, +0.0390] | excludes zero |
| both − scalars | **+0.0243** | [+0.0090, +0.0397] | excludes zero |
| both − embedding | **+0.0011** | [+0.0001, +0.0021] | excludes zero |

**1. Entry 45's yardstick clears.** The stored vector ranks rejects better than
the 22 hand scalars on a uniformly drawn sample, +0.0232 with an interval clear
of zero. It is only askable because entry 44 stopped `retire` deleting the
positive class.

**2. The winner is both, not the vector.** +0.0011 over the embedding alone is
small but its interval excludes zero, so the scalars are **not** redundant: they
carry something 1,152 semantic dimensions do not, which is what § 14cn already
showed when `opaque_area` was worth 2.15x the fire set at equal precision. The
cheap reading - "the embedding wins, drop the scalars" - is the wrong one, and
the scalars are already computed and already in the snapshot. Note this margin
is held down by the form: one shared `C` lands at the vector's 0.001, 1000x the
scalars' own, so 22 columns are penalised at the strength 1,152 demand. A
per-block penalty can only raise +0.0011, not lower it.

> **Superseded by § 14cr.** At n=803 this margin reads +0.0010 [−0.0000,
> +0.0020] and straddles zero. The point estimate barely moved; the interval was
> always sitting on zero. "The scalars are not redundant" is **not** supported -
> the margin is simply unresolvable at this n. The rest of this § stands, and
> keeping both feature sets is still right for reasons that do not rest on it.

**3. Variant leakage was flattering the scalars, not the vector.** A copy,
recolour or frame sits at p50 cosine 0.98980 from its sibling (§ 13) and the
corpus holds 96,084 live suspects, so a held-out card whose variant was trained
on is nearly free for a vector arm - the shape of the trap that took wd from
0.8546 pooled to 0.3382 non-circular. Cutting the held-out set by its nearest
training-card cosine:

| cut | n | 22 scalars | embedding | both | gap |
|---|---|---|---|---|---|
| none | 754 | 0.9198 | 0.9430 | 0.9441 | +0.0232 |
| < 0.99 | 740 | 0.9191 | 0.9425 | 0.9436 | +0.0234 |
| < 0.98 | 698 | 0.9181 | 0.9386 | 0.9399 | +0.0205 |
| < 0.95 | 463 | **0.8728** | **0.9168** | 0.9191 | **+0.0440** |

The gap does not collapse, it nearly doubles: the scalars lose 0.047 when their
near-duplicates are removed and the vector loses 0.026. Nearest-neighbour cosine
over the held-out set is p50 **0.9364**, so most cards were never near-duplicates
of anything trained on. The subset is a robustness check and not the headline -
cutting on "no similar training card" removes dense regions of the corpus, which
is its own selection, and no interval was computed on it.

**4. Cross-section AUCs are not comparable; only the paired differences are.**
The scalar arm reads 0.9198 here against § 14cp's 0.8791 and § 14co's 0.8719.
Nothing about the scalars changed: the training set grew 5,079 -> 6,062 cards
and the held-out sample is a different, larger, easier-mixed 754. Compare the
differences across sections, never the levels.

**5. A by-product: the unbiased reject rate is 329/754 = 43.6%.** Drawn over the
scored population rather than the raw corpus and pooled across versions whose
pools differ slightly, so not a corpus-wide constant - but the largest uniform
sample this loop has had, against the 280 § 14co priced the question on.

Nothing was retired for this and nothing is wired: the bar stays entry 43's two
looks at lb >= 0.95. Produced by `probes/suspects_embed.py`.

### 14cr. The combined rule holds at n=803, its margin over the vector alone does not, and the deck was spending half its cards where nothing was in doubt

Two more decks were labelled (v17 answered out, and the round before it), taking
the unbiased stratum from 754 to **803** and the training side to 6,361. Same
probe, same form, one larger sample.

| instrument | width | held-out AUC | C |
|---|---|---|---|
| 22 scalars + cos | 22 | 0.9217 | 1.0 |
| 1152-d embedding | 1,152 | 0.9433 | 0.001 |
| both, concatenated | 1,174 | **0.9443** | 0.001 |

| difference | point | 95% CI | |
|---|---|---|---|
| embedding − scalars | **+0.0216** | [+0.0074, +0.0360] | excludes zero |
| both − scalars | **+0.0227** | [+0.0088, +0.0365] | excludes zero |
| both − embedding | +0.0010 | [−0.0000, +0.0020] | **straddles zero, MDE ±0.0020** |

**1. § 14cq's finding 2 does not survive the larger sample.** It read +0.0011
[+0.0001, +0.0021] at n=754 and concluded the scalars are "not redundant". At
n=803 the point estimate is unmoved (+0.0010) and the interval straddles zero:
that bound was sitting on zero all along and which side it fell was resample
luck. The honest statement is that **this margin is not resolvable at this n** -
neither "the scalars add something" nor "the scalars are redundant" is supported.
§ 14cq's other findings stand; only that one is withdrawn.

The design does not change, for reasons that do not depend on the margin: the
concatenation is **>= the embedding alone at every leakage cut** (0.9443, 0.9470,
0.9443, 0.9220 below), the scalars are already computed and already in every
snapshot, and § 14cn measured `opaque_area` at 2.15x the fire set independently
of this probe. Keeping both costs 22 columns.

**2. The leakage check repeats.** Nearest training-card cosine over the held-out
set is p50 0.9389, max 1.0004 (float32 rounding on an exact duplicate):

| cut | n | 22 scalars | embedding | both |
|---|---|---|---|---|
| none | 803 | 0.9217 | 0.9433 | 0.9443 |
| < 0.99 | 782 | 0.9243 | 0.9458 | 0.9470 |
| < 0.98 | 725 | 0.9234 | 0.9430 | 0.9443 |
| < 0.95 | 483 | **0.8768** | 0.9191 | 0.9220 |

Same shape as § 14cq: cutting near-duplicates costs the scalars 0.045 and the
vector 0.024, so leakage was flattering the hand features, not the embedding.

**3. Half the deck's cards were going where the answer was never in doubt.** The
uniform stratum is the corpus in miniature, so a decile of it is a decile of the
corpus - the crossover can be located without scoring a single unlabelled image:

| band | corpus rank | min p | n | reject rate |
|---|---|---|---|---|
| 0-10% | 140,227 | 0.979 | 80 | 97.5% |
| 10-20% | 280,454 | 0.948 | 80 | 90.0% |
| 20-30% | 420,681 | 0.891 | 80 | 88.8% |
| 30-40% | 560,908 | 0.760 | 81 | 85.2% |
| **40-50%** | **701,136** | 0.389 | 80 | **56.2%** |
| **50-60%** | **841,363** | 0.153 | 80 | **12.5%** |
| 60-70% | 981,590 | 0.064 | 81 | 3.7% |
| 70-100% | 1,402,272 | 0.003 | 241 | 2.1% |

The answer is in doubt between corpus rank **560,000 and 840,000** and nowhere
else. `RANK_BINS` was cutting five of its seven bins above rank 100,000, and
every one of them came back 40/40 reject at v9 through v17 - 200 cards a round,
zero information, and precisely the "known likely rejects" a person does not need
to be shown again. Re-cut to `(0, 100_000, 300_000, 500_000, 700_000, 900_000,
None)`: one control bin at the top, the rest spanning the crossover. This changes
`tally`'s pooling keys, so the old bins stop accumulating and the new ones start
at n=0 - correct, since a bin is a question and these are different questions,
but the tally table will look like it regressed for a few rounds.

**4. 803 uniform cards cannot certify a cut, at any depth, and this is not a
close call.** The exact two-sided bound `tally` uses, over the same cards:

| top | cards | reject | precision | exact lb | corpus fires |
|---|---|---|---|---|---|
| 1% | 8 | 8 | 100.0% | 0.6306 | 14,022 |
| 5% | 40 | 40 | 100.0% | 0.9119 | 70,113 |
| 6% | 48 | 48 | 100.0% | **0.9260** | 84,136 |
| 10% | 80 | 78 | 97.5% | 0.9126 | 140,227 |
| 20% | 161 | 151 | 93.8% | 0.8887 | 280,454 |

Nothing reaches BAR = 0.95. Not because the ranking is weak - the top 5% is 40
for 40 - but because a uniform sample puts only 8 cards in the top 1%, and a
bound over 8 cards is wide however clean they are. So the two strata keep their
separate jobs: **the uniform stratum sizes the ranking, the fire-set draw
certifies the cut** (entry 43's `v<N>:top`), and the bigger uniform sample is not
a reason to collapse them.

**5. Recorded before the round runs, as a prediction.** Point-estimate precision
is 100% to the top 5% = **70,113 images**, against v17's fire set of 5,000. If
the combined rule's `v18:top` certifies at a materially deeper cut, that is the
yardstick in entry 45 met; if it does not, this prediction was wrong and says so.
§ 14cp made its n≈700 call the same way and was right.

**6. Coverage, and one number that bounds it.** 54 live images of 1,402,272 have
no `emb_image` row, so a vector rule can never fire on them: 0.004%, which is not
a constraint. They score -1 and are skipped rather than imputed.

The wiring: `fit` concatenates 22 scalars then 1,152 components and freezes
`vdim`; `score` slices on `len(names)` to find the seam; `score_all` folds the
scaler into the weights (`_linear`) so the corpus pass is one matvec per 20,000
rows and never materialises 1.4M x 1152 float32, which would be 6.4 GB;
`fire_mask` is the one place that knows a vector rule cannot be evaluated in a
single call, for `certify` and `_eligible` alike. A card's vector is fetched by
id from `emb_image`/`emb_retired`, never from its snapshot, because no snapshot
ever carried one. All 17 frozen scalar rules replay **bit-for-bit identical**
under the new slicing, asserted rather than assumed (`tests/test_suspects_vector.py`),
because those models decide what `retire_fires` acts on.

**7. The corpus pass is a query-shape problem, not a matmul.** v18's first run
scored 1,339,512 images at **862 rows/s - 34 minutes**, which is absurd for what
is one matvec per row. Measured on 20,000 live ids:

| fetch | time | rate |
|---|---|---|
| `vectors()`, `IN (...)` chunks, both tables | 23.20s | 862 rows/s |
| `IN (...)` chunks, `emb_image` only | 23.19s | 862 rows/s |
| range scan, the `dupes.vectors` form | **1.07s** | **18,620 rows/s** |

**21.6x, and none of it is the second table** - `emb_retired` costs 0.01s of
23.20s, so the guess that it was half the cost was wrong. It is entirely the
`IN (...)` form against a vec0 table, the same shape CLAUDE.md records at 0.57s
against 10.0s.

**But it is a property of the *ids*, not of the query**, and the first two
attempts at this fix both got the condition wrong. Those 20,000 ids were
consecutive. On 5,000 ids drawn with `ORDER BY random()` the range scan is
**39.1s against the IN form's 7.1s - 5.5x the wrong way**, because a scattered
`BETWEEN lo AND hi` spans the whole table and reads 1.4M rows to keep 5,000. So
a guard went in at `span < 4n` - and gave most of the win away, because corpus
chunks are not as dense as assumed. Live ids run to 3,106,442 for 1,402,218
images, and the early range is heavily retired:

| chunk of 20,000 sorted ids | span | range scan | `IN (...)` | |
|---|---|---|---|---|
| at 0 | 109,497 | 1.10s | 22.93s | **20.9x** |
| at 400,000 | 23,352 | 1.05s | 23.64s | **22.4x** |
| at 1,000,000 | 27,286 | 1.04s | 24.73s | **23.8x** |

The scan reads the span at ~100,000 rows/s; the IN form manages ~870 ids/s. So
the scan wins until the span is ~115x the chunk, and a `4n` cutoff was rejecting
chunk@0 at 109,497 while it was still 20.9x faster. The guard is now `span <
40n`, measured rather than guessed, and it still sends the scattered caller
(620x) to the IN form. v18 itself paid the full 34 minutes. Re-timed end to end
after the fix: **124.1s for 1,339,512 rows = 10,790 rows/s**, so the pass is two
minutes rather than 34. That is below the 18,620 rows/s fetch rate because the
pass also does the matvec and discards what the scan over-reads, which is the
right trade at 12.5x.

**8. The frozen threshold is not saturated, though it prints as if it were.**
v18 froze at `t = 0.9999999999637941`, which a `:.6f` print renders `1.000000` -
and a rule of `s >= 1.0` would be one that cannot order the set it fires on.
It is not that: only **310** of 1,339,512 rows reach exactly 1.0, ranks 5,000 and
5,001 differ in the 13th decimal (…637941 against …637801), and recomputing the
whole corpus after the round reproduces `s >= t` as exactly **5,000** images,
`fresh` included. The vector model is far sharper than the scalar one - 70,784
rows above 0.999999 - so the scores bunch near 1 without tying. The margin at the
cut is ~1.4e-14, which is float64 noise away from a tie: worth knowing if a
frozen rule is ever replayed under a different BLAS, though `certify` and
`_eligible` recompute on the machine that froze it.

Nothing was retired for this. The bar stays entry 43's two looks at lb >= 0.95.

### 14cs. v17 retired at lb 0.9700, v18 failed its real cut despite winning the proxy, v19 recovered by half the gap on cards alone, and the per-block penalty does not move either number

v17's second look came back **121/121 reject** (`certify:v17 fresh`, lb 0.9700), joining its
first look (149/149, lb 0.9755): both clear BAR. **Retired: 4,492 images**
(`reject_suspect:v17`), 0 excluded for a person's verdict or post-freeze
ingest. `pad restore --reason 'reject_suspect:v17'` undoes it.

**v18, the first combined round, failed its first look**: `v18:top` 120/150,
**lb 0.7269**. No second look was drawn - the gate failed closed, as designed.
This is the discriminating fact, and it was visible before a card was dealt:
each frozen model's own 5-fold CV AUC climbed steadily on scalars alone (v15
0.978, v16 0.979, v17 0.980) and dropped on both vector rounds (v18 0.956, v19
0.945). That number is measured on the *training* population (the biased
strata), not the uniform holdout - a different question from § 14cr's AUC, and
one that called the top-cut failure in advance.

**v19, ~500 more training cards later, recovered from lb 0.7269 to lb 0.8976**
(142/150) - still under BAR, but more than half the gap closed with no code
change. This is the discriminating data point: the combined model is
converging on the real test, not failing it outright.

**The refreshed proxy comparison (n=846, up from 803) still favours the
vector**, and by more cards than the CV-AUC drop would suggest:

| instrument | width | held-out AUC | C |
|---|---|---|---|
| 22 scalars + cos | 22 | 0.9313 | 10.0 |
| 1152-d embedding | 1,152 | 0.9471 | 0.001 |
| both, concatenated | 1,174 | 0.9477 | 0.001 |

| difference | point | 95% CI | |
|---|---|---|---|
| embedding − scalars | +0.0159 | [+0.0042, +0.0277] | excludes zero |
| both − scalars | +0.0165 | [+0.0050, +0.0280] | excludes zero |
| both − embedding | +0.0006 | [−0.0002, +0.0013] | straddles zero, MDE ±0.0013 |

Re-running the CUTS sweep on this larger uniform sample against the same three
arms reproduces finding 4 above: **no cut clears BAR at any depth**, best is
combined at top 5% (42/42, lb 0.9159) - still short. The uniform stratum
remains too small to certify a cut; it only ever sized the ranking.

**The reconciliation, not a contradiction:** the proxy AUC measures rank
quality averaged over the whole distribution, dominated by its bulk; the
fire-set draw measures whether the *specific* top-N a model points to is
clean. A model can rank better overall while its extreme tail is less
reliable - consistent with finding 8 above, where 310 of v18's rows saturate
to score 1.0: a high-dimensional fit can push a cluster of merely
embedding-similar images to the ceiling alongside the true positives, which
costs nothing in AUC (rank-based over millions of pairs) but shows up
immediately in a fixed-size top cut. **A real draw from the fire set is the
only number that should decide a retire boundary; the uniform-stratum AUC
never should have been read as a prediction of it**, and entry 45 is corrected
to say so.

**Entry 45's sub-item - per-block penalty - is tested and ruled out.** The
hypothesis: a single shared `C` across 1,174 columns lets 1,152 embedding
dimensions set the penalty for 22 scalars, so a separate, weaker penalty on
the scalar block should recover some of the gap. Tested by scaling the
standardised scalar block by `w` before a shared-`C` fit - equivalent to
giving it its own effective penalty without a second hyperparameter in
`LogisticRegression` - swept `w` in {1, 10, 100, 300} against `C` in {0.001,
0.01, 0.1} (liblinear; lbfgs hung on the `C=100`/`w=1000` corner of an earlier,
wider grid - large `C` times large `w` is a near-separable fit that never
converges, not a slower one, and the fix was a smaller grid, not more
iterations):

| w | C | held-out AUC | top 5% lb |
|---|---|---|---|
| 1 | 0.01 | 0.9461 | - |
| 10 | 0.01 | 0.9462 | - |
| 100 | 0.01 | 0.9460 | 0.7738 |
| 100 | 0.001 | 0.9491 | 0.8743 |
| 300 | 0.01 | 0.9460 | 0.7738 |

Flat across two decades of relative scalar weight, and no better than the
plain shared-`C` fit's 0.9477 AUC / 0.9159 top-5% lb. Boosting the scalars'
effective weight does not move either number, in either direction that would
matter: the shared `C` was never the bottleneck it looked like from the
column-count argument alone. No further work on this sub-item.

**The fastest real lever measured so far is cards, not code**: v18 to v19
closed more than half its gap to BAR from ~500 more training cards and zero
changes elsewhere. Continuing the round loop is the recommended path over
further hyperparameter search on the feature side.
Produced by `probes/suspects_embed.py` and `probes/suspects_band.py`.

### 14ct. Five rounds of uncertainty sampling took `:top` from 96/108 to 108/110, the model is 25 points short on rejects wherever it says 0.5, and four of those rounds were all named v23

**The naming bug first, because it decides what can be quoted.** `next_round`
named a round `v{len(models()) + 1}`; after v21 and v22's failed deals were
renamed `.crashed` the count fell behind, and the rounds dealt at 20:48,
21:35, 22:16 and 22:52 (local) were all written as `v23.json`, each
overwriting the last. Fixed to one past the highest name. The overwritten
models are not recoverable as frozen, so everything below is a refit on the
verdicts written *before* each deck was dealt, which is also the only way to
score a deck on cards no fit had seen (`fit`'s `auc_cv` cross-validates over a
pool that uncertainty sampling fills with its own hardest cards, and fell
0.980 -> 0.938 while every cut got cleaner - it measures the pool).

**1. The cut improved every round, and is one card from BAR.** First look at
each round's `:top`, exact two-sided lb, BAR 0.95:

| dealt (local) | round | `:top` | lb |
|---|---|---|---|
| 17:36 | v18 | 120/150 | 0.7270 |
| 18:20 | v19 | 142/150 | 0.8976 |
| 18:48 | v20 | 121/136 | 0.8246 |
| 20:48 | "v23" | 96/108 | 0.8140 |
| 21:19 | v22 | 101/110 | 0.8504 |
| 21:35 | "v23" | 105/110 | 0.8971 |
| 22:16 | "v23" | 108/110 | 0.9359 |
| 22:52 | "v23" | 108/110 | 0.9359 |

v18 -> v20 was the rank-bin deck; the drop at the first uncertainty round is
the fire set moving under a new mix, and from there it climbs monotonically.
109/110 is lb 0.9504, so one fewer miss on the next `:top` certifies.

**2. The middle is miscalibrated towards keep, by about 25 points.** Every
uncertainty deck was drawn where the model of its time said ~0.5 (mean p
0.48-0.50 in all five) and came back 71-80% reject: 195/276, 211/277, 197/277,
204/270, 214/267 (last lb 0.7485). The random stratum reads the same way at
lower power - mean p 0.24-0.39 against 7-9/20 rejected - and the uniform 450
put the corpus base rate at 220/450. The model's errors lean towards keeping,
not towards retiring: consistent with the rank-900k bins' 6/120 rejects, and
the reason `:keep` exists (below).

**3. Ranking inside the uncertain band is barely above chance and moving
slowly.** Prospective AUC per deck, same card mix for the last five: 0.657,
0.659, 0.692, 0.773, 0.726; Brier 0.209 -> 0.175. On one fixed test set - the
22:52 deck, scored by every earlier cutoff - Brier falls 0.424 -> 0.175 and
non-`:top` AUC stays 0.50-0.55 until the final cutoff's 0.621. The Brier drop
is partly selection: that deck was drawn at 0.5 under the last model, where
earlier models were confidently wrong by construction. The AUC is not, and
says the cards near the boundary are not yet separable by this fit.

**4. `:keep` and `:rejectable` added to every round** (40 cards each, pooled
across rounds by `tally`, plus a first deal of 300 + 100 via
`pad suspects --keep 300`). `:keep` is uniform over the 100,000 lowest scores,
so 300 clean cards bound that tail's reject rate at 1.22% (exact two-sided
upper); `:rejectable` is uniform over every score >= 0.5, so a keep marked
there is a counter-example anywhere on the reject side, not only inside the
5,000 `:top` samples. Measure only: neither retires or protects anything.

Produced by `probes/suspects_rounds.py` (it prints UTC, two hours behind the
local times above).

## 14cu. What the suspects model is worth as a training-set filter, and a nonlinear head (2026-09-13)

The target changed: the corpus feeds an image-generation fine-tune, so the
question is no longer only "may a rule retire this" but "what may we train on".
Agreed with the owner: three tiers - **train** (kept set at most 2% bad),
**hold** (stays in the store, unused), **retire** (the existing BAR 0.95). The
yardstick is the share of *good* images the train tier can keep under the 2%
cap, read on uniform cards only, each scored by a fit that never saw it.

**1. The logistic cannot serve the train tier.** 991 uniform cards, 43.8%
reject, scored by a fit on the 9,785 biased cards (`probes/suspects_curve.py`).
It is nearly binary rather than uncertain: 478 cards at p < 0.1 are 4% reject,
327 at p >= 0.99 are 89% reject - so ~11% of a third of the corpus is good and
sits at the top of the score. Rejecting the top 50% leaves the kept set 5.1%
bad [3.3%, 7.4%] and loses 15.6% of good images; reaching ~2-3% bad costs
30-50% of them. Recalibrating does not move that: it is a ranking problem.

**2. Gradient boosting ranks and calibrates better on the same features.**
`probes/suspects_heads.py`, five folds over the uniform cards, each trained on
all biased cards plus the other four folds:

| cards | head | AUC | log loss | good kept at 2% bad | AUC vs logistic, paired 95% |
|---|---|---|---|---|---|
| 10,839 (992 uniform) | logistic | 0.931 | 0.486 | 27.4% | |
| | HistGradientBoosting | 0.958 | 0.304 | 70.4% | |
| | MLP (5-seed ensemble) | 0.943 | 0.503 | 65.1% | |
| 9,156 with a file (974 uniform) | logistic | 0.932 | 0.516 | 19.0% | |
| | HistGradientBoosting | 0.953 | 0.326 | 57.7% | +0.021 [+0.010, +0.032] |
| | MLP | 0.944 | 0.509 | 69.0% | +0.012 [+0.003, +0.022] |

"Good kept at 2%" is the target's own number and too coarse to rank heads
with: ~20 bad cards decide where the prefix last crosses the cap, and gbm's
+33% over the logistic came back [-6%, +67%]. AUC and log loss are the
readable comparison; gbm wins both.

**3. DINOv3-L adds nothing measurable on top of SigLIP2.** All 9,164 card
files embedded (`probes/suspects_embed_cards.py`, 206 img/s, so a corpus pass
would be 1.9h) and appended: logistic 0.924 (worse - 2,198 columns on 9k
cards), gbm 0.955 against 0.953 without, MLP 0.944 against 0.944. The paired
intervals above are about +-0.011 AUC wide, so an effect below ~0.01 is
invisible to 974 uniform cards: the claim is "not worth a 1.9h pass at this
label count", not "no information".

**What follows, and why in this order** (TODO entries 46-49). Two embedders as
different as SigLIP2 and DINOv3 plateau at the same AUC, which points away from
model capacity and towards two other ceilings: how consistently a person
answers a borderline card, and pixel detail a 384px resize discards. So the
cheap ceiling is measured before the expensive model is built:

* **46 - the head.** Swap the logistic for gradient boosting in the round loop.
  Every round and every tier reads its ranking, so it lifts everything else.
* **47 - self-agreement.** Re-deal ~200 answered cards blind. If a person
  disagrees with themself on 10% of borderline cards, no model beats that and
  the 2% train tier has to be reached by *holding* the borderline, not by
  classifying it.
* **48 - style loss.** The `style` facet is filled on ~5k images, so it cannot
  say whether a style vanishes. The owner's proposal is the neighbourhood: if
  the good images a tier drops are near each other and their whole neighbourhood
  goes, that is a style lost, not scattered noise. Made concrete as ~1,000
  k-means clusters over the SigLIP2 vectors, each cluster's share reaching the
  train tier, and cards dealt from the clusters that empty out - a cluster of
  photos *should* empty; a cluster the person would keep is the loss. SigLIP2
  groups by content more than rendering, which is the known weakness of the
  proxy.
* **49 - a fine-tuned image model**, only if 46-47 leave a gap between the head
  and the person's own agreement.

## 14cv. The model search on 11,444 cards: tuned LightGBM goes into the round loop, and a LoRA fine-tune of the tower loses (2026-09-13)

Every answered suspects card at the time (11,444 with a vector, 970 of them
uniform, 44.1% reject), after a 600-card session. Requirements agreed with the
owner beforehand: the train tier's number (good kept with the kept set <= 2%
bad), a fine-tune allowed, the winner must replay in `pad suspects --round`, and
a fresh 600-card test deck (`suspects.HOLDOUT`, `/label?q=holdout`) that no
candidate sees and that only the frozen winner is scored on, once.

**Protocol changes over 14cu** (`probes/suspects_search.py`). Three fold seeds,
because one 5-fold split moves kept@2% by tens of points on its own. And every
biased card at cosine >= 0.97 to a test card leaves that fold's training side -
289-430 a fold, mostly pack siblings - so these numbers are conservative against
14cu's (hgb 0.958 there, 0.955 here, same head). LightGBM tuned by Optuna, 60
trials on log loss over a *separate* fold seed, including the uniform cards'
weight in the fit.

| head | AUC | log loss | good kept at 2% bad | at 5% | AUC vs hgb, paired 95% |
|---|---|---|---|---|---|
| logistic (v1..v23) | 0.936 | 0.460 | 58.4% | 84.1% | |
| HistGradientBoosting (14cu) | 0.955 | 0.309 | 70.6% | 86.3% | |
| LightGBM, defaults | 0.960 | 0.363 | 72.7% | 88.6% | +0.004 [+0.001, +0.008] |
| **LightGBM, tuned** (233 trees, 8 leaves, uniform x3) | 0.958 | **0.279** | 70.4% | 88.3% | +0.003 [-0.001, +0.007] |
| MLP | 0.945 | 0.501 | 66.5% | 85.4% | -0.011 [-0.018, -0.004] |
| rank blend, tuned + MLP | 0.955 | | 65.1% | 86.2% | |

The boosted heads tie on ranking - the default's +0.004 is a thirtieth of the
distance from the logistic - and tuned wins calibration by 0.08 log loss, which
the round loop reads directly (`:uncertain` is |s - 0.5|, `:rejectable` s >= 0.5).
It is the head from v24 on: `suspects.LGBM`, frozen as LightGBM's text model in
the round JSON, v1..v23 still on the linear path (`tests/test_suspects_lgbm.py`).
Its corpus pass is 14,169 rows/s against v23's 14,189 on the same 100,000 rows
(`probes/suspects_lgbm_rate.py`, cores 8-19) - the vector fetch is the cost, not
the head - so 1.6 min over 1,331,300 rows; fit 24s; no ties among the top 375.

**The fine-tune is ruled out on its kill-gate** (`probes/suspects_finetune.py`,
`probes/suspects_finetune_gate.py`). LoRA r=16 on SigLIP2 so400m's vision
q/k/v/out/fc1/fc2 over the cleaned card files, linear head, bf16, batch 32,
4 epochs picked on a 10% slice of the training cards: 8.8 img/s at 100% / 195W /
7.3 GB, 77 min for one fold, so 6.5h booked for five. Fold 0 of seed 0 (194
uniform test cards) first:

| fold 0 | AUC | log loss |
|---|---|---|
| tuned LightGBM, stored SigLIP2 vector | 0.953 | 0.295 |
| tuned LightGBM, fine-tuned vector | 0.941 | 0.362 |
| the fine-tuned tower's own head | 0.947 | 0.309 |

Paired, fine-tuned against stored: AUC -0.012 [-0.027, +0.002]. The upper bound
is a fifth of the +0.011 entry 49 required to be visible at all, so the other
four folds were cancelled. The likely mechanism is in the log: training loss
reached 0.01 while inner-validation loss stopped improving after epoch 1
(0.1670, 0.1498, 0.1594, 0.1524) - 10k cards memorised by a 400M-parameter tower
- and the boosted head is then refit on vectors of the very cards the tower
memorised, which read cleaner than any test card's. A fine-tune that would
answer this properly needs vectors for the head's training side produced
out-of-fold as well, which is five fine-tunes per fold; not booked at this label
count.

## 14cw. The frozen winner on the test deck, and the owner against their own earlier answers (2026-09-13)

Both decks answered in one sitting: the 200 `again` cards in 3.1 min, then the
600 test cards in 8.5 min. The winner of § 14cv was frozen
(`probes/suspects_holdout.py --freeze`, 11,444 cards) before any test card had
an answer, and scored once (`--score`):

| test deck, 600 uniform cards, 57.3% reject | |
|---|---|
| AUC | 0.994 |
| log loss | 0.149 |
| good kept with the kept set <= 2% bad | 90.2% of 256 [80.2%, 95.3%] |
| at <= 5% bad | 94.5% [90.3%, 97.7%] |
| kept set at the model's own p < 0.5 | 285 cards, 11.2% bad [7.8%, 15.5%] |

**This is above what the search predicted**: its 70.4% at 2% sits under this
interval, and AUC 0.994 against 0.958. Training cards seen twice are not the
cause - the deck was dealt minus answered images but not minus their
near-copies, and without the 171 cards at cos >= 0.97 to a training card it is
still AUC 0.993 on 429 (42.9% reject).

**The self-agreement deck (entry 47, `suspects.again_tally`) says the labels
moved, one way:**

| again | agreed | 95% exact | kept, then rejected | rejected, then kept |
|---|---|---|---|---|
| uniform | 87 / 100 | [78.8%, 92.9%] | 11 | 2 |
| uncertain (out-of-fold 0.4-0.6) | 79 / 100 | [69.7%, 86.5%] | 19 | 2 |
| all | 166 / 200 | [77.1%, 87.9%] | 30 | 4 |

On the same 100 uniform cards the reject share went 50% -> 59%; the flips are
30 to 4 towards reject (sign test p = 6e-6; uniform alone 11 to 2, p = 0.022).
So the disagreement is mostly a stricter standard, not noise. That is the
likeliest reading of the gap above: the search's 970 uniform test cards carry
answers from every session, including the more lenient ones, while the test
deck was answered entirely under today's standard. It is an inference, not a
measurement - nothing here separates it from the deck simply being easier.

Two consequences. The model agrees with today's answers at p < 0.5 on 565 of
600 (94.2%) - more than the owner does with their own earlier answers on
uniform cards - and 32 of its 35 misses are *kept* rejects, the direction the
older lenient labels pull it. And the train tier cannot use 0.5 as its cut: that
kept set is 11.2% bad against a 2% cap, so the cutoff has to be read off a
`:keep` deck, not off this one, which is now spent.

## 14cx. The three-tier deck, soft labels from re-asks, and a reject takes its recolours (2026-09-13)

Requirements the owner set after § 14cw: a **train tier** at most 2% bad (read on
uniform cards), a **reject tier** a round retires once `:top` clears lb 0.95 on
both looks, and a **middle** kept but never trained on. Their answers have got
stricter (§ 14cw), so old keeps are asked again a few per deck and averaged
into a soft label rather than overwritten. And a colour never decides a keep,
so a reject takes its recolours.

**What changed** (`pad/suspects.py`, `pad/ingest.py`, `pad/browse.py`):

* `fit` trains LightGBM on the share of a card's answers that rejected it
  (`objective="cross_entropy"`, identical to the binary head on 0/1 labels -
  `tests/test_suspects_lgbm.py`). Its out-of-fold scores on the uniform cards
  place both cuts (`_cuts`): the widest low-score prefix at most 2% bad, the
  widest high-score prefix at least 99% bad (above BAR, because `:top`
  certifies at one miss in 110), each over at least 30 cards.
* A round's deck: `:top` 110 (uniform over the reject tier, the certification),
  `:train` 110 (uniform over the train tier), `:trainedge` and `:rejectedge` 90
  each (the 1,400 rows nearest each cut), `:random` 60, and 40 `again:keep`
  re-asks, oldest answer first, blind among the deck's cards and never retiring.
  No two cards share a recolour family, and no card is a recolour of an image
  already holding one; `certify` and `_eligible` use the same population.
* `ingest.retire_family` replaces `retire_copies`: byte copies, equal
  `shape_sha`, and shade-merging recolours proved by `variants.relation`
  against the 50 nearest same-size `dupes` rows. A file a person kept stays.
  Undo is `restore(copies=True)`, which also takes `<reason>: recolour of <path>`.

**v25**, the first such round: 11,444 cards, AUC 0.979 on cards whose answers
agree, **train cut s <= 0.0950**, and **no reject cut** - no top prefix of 30+
uniform cards is 99% rejects - so the reject tier fell back to the top 5,000
(s >= 0.9992, 4,992 unanswered). 460 cards dealt in 460 distinct families, plus
40 re-asks; v24's 490 unanswered cards were shelved as
`reject_suspect:shelved` (renamed, not deleted). The corpus pass took ~20
minutes on cores 8-19 beside the running pipeline, against 1.6 on an idle box
(§ 14cv).

**The backlog of recolours** (`pad variants --rejected manual_review
'reject_suspect:v%'`, dry run): **128,650 live recolours of 4,783 of the 22,035
earlier rejects** - 125,976 of 4,500 manual, 1,622 of 197 from v9, 1,052 of 86
from v17. Per reject p50 23, p90 46, max 220; the top 100 rejects hold 11,916.
128,603 are OpenGameArt, mostly LPC layers (hair, clothes, bows) in every
palette; ten rejects drawn at random showed recolours only. An undercount: the
reject's original file is signed against live cleaned files, and merged
recolours are not found for a reject whose `dupes` rows are gone. Not applied -
TODO 50.

**Applied the same day, on the owner's go** (TODO 50 closed): all 128,650
retired in 206s as `<reason>: recolour of <path>`; the live corpus is 1,264,920.
It took 103 of v25's 460 unanswered cards with it - 53 of its 110 `:top`, 46 of
90 `:rejectedge`, 4 of 60 `:random` - because a round's recolour exclusion
(`_spent`) only knows families with a live member. A `:top` of 57 cannot clear
lb 0.95 even clean, and nobody had answered a card, so v25 and its 40 re-asks
were shelved and v26 dealt on the corpus as it now stands.

## 14cy. v26 answered: the train tier holds, and the reject tier was set far too tight (2026-09-13)

v26's 460 cards and 40 re-asks, read by `suspects.tally` / `again_tally`
(exact two-sided 95% intervals):

| stratum | rejected | interval |
|---|---|---|
| `v26:top` (s >= 0.9993, 4,999 fires) | 110/110 | [0.967, 1.00] |
| `v26:rejectedge` (1,400 nearest that cut) | 90/90 | [0.960, 1.00] |
| `v26:random` | 21/60 | [0.23, 0.48] |
| `v26:trainedge` (1,400 nearest s = 0.095) | 10/90 | [0.05, 0.19] |
| `v26:train` (s <= 0.095) | 2/110 | [0.002, 0.064] |
| `again:keep` (oldest keeps, blind) | 13/40 | kept 27 [0.51, 0.81] |

The train tier reads 1.8% bad against the 2% target, but its upper bound is
6.4%: 110 cards cannot tell 2% from 5%, and `:train` accumulates over rounds for
that. Its edge is five times dirtier, so the cut sits where the bad share
turns. The reject edge was as clean as the top, so the top 5,000 was a fallback
set far tighter than it needed to be. A third of the oldest keeps are rejects
now, which is the strictness drift § 14cw measured, and they now train as 0.5.

**v27** (fitted on 11,900 cards, 9,619 rejected; 15 dropped for no vector):
AUC 0.982. The uniform cards place both cuts for the first time: train
s <= 0.0982, reject s >= 0.9966, **which fires on 62,170 unanswered images**
against v26's 4,999. That is twelve times the tier on one round's answers, so
it is not trusted until its own `:top` and a `certify:v27 fresh` both clear
lb 0.95.

**The round loop's unattended failure.** v26's `:top` cleared the bar, so the
label page's automatic round drew its second look first, and `certify` raised
`model has vdim=1152 and needs a vector`: 3 of the 10,518 retired cards have no
`emb_retired` row. The job's output goes to DEVNULL and a crashing round is
relaunched every ten minutes, so this would have repeated silently. `certify`
now drops those cards, as `_training` does
(`tests/test_label.py::test_certify_of_a_vector_round_skips_a_retired_card_with_no_vector`).
Re-run by hand: `certify:v26` drew 110 of its 4,945 fires, and v27 dealt 460
cards and 40 re-asks.

## 14cz. v27 answered: the big tier holds its first look, v26 certifies, and the fresh row had a leak (2026-09-13)

v27's 460 cards and 40 re-asks, read by `suspects.tally` / `again_tally`
(exact two-sided 95% intervals):

| stratum | rejected | interval |
|---|---|---|
| `v27:top` (s >= 0.9966, 62,170 fires) | 110/110 | [0.967, 1.00] |
| `v27:rejectedge` | 90/90 | [0.960, 1.00] |
| `v27:random` | 26/60 | [0.31, 0.57] |
| `v27:trainedge` (nearest s = 0.098) | 8/90 | [0.04, 0.17] |
| `v27:train` (s <= 0.098) | 2/110 | [0.002, 0.064] |
| `v26:train` + `v27:train` pooled | 4/220 | [0.005, 0.046] |
| `again:keep`, this deck's 40 | 12/40 | [0.17, 0.47]; 0 of 80 went reject -> keep |

Twelve times the tier held its first look as cleanly as v26's 4,999. The train
tier is 1.8% bad for the second round running; pooled, its upper bound is 4.6%.
A tier that truly reads 1.8% cannot be bounded under 2% at deck scale - 5,000
cards still give 2.2% - so the yardstick that `:train` can actually reach is
"under 3%" (about 1,000 cards, 2.8%), or a cut moved lower.

**The fresh row counted answers that trained the rule.** `_training` reads
every answered `certify:` card, but `tally` only excluded a cohort card from
`fresh` when it also held a deck card. An answer from an older cohort, given
before the round froze, trained the round and then counted as its independent
second look: 6 of `certify:v26 fresh`'s 86, all rejects, and 4 of the first 5
of `certify:v27 fresh`. `tally` now also leaves out any answer older than the
round's `at` (`tests/test_label.py::test_a_round_cohorts_fresh_row_leaves_out_answers_given_before_it_froze`).
Corrected, `certify:v26 fresh` is 80/80, lb 0.955 against 0.958, and earlier
rounds' rows shrink too (v14 110 -> 96, v17 121 -> 97) without any falling
under 0.95 that was not under it already.

**v26 is certified** on both looks (110/110 lb 0.967, 80/80 lb 0.955).
`pad suspects --retire v26` would retire 2,768 images (516 excluded as judged,
0 ingested after the freeze), and waits on the owner's `--apply`.

**The loop ran unattended this time.** After the deck emptied the label page
started the round itself: `certify:v27` drew 110 of 64,652 fires, 18 answered
cards had no vector and dropped, and **v28** fitted on 12,437 cards (9,940
rejected), AUC 0.983, train cut s <= 0.077 - but no reject cut: too few uniform
cards sit above a 99% line, so it fell back to the top 5,000 (s >= 0.9993,
4,833 fires). The cut is re-placed every fit from the same few uniform cards,
so the reject tier swings between 5k and 62k round to round; `v27:top` and
`certify:v27 fresh` are what decide whether the wide one is kept.

## 14da. The tiers are sizes on one curve, and the reject tier is nearer 430,000 (2026-09-13)

`:rejectedge` came back 90/90 at both 4,999 (v26) and 62,170 (v27), so both
cuts sat deep inside the tier. The owner set the rules and asked for a search
that finds both cuts automatically:
- **Reject cut:** the tier's lowest 5% by count must be ≥90% bad on its own. Retiring still needs BAR on both looks.
- **Train cut:** the widest tier ≤2% bad, confirmed by pooled `:train` with an upper bound ≤3%.
- **Search:** it never stops. `:top` waits until the tier size has moved <10% two rounds running.

**Which cards may place a cut.** `probes/suspects_calib.py` fits isotonic
P(bad | out-of-fold score) three ways and reads it on the 1,089 uniform cards:

| fitted on | Brier | score 0.39-0.89: predicted / answered |
|---|---|---|
| raw out-of-fold score | 0.0680 | 0.721 / 0.541 |
| every non-uniform card | 0.0715 | 0.767 / 0.541 |
| all cards, uniform 3x (in-sample) | 0.0659 | 0.706 / 0.541 |
| uniform cards only, cross-fitted | **0.0650** | - |

The deck's other strata were drawn on old models' scores, and on the upper half
they read a third too bad. A card drawn uniformly from a rank range is unbiased
at its rank, whatever the range. So every card now records its `rank` and the
population size `of`, and `fit` hands `_tiers` only cards that carry a rank,
plus the old uniform cards placed by their out-of-fold score.

**What the uniform cards say today**, under v28 over 1,197,317 fresh images:

| tier | size | cut |
|---|---|---|
| reject | 428,423 | s >= 0.953 |
| train | 543,480 | s <= 0.086 |
| middle | 225,414 | - |

The curve is coarse steps: P(bad) 0.951 from 20% to 30% of the ranking, then
0.778 at 40%. The size is an estimate for the probes to settle, not a
certification.

**The search** (`next_round`) deals, per cut, the rule's own band at three sizes.
- **Spacing:** the estimate, one step below and one above. The step is as far as the cut last moved, clipped to 5-25%.
- **No overlap:** neither tier's candidates reach into the other.
- **Why 25%:** the first live try at 50% put a reject band at scores 0.10-0.18 and a train band at 0.96-0.98.

Answered bands enter the same curve, so the next estimate moves toward them.
The rest of the deck:
- `:train` uniform over the train tier;
- `:random`;
- 40 re-asks;
- `:top` only once the size is stable and no certified round already sits within 10% of it.

`_cuts`, `TOP_FIRE`'s fallback and the two edge strata are gone
(`tests/test_suspects_tiers.py`).

## 14db. The curve's train size is a ceiling, and the pooled cards set the tier (2026-09-13)

After v29 and v30 were answered, the reject cut is bracketed. Its edge bands
were 38-40/40 bad at every size from 344k to 480k, and 27/40 at 538k. The
estimate went 430k, then 455k, then 476k, so v31 dealt `:top`.

The train cut was not bracketed. The curve put it at 532-533k, 46% of the
population, and nothing in the loop checked it against the pooled bound, which
was printed and never used. Every answered card that carries a rank, grouped by
share from the bottom:

| share from the bottom | cards | bad |
|---|---|---|
| 0-20% | 105 | 0% |
| 20-35% | 125 | 1.6% |
| 35-40% | 46 | 2.2% |
| 40-45% | 144 | 11.1% |
| 45-50% | 53 | 15.1% |

`:train` over the whole 46% was 7/220 bad, ub 0.064. That fails the 2% point,
not only the bound. A 2% mean over a decreasing curve lets the tier run into
bands a person rejects one card in eight of.

**The fix.** `_train_share` sorts the pooled `:train` cards by their own
round's bottom share and takes the widest share whose cumulative rate is ≤2%
with a Clopper-Pearson upper bound ≤3%. The curve's size caps it. Until some
share confirms, it takes the widest ≤2%, marked unconfirmed. `:train` is dealt
up to the ceiling, not the set size, so the cards can widen the tier as well as
shrink it.

On the answered cards the widest confirmed share is **28.4%: 331,015 of
1,166,927, 0/133 bad, ub 0.027**. The widest share at ≤2% sits higher, at 40%
with 3/193, but its bound of 0.045 does not confirm it. The tier grows as cards
accumulate: at the 1.1% the bottom 35% reads, the bound falls under 3% at
about 300 cards there (3/300 is 0.029), against 175 today. Since a pool dealt
up to 46% puts about three in four cards below 35%, that is about 165 more
`:train` cards, a round and a half.

The pooling is unweighted, which is fair only while each round's `:train` pool
covers about the same share. So far those were 44.8-45.7%
(`tests/test_suspects_tiers.py`).

## 14dc. v31's reject tier is retired, and a card's place counts from the bottom (2026-09-14)

**Which tier.** v32's second look is 108/109 fresh, lb 0.94994, short of 0.95
by 0.00006, so `retire_fires` refuses it. v31 is certified at the same size:
`:top` 110/110 and `certify:v31 fresh` 109/109, both lb 0.967. Three more reads
agree:

- v31's own edge band was 38/40.
- `:random` cards inside their round's tier, v29-v33, kept 0 of 122 (ub 3.0%).
- `:top` plus `certify` on v31-v32 kept 1 of 439 (ub 1.3%).

**Who is in the crossfire.** Every keep in a reject band from v29-v33 was asked
again, blind (v34's 5 band keeps have not been yet):

| bands | cards | keeps | kept twice | flipped | real keepers per card |
|---|---|---|---|---|---|
| 430k-481k (at the cut) | 414 | 18 | 9 | 7 | 9/414, 2.2% [1.0, 4.1] |
| ~500k | 131 | 21 | 14 | 4 | 14/131, 10.7% [6, 17] |
| 538k | 40 | 13 | 9 | 4 | 9/40, 22.5% [11, 38] |

v33's 13 band keeps, asked after the retire, moved the cut's row from 4/320
(1.3%) to 9/414: 5 of its 6 keeps at 458k-481k were kept again. The tier the
retire took ends at 456k, so these are the cards just past its edge.

At the cut about half the losses are ambiguous. Past it they are real keepers. Counting a
0.5 as half would move no band across 90%: the 500k bands read 34-35.5/40.

**Positions.** A card stored its place as `rank/of`, a share of its round's
population. Retiring ~40% off the top would read a card at 40% of its round as
40% of what is left. `_placed` counts from the bottom instead, which a retire at
the top leaves true. Cards the retire took drop out. So do the 1,150 unranked
uniform cards: placed by score among today's images, every one the tier took
would sit at x = 0. Dropping them before the retire, `probes/suspects_positions.py`:

- reject tier 470,216 -> 476,015 (+1.2%);
- train ceiling 558,690 -> 567,499;
- train tier 520,142 either way (8/542, ub 0.029).

**Two holes in `_eligible`.** It excluded only answers under `reject_suspect`,
so it would have retired the holdout's 256 live images (all keeps, answered
under `:holdout`) and the tier's share of v34's 410 unanswered cards. Both are
now excluded.

**The retire.** The dry run lists 455,804 images and excludes 8,139 that a
person judged. 239 listed images hold only old `reject_suspect:shelved` cards,
never dealt. 57,093 byte copies and recolours go along, less the 4 with a keep
on a reject deck.

The apply retired 516,479 rows: 49,058 under the rule's reason and 467,421 as
"recolour of" another listed image. Most of the 410,759 "skipped" listed ids
were already taken that way, and every listed id is gone. 60,675 were outside
the list.

- **It took 117 images a person had kept on `/label?q=rejectlike`.** `_eligible`
  and the apply-time re-check read only `reject_suspect` answers. Both now read
  any `reject%` verdict.
- **The restore.** `rejects` keeps no id, so the paths came from
  `prerepair.db` (09-08), matched to rows under exactly `reject_suspect:v31`.
  112 are back, with their verdicts and cards moved to the new ids, plus 73 byte
  copies and recolours. The other 5 were ingested after that backup, and
  `dupe_edges` names no path for them, so they stay retired.
- **13 of v34's 120 reject-band cards** went as recolours of listed images. The
  `_spent` guard covers `shape_sha` families only, not the pairwise merged
  relation.

40 cards drawn uniformly from the list, with paths captured while the images
were live, were dealt as `again:retired:v31`: **40 of 40 rejected again**, a
one-sided 95% lower bound of 92.8% bad over the whole retired list.

**The train cut.** `REJECT_SEARCH` is off and `TRAIN_CARDS` is 330. The train
tier went 510,130 (v34) -> 533,210 (v35, 11/655) -> 578,456 of 663,428 (v36,
14/990, ub 0.024). The curve's ceiling is 591,628.

v36's tier ends at v35's highest `:train` card (87.2%), and only 26 cards sit
above 80%. v26-v28's 330 cards are unranked and drop out. Older rounds reach
78-83% of today's population, so the unweighted pool leans to the clean bottom.
Weighting each card by the population it stands for
(`probes/suspects_train_weighted.py`) gives 1.60% at 578k, with Kish n_eff 937
and ub 2.63%, against 1.41% unweighted. The bias is real but small, and the
tier passes either way. The fresh `v35:tband:559870` read 0/40.

What stops the tier now is how far up the cards reach, not the bound: each
round's `:train` deck reaches the previous tier. Expect the next round to end
at or below the 591k ceiling.

**Parked at v36.** On 2026-09-14 the owner called the tiers good enough to use
and left the rest of the train cut for later. v36 scored 663,428 images:

| tier | images | share |
|---|---|---|
| train | 578,456 | 87.2% |
| middle | 84,634 | 12.8% |
| reject, neither certified nor retired | 338 | 0.05% |

Another 25,832 live images sit outside that population. 4,864 of them are
person keeps; the rest are the holdout and rows with no vector.

The ceiling caps what more rounds can add at 13,172 images, 2.0%. v36's deck
(510 cards, plus 40 re-asks) is dealt and unanswered, so resuming the loop means
answering it (TODO 46). Nothing reads the tier yet (TODO 50), and nothing has
checked which styles the 84,972 it leaves out take with them (TODO 48).

## 14ea. Cutting sheets costs 25 days and 1.43M rows; a GIF's keyframes are a sheet we do not have, and the threshold that picks them barely matters (2026-09-20)

Three questions asked together, because they are one decision: what a sprite
sheet should be in this corpus. The corpus is **8,012,543 live and 1,842,691
retired** as this is written, against the 689,529 of § 14dc six days earlier -
so every share below is on a corpus twelve times the one the cutting rules were
written for.

**What cutting costs.** `split` has **4,902,856 rows pending at 137 rows/min -
25 days of the vec lane**, the most expensive pending set in the pipeline. What
it has bought is **1,428,930 cell rows**, 17.8% of the live corpus, each of
which then pays a `clean`, an `embed-image`, two captioners, an `align` and an
`attrs` of its own. The parent is kept by design (`groups.run`: "sixteen
character portraits in a grid" is a true caption for it), so every one of those
cells is a fragment of an image the corpus already holds - and the
over-weighting that creates is the same sampling problem a recolour causes,
without the recolour's second answer to the colour question.

The owner's call (2026-09-20): **leave sheets whole**. The grid is still
detected and recorded, so nothing downstream loses the ability to cut on
demand; the related parts of a sheet are grouped by construction rather than by
a `groups` row; and a generative model trained on this corpus can learn the
sheet as a form, which it cannot learn from cells. `groups.verdict` is already
the half of the stage that decides without writing.

**What the cells' bytes are worth, and what a purge is worth on today's
corpus.** `pad purge` dry run: of 1,842,691 retired rows only **374,417 still
have a file at all - 42.2 GB** (deterministic tier) plus 0.6 GB (review tier);
the rest are zip members or were purged in § 14ds. Derived files behind non-live
rows are **1,952 files, 0.1 GB**: already clean. So on this corpus purging is
worth ~43 GB, not the 174 GB of § 14ds, and the disk (3.0 TB of 3.6 TB used,
`data/` 1.9 TB, `derived/` 155 GB, `sheets/` 2.9 GB) is live originals. The
cells' own files are `sheets/` 2.9 GB plus their share of `derived/`.

**GIFs: 459,069 live animated files, 18,977,937 frames, and every stage reads
frame 0** (§ 14dv priced what that costs the index). Median 11 frames, max
54,028. A keyframe here is a frame differing from the *last kept* frame on at
least `MIN_CHANGE` of its pixels - one test, which collapses exact repeats as
its zero case. `probes/gif_keyframes.py` on 200 uniform live animated rows,
three thresholds each (492s, 2.46s a gif for all three):

| `MIN_CHANGE` | p50 | p75 | p90 | >= 4 keyframes | capped at 32 | cells/gif |
|---|---|---|---|---|---|---|
| 0.005 | 9 | 36 | 91 | 80.5% | 27.0% | 18.0 |
| 0.01  | 9 | 30 | 85 | 77.5% | 24.0% | 17.6 |
| 0.02  | 8 | 25 | 81 | 73.0% | 21.5% | 17.1 |

**The threshold is not where the value is, and that is a bound, not a
shrug**: over a fourfold range the montage moves by **<= 0.9 cells (5%)** and
the share of GIFs that become sheets at all by **<= 7.5 points**. The cap
decides far more - 24% of GIFs hit 32 cells, and at p90 = 85 keyframes a capped
montage summarises rather than represents. `MIN_CHANGE = 0.01` is taken as the
middle of a range whose ends do not differ meaningfully, and is not tuned
further. Floor 4 and cap 32 are the owner's (2026-09-20).

Two things the montages showed that the percentiles did not. Coalescing is
right - each cell is a full canvas, not a disposal patch, which was the one
failure that would have produced 355k montages of transparent scraps quietly.
And **a screen recording eats a whole montage**: id 3302367 is 172 frames of
gameplay, 29 of them keyframes at 0.02, all near-identical. That needs no new
detector - `medium` scores "is this pixel art" and the suspects tier gates the
captioners, so a recording's montage inherits the skip its still already has.

An earlier run of the same probe at cap 16 put 32.0% of GIFs over the cap and
1,796 cells across 163 of 200 GIFs; the cap was raised to 32 on that number.

At 77.5% of 459,069 GIFs and ~17.6 cells each, this is **~356,000 new sheets**
for ~12 h across the CPU pool (684 ms a GIF single-core at one threshold, 87 h
of one core) plus ~2 h of card to re-embed what re-cleans. The captions of
those rows describe frame 0 and have to be retired with the pass
(`pad retire-captions`), which `clean`'s rewrite branch does *not* do for
itself - it drops the vector, the stats, the align rows and the hashes, and
leaves the captions where they are.

**Done, and the rate went up rather than down** (2026-09-20). `groups.split`,
`unsplit` and the `sheet` group kind are deleted; `groups.record_grid` writes
`images.sheet` = cells detected and `image_side.meta.grid = {rows, cols, cw,
ch}`. `probes/split_rate.py` over 2,000 live embedded rows: **32.8 rows/s**
against the 23.2 the cutting stage ran at (pipeline.py `_split`), and **0 rows
inserted into `images`** - the two halves of entry 74's yardstick. The 4.2 s
ordering select is now the stage's own cost, so the chunk size there is worth
re-measuring before it is trusted again. A redo over 50 rows still holding
`sheet > 0` returned all 50 as sheets with their grids written, which is the
check that the detector itself did not move.

**And the cells are out** (2026-09-20). `pad split --uncut` (`groups.uncut`,
one UPDATE per 20k rows) retired 347,864 live cells; the rest of the 1,429,111
rows carrying `meta.sheet_of` were already non-live from the cut-era unsplits.
Live 8,012,344 -> 7,666,237, and no live row carries `sheet_of` any more.
`pad variants --group` afterwards, because a retired cell may have been its
family's elected `groups.rep`: copy 79,834 groups / 274,532 images, variant
57,530 / 245,330 - with 3,059,575 images still unsigned behind the `sign`
backlog, so that election is provisional and the command is worth re-running.
The bytes are still on disk: `pad purge --tier deterministic --apply` is the
only irreversible step in the sequence and has not been run.

**And the bytes are gone.** `pad purge --tier deterministic --apply`
(2026-09-20) unlinked **722,959 files, 41.5 GB** - the cell files the cutting
era wrote plus every other deterministic reject that still had one. Checked
before it ran, because this is the one step here that no row flip inverts: of
the 1,445,485 deterministic reject paths, **0** are also a live row's `path`
and **0** are a live row's `clean_path`. The rows, their `meta.url` and their
vectors are untouched; what was unlinked is re-fetchable and nothing else is.

**The montage is in `clean`, at 25 cells.** `clean.keyframes` /
`clean.montage` run inside `restore()`, so a GIF is cleaned into its own
keyframe sheet in the pass that was already going to open it: `MIN_CHANGE
= 0.01` against the last kept frame, under 4 keyframes it stays the still it
is today, over **25** (the owner, 2026-09-20, down from the probe's 32) the
cells are sampled evenly with first and last always in, and `MAX_READ = 400`
plus a `features.MAX_PIXELS` budget are the two ceilings the `RLIMIT_AS`
workers need. `run()` writes `sheet` and `meta.grid` with it, the way
`groups.record_grid` would, so `split` never re-examines a montage. Measured
over 120 random live GIFs through the real `restore()`: **79.2% become a
montage** (the probe's keyframe-only figure was 77.5%), **13.9 cells** each,
**29.5% capped** at 25, 0 errors, **1.80 s/GIF** on one core - 459k GIFs is
~19 h across the pool, against the 684 ms the probe measured for keyframe
selection alone.
