# § 14fk. A grid off the corner: 1.2% of lossless rows, fixed; the lossy half stays (2026-09-28)

Entry 87 asked how many upscales the two grid detectors miss. Both tried
only divisors of gcd(w, h), with blocks anchored at the top-left pixel. So an
upscale cropped by a non-multiple of k, padded, or given a border strip was
stored, captioned and embedded at k times its drawn size.

**The gate.** `probes/grid_offset.py` draws live single-frame rows that
`clean` left at full size (`native_w = width AND native_h = height`, at
least 128 wide). It tries every k in 16..2 at every offset. Lossless files
get the exact test and lossy ones the tolerant test. 1,500 rows, 95%
Clopper-Pearson:

| | share |
|---|---|
| a grid either detector missed | 0.0320 |
| ...that today's `restore` already finds (stale rows, below) | 0.0060 |
| ...that no detector finds | **0.0260 [0.0186, 0.0354]** |
| of those: lossless | 0.0120 [0.0071, 0.0189] |
| of those: lossy | 0.0140 (21 of the 43 lossy rows) |

The kill bar was under 1% with an upper bound under 2%, so the gate passes.
The first draw filtered on `pixel_scale = 1`. That column is the exact
detector run on the original, so it is 1 on every JPEG, and 27 of 33 lossy
"hits" were grids `clean` had already found. `native_w = width` is the
filter that means "clean left it".

**Lossless: fixed.** `features.grid` reads the lines that differ from their
predecessor. Those are exactly the block boundaries, so k is the gcd of their
spacing on both axes and the offset is the first edge mod k. `restore`
edge-pads the image to whole blocks at that offset and strides. The result
is exact by construction: every line off a boundary repeats the one before
it, so the NEAREST re-upscale is the file. When the edges have no spacing to
read (a flat fill, one stripe), the old anchored answer is kept. The old k
divides every spacing, so the new one is never smaller. `regress` checks
this on 3,000 lossless single-frame live rows against 8ee7aea's
`pixel_scale`:

| | share |
|---|---|
| same k | 0.9967 |
| larger k | 0.0033 [0.0016, 0.0061] |
| smaller k | 0 [0, 0.0012] |
| seconds per image | 0.0152 new, 0.0158 old |

That sample is corpus-wide, and pixilart's exports are clean multiples. The
gate's 1.2% is of the rows left at full size and at least 128 wide, which is
where reddit's cropped screenshots sit. `scan` ran the same comparison over
every lossless single-frame live row: **23,187 of 5,676,599 moved, 0.0041
[0.0040, 0.0041]**, and none got smaller (one row read as 1 and re-checks as
its old 50, a failed read). The commonest moves are 1 -> 2, 12 -> 24 and 1 -> 5.
Where `clean` had already written an exact k-fold downscale, the scan read that
file instead of the original: the same answer on 500 of 500 rows, 11x faster.

**Lossy: tried and not adopted.** The tolerant test cannot choose between
arbitrary k. `_detect` was changed to try every k up to 64 at the offset
where the row and column difference profile peaks, with the colour guard
moved inside the loop. On 448 lossy rows `clean` already scales, it returned
a larger k than 8ee7aea on 0.2946 [0.2528, 0.3392] of them: 2 -> 3, 8 -> 34,
10 -> 58. It also cost 4.43s an image against 0.79s. A FLAT_Q test over
mostly flat content passes almost any block size once the gcd no longer
constrains it. That constraint was doing the selection. A periodicity proposal
fared no better: the fraction of edge energy at the best phase put k=2, 4 or 8
on top of true 25x and 15x grids. That is JPEG's 8x8 DCT blocks and 2x chroma
subsampling, not the art. So the gate's lossy 1.4% was counted by the same lax
test and is an upper bound, not a count. The discarded `_detect` is not kept,
and the prototype is not a probe.

**Two stale populations the probe found on the way:**

* **WebP is two codecs.** 83% of live WebP originals are VP8L, which is
  lossless (241 of 289 sampled, nearly all pixilart). All were treated as
  lossy. They went through the tolerant detector and a palette merge at
  `WEBP_MERGE`, so exact pixels had close shades merged. A proved 12x grid
  came back as k=1 when the tolerant test overshot to 24 and the colour guard
  threw the grid away. `clean._lossy` reads the codec chunk, including inside
  an animation frame.
* **7,771 rows parked by the error branch.** An unreadable file gets
  `clean_path = path` and is never retried. 6,708 PNGs share one
  `measured_at` (2026-09-18 19:54:27), and `restore` succeeds on them now.
  Another 19,225 GIF rows with `pixel_scale > 1` but `native_w = width` are
  not a bug: their keyframe montage happens to be the file's size.

**What was re-cleaned:** the 7,771 parked rows, all 30,722 live WebPs (the
lossy 17% among them are re-embedded for nothing, because SQL cannot read
the codec), and the `scan` rows. All were re-pended with `clean_path = NULL`
for the pipeline's clean lane. A parallel `pad clean` would race that lane
on the same `.tmp` file. The parked rows and WebPs went through one
`pad clean` with the pipeline stopped: 41,694 cleaned, 41,339 rewritten, and
124 failed back into the error branch, not yet read. The 23,187 `scan` rows
were left to the lane (39,735 clean rows pending at restart, 2026-09-28), and
each rewrite re-pends its `embed-image`.

**Not done:** the probe's residual as a stored "not really pixel art"
column. The lossless residual is 0 or not by construction, and the lossy
one is the lax test above, so there is no measured signal to store yet.
