# § 14ay. The "corrupted download" was reddit's preview, and the axis that finds the real thing is channel independence (2026-09-08)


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
