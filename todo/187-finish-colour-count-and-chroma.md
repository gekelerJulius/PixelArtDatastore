# 187. The finish's colour count and chroma, for the distilled sampler

* **Status quo** - the finish (pad/gen/finish.py) was tuned on CFG 3 draws and runs unchanged on the cfg 1
  student. Over the 128-image scene bench (2026-11-07, distill hour 1, matched pairs):

  | | colours p25 / p50 / p75 | chroma / matched real (median) |
  |---|---|---|
  | reals | 15 / 34.5 / 132 | 1.00 |
  | student raw (palette-projected, before the finish) | 13 / 48 / 121 | 0.90 |
  | student finished | 12 / **23** / 43.5 | **0.72** |
  | teacher 3/6 raw | 13 / 49 / 126 | 1.21 |
  | teacher 3/6 finished | 12.75 / 28.5 / 66.75 | 0.96 |

  Two separate losses. **Chroma**: x0.8 was set against CFG's 1.2-1.5x over-saturation; the student is already
  under before it, so the finish mutes it (72% of draws below their real). **Count**: `twins` at dE 3 merges every
  near colour, so a busy real's gradients and AA ramps (p75 132) cannot be drawn - the raw draw's spread was
  already close to the reals' and the finish halves its upper half. By eye the student also keeps a faint honeycomb
  of 1-px cell outlines in flat areas, which is the artifact `twins` exists to remove, so dropping it is not free.
* **Improvement** - the finished draw's colour-count distribution and chroma ratio match the reals' at no cost to
  the critics. Yardsticks on the scene bench: median per-pair log(colours_draw / colours_real) and chroma ratio
  within +-10% of 0 / 1; pixel_ens and SigLIP C2ST paired against the current finish, bounded (no worse than
  +0.01 upper bound); the honeycomb still gone by eye on a sample sheet.
* **Code ready** - partial. `scratchpad/refinish.py` (session scratch, promote to `probes/` if a number from it is
  quoted) re-finishes a draw dir's `raw_pal` with sampler overrides and needs no card; the chroma 1.0 arm of hour 1
  is queued as the first measurement. The palette head (pad/gen/palette.py, palhead_train.py) exists but is trained
  only for cover, not for how many colours a caption should use.
* **Time** - steps 1-2 are CPU re-finishes of stored draws, an hour each; step 3 is a palette-head run on the card,
  after 186.

## The trade-off and the plan

The merge is doing two jobs with one threshold: removing k-means **twins** (two centres for one colour, which draw
the thin contour lines and honeycomb) and, as a side effect, removing **ramps** the reals do use (shading steps,
AA, dithered gradients a few dE apart). A lower dE keeps ramps and lets twins back; a higher one does the opposite.
The way out is to stop telling them apart by distance and use what separates them:

1. **Chroma first, it is independent** - re-finish at 1.0 (queued), and 1.1 if 1.0 is still under. It changes no
   count. Whatever wins goes into the deploy recipe for every later distill draw.
2. **Merge twins by shape, not by distance** - a twin's minority colour lives in thin seams *between* regions of
   its partner (the honeycomb); a ramp step owns a region of its own and borders colours on both sides of it in
   lightness. So merge a near pair only when the minority colour's pixels are mostly 1-px-wide lines whose
   neighbours are the partner (an erosion test with scipy.ndimage), and keep pairs that are blobs or that sit in
   a lightness order with a third colour. Arms: current dE 3, dE 3 + shape gate, dE 1.5, no twins; read the count
   distribution, the critics and the sheet. This is the cheap part and may be enough on its own.
3. **Then let the model own it** (with the colour work that follows 186): the palette
   head already predicts candidates per caption. Teach it the count too - each caption's real colour count as a
   target, and `pick` taking that many - so the sampler projects onto a palette with no twins in it and the finish
   has nothing left to merge. The transparent slot belongs in the same change (a palette index that means alpha 0,
   offered always or per caption). When the head's draws match the reals' count unfinished, `twins` is retired
   rather than tuned; step 2 is the bridge until then, not a second system to keep.
