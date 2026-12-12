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
* **Improvement** - the finished draw's chroma matches the reals' and its colour count sits **at or a little below**
  theirs, never above, at no cost to the critics. The count target is one-sided on purpose (owner, 2026-11-07):
  the high-taste images are mostly few-colour, fewer colours lean toward clean pixel art, and more lean back toward
  Iris's photographic pretrain. So too few is the safe side to miss on, and a mild pull below the reals is wanted.
  Measured on 8,790 hand-scored `pref` cards, split by native area into thirds (2026-11-07): above 360 px a side
  the 4-5s use **half the colours** of the 1-2s (median 138 vs 271, log ratio -0.67 [-0.87, -0.45]); 122-360 px
  leans the same way, unbounded (35 vs 51, -0.38 [-0.97, +0.03]); below 122 px it flips (17 vs 10, +0.53
  [+0.47, +0.82]) - tiny 1-2s are often near-1-bit. So the pull below holds for scenes, the bench's size, and
  is not a rule for sprites: a taste-weighted count target is per caption and size, not one global scale.
  Yardsticks on the scene bench: chroma ratio median within +-10% of 1; per-pair log(colours_draw / colours_real)
  median in [-0.3, 0] and the share of draws above their real no higher than the current finish's; pixel_ens and
  SigLIP C2ST paired against the current finish, bounded (upper bound no worse than +0.01); the honeycomb still
  gone by eye on a sample sheet.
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

1. **Chroma first, it is independent** - done for hour 1: re-finished at 1.0, paired against 0.8, pixel_ens
   -0.022 [-0.041, -0.004], SigLIP -0.001 [-0.018, +0.017], DINO C2ST 0.970 -> 0.964, R@1 unchanged. So 1.0 for
   every distill draw from hour 2 (scratchpad/distill_2h.sh sets it); deploy.toml keeps 0.8 for cfg 3 until the
   student replaces the teacher there. 1.1 is the next arm, since raw was already 0.90x.
2. **Merge twins by shape, not by distance** - a twin's minority colour lives in thin seams *between* regions of
   its partner (the honeycomb); a ramp step owns a region of its own and borders colours on both sides of it in
   lightness. So merge a near pair only when the minority colour's pixels are mostly 1-px-wide lines whose
   neighbours are the partner (an erosion test with scipy.ndimage), and keep pairs that are blobs or that sit in
   a lightness order with a third colour. Arms: current dE 3, dE 3 + shape gate, dE 1.5, no twins; read the count
   distribution, the critics and the sheet. This is the cheap part and may be enough on its own. Because the target
   is one-sided, the shape gate only ever *adds* merges for twins; it never un-merges to raise a count, and a draw
   left above its caption's count after it gets the plain dE merge as before.
3. **Then let the model own it** (with the colour work that follows 186): the palette
   head already predicts candidates per caption. Teach it the count too - each caption's real colour count as a
   target, and `pick` taking that many - so the sampler projects onto a palette with no twins in it and the finish
   has nothing left to merge. The count loss is asymmetric (overshoot costs more than undershoot, e.g. a pinball
   loss at a quantile below the median), and the targets can be weighted by the taste score, so the head learns
   the few-colour end the owner prefers rather than the corpus mean. `ncol_scale` (0.8 of the caption's count) is
   already a pull below; it stays until the head replaces it. The transparent slot belongs in the same change (a palette
   index that means alpha 0,
   offered always or per caption). When the head's draws match the reals' count unfinished, `twins` is retired
   rather than tuned; step 2 is the bridge until then, not a second system to keep.
