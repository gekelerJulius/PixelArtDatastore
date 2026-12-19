# 205. Exposure bias in the 64 px pixel model: SELF, then the kept ideas

* **Status quo** - free-running 64 px scene draws lose 16-27% of the reals' colour changes in the bottom half, with
  real plans too, while held-out CE is lower there than at the top: exposure bias. DINO probe 0.98, CLIP probe 0.97
  (real vs real about 0.53); more data and re-planning did not move them.
* **Improvement** - draws that keep the reals' detail down the raster. Yardstick: dino_probe and clip_probe at the
  full eval, the prefix arm's bottom-quarter changes against the reals' (`probes/palette/prefix_rows.py`), lone1 not
  above the reals'.
* **Code ready** - `SELF` and the prefix arm run (queue83; queue84 draws the guess pixel by pixel). Staged in
  `scratchpad/l4_ar.new.py` and `scratchpad/queue85.sh`: a suffix guessed in two passes, then few true rollouts
  ([07,
  staged](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/07-exposure-bias.md#staged-a-draws-drift-without-a-draws-cost-queue85)).
  The ranked ideas
  after it, each with its cheap check, are in
  [07-exposure-bias](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/07-exposure-bias.md#ideas-kept-for-later-ranked-2026-11-17):
  a two-pass sample, a refine pass with random picks, future-DINO alignment, best of N, a temperature ramp.
* **Time** - 2-4 h of card per step to read the first minis, 6-8 h to a full verdict.

**2026-11-18:** professor forcing (queue100-102) found nothing to correct. queue103 runs A, the pixel head reading the
four whole drawn blocks around its own (`WIDE=1`). Behind it are the fine-plan oracle and the head reading fine
codes, both in [08](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/08-the-head-s-view.md).
