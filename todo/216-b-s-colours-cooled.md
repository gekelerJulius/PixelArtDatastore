# 216. B's colours cooled: keep the gain, win back the colour statistics, and use the mechanism elsewhere

Measured in
[part 34](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/34-b-cooled-and-the-sampler-resweep.md),
rules 74 and 75.

* **Status quo** - B at temperature 0.3 (merge on) reads DINO 3.87 against 5.68 at 1.0, better on 4/4 seeds,
  held out too (3.85 against 5.45). Below about 0.5 struct, stroke and stat_gap turn worse: a cold draw loses the
  palette's rare colours. A's knobs that helped at B 1.0 (A temp 0.9, pow:3) tie or lose on top of it. The
  owner has not yet decided whether deploy takes `b.temp=0.3`.
* **Improvement** - In the order to run them. Each arm is read on seeds 100-400 paired against B 0.3 alone
  (`scratchpad/btemp2/btemp03.log`), then held out on 500-800 if it wins, guarded by struct and stat_gap.
  1. **Min-p instead of temperature.** Keep colours with p ≥ α·p_max, renormalise, draw at T 1 (α 0.1, 0.2, 0.4).
     It cuts the tail B is wrong in and keeps the close calls drawn, so rare colours that do win a region stay.
  2. **A cold draw that keeps the palette's shares.** The allow list gives each colour's share. Add a per-colour
     logit bias, updated each step from the shares drawn so far against the allowed ones (rule 30's tilt, at draw
     time). Target: DINO of T 0.3 with stat_gap of T 0.7 (0.20).
  3. **B revises its colours** (rule 49 for B). After the last step, re-read every region with the others known
     and recolour the ones B now gives below a threshold, at T 0.3. One extra pass; it fixes early commits made
     before the context around them was drawn.
  4. **Cool by step.** Cold for the first commits, warmer later (rule 70: the first commits fix the solution),
     or cold for large regions and warm for small accents.
  5. **Re-ask the upstream knobs at B 0.3** (rule 75): rp6 on 8 seeds, A cooled for the first 30% only (rule 14's
     old recipe), the scene prior's plan T, revise 0.2/0.4, A steps. b03more covers A steps, B steps and border.
  6. **Align the yardsticks** (rule 72): training evals and `eval.guarded` on merge on and the deploy B T, read once
     against the old setting on hold1 so the two series can be joined.
  7. **Best-of-k colourings.** One A layout, k colourings at T 0.5, the RGB critic picks. Cheap: B is 16 steps.
* **Results (b216, 2026-12-10)** - min-p 0.4 at T 1 ties T 0.3 on DINO with struct, stroke and stat_gap better; B
  revise 0.1 at T 0.3 wins DINO -0.15 ± 0.01 (4/4) at a struct cost; share 1 buys stat_gap 0.180 for +0.18 DINO.
  Table in part 34. b216b: revise 0.1 holds out (3.70, -0.15 ± 0.04, 0/4); with share 0.5 it reads 3.78 and
  stat_gap 0.172, the best balance; revise 0.05 -0.12. dino_probe moves 0.844 → 0.81-0.83 only. b216c: min-p 0.4 +
  revise holds out (-0.19 ± 0.09, 1/4) but noisier and lower struct: T 0.3 + revise 0.1.
* **Code ready** - `BDraw.temp`, `merge`, `steps`, `border`, `minp`, `share`, `revise` in `pad/gen/edgecol/draw.py`;
  `probes/palette/b_temp_calib.py`. Arm 4 (cool by step) still needs a few lines in `draw_b`.
* **Time** - Each arm is one 4-seed read, about 25 min of GPU; the list is one night.
