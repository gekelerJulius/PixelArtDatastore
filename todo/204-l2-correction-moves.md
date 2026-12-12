# 204. L2 correction moves: a mask plus a shift, then a gibbs fill

* **Status quo** - the ANY L2's gibbs sampler (queue48c) only changes cells one at a time. Moving a whole outline
  one cell over takes every cell on it, and each intermediate state is improbable: a half-moved line. So local MCMC
  mixes slowly exactly where structure is wrong. Its refine probe (from real cells, 2 sweeps) is the first number
  that says how badly.
* **Improvement** - a correction round in which the model outputs a mask of cells and one transform from a small
  set (shift by one cell in 4 directions, maybe mirror). The masked cells move together, and a gibbs round then
  fills the cells the move left empty. Owner's idea, 2026-11-15. Training data is free: take real cells, apply a
  random wrong move to a connected region (one SigLIP part, or a run of same-slot cells), and teach the model to
  predict the inverse mask and move. Yardstick: the ANY chain's struct_auc and stat_gap from real 4 px layouts
  against plain gibbs at equal draw time, and its x/y run ratio against the real 1.07.
* **Code ready** - no. It needs the ANY L2 (in `scratchpad/l2_ar.py`) and a mask + move head on top of it.
* **Time** - ~3 h of code, then a fine-tune of a few card hours warm-started from `l2any`. Only once ANY beats or
  ties raster and the hybrid or gibbs draws still show lines out of place.
