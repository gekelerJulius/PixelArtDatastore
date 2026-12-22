# 196. G10's palette-probability head, if the snap invents in-between colours

Context: [coarse-to-fine.md](../docs/generation/palette-index/coarse-to-fine.md), G10c.

* **Status quo** - G10b/G10c are Gaussian flows over Oklab colours with an MSE velocity loss, snapped to the scene's
  palette at the end. MSE predicts the mean of the plausible colours, so a cell that could be dark or light is
  pulled to a middle tone, and the snap can then pick a third palette colour that neither answer had. G10b's worst
  local tells (edge stat_gap, cooc_tv 0.228) fit that, and nothing has shown it is the cause.
* **Improvement** - a per-cell head of logits over the scene's palette slots for a and b (absent slots masked),
  trained with cross-entropy; the velocity is (E[x1] - x_t) / (1 - t) from the expected colour, as CDCD and
  Dirichlet flows do for categorical data. Net, conditioning and sampler stay. Yardsticks: the in-between rate below
  falls to the reals', cooc_tv and stat_gap fall, FD32 no worse at equal train time.
* **Gate run on G10b (2026-11-12, `probes/inbetween.py`)** - in-between rate real 0.0471 [0.0362, 0.0594], G10b cfg 1
  0.0506, cfg 2 0.0538, Iris 0.0422. Excess over the reals, bootstrapped over the 128 caption-paired rows: cfg 1
  +0.0035 [-0.0088, +0.0140], so at most +30% of the reals' rate; cfg 2 +0.0067 [-0.0051, +0.0176], at most +37%.
  A doubling is ruled out, a modest excess is not. Not booked; rerun on G10c's bench, and book only if its lower
  bound clears 0.
* **Gate passed on G10c (2026-11-12)** - in-between 0.0580 / 0.0634 at cfg 1 / 2; excess at cfg 2 +0.0163
  [+0.0048, +0.0263] = +35% of the reals' rate, lower bound above 0. G10c draws a coarse layout and fills it with
  speckle; the head is G10d.
* **Code ready** - yes, `HEAD=1` in `scratchpad/g10c_flow.py`; G10d (3 h) running 2026-11-12. The gate that booked it:
  Gate, CPU, on stored draws: the share of cells whose colour lies between two
  neighbouring cells' colours in L (strictly inside their range, all three distinct), drawn against real scenes.
  Only a clear excess over the reals books the run.
* **Time** - gate 30 min CPU; head ~1 h code, then a 3 h run on G10c's clock.
