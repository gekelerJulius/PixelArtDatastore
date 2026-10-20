# § 14jp. A continuous flow draws an ordered dither without help; the multi-scale tone loss (D1) makes it worse (2026-10-20)

Gate 0 of [the first approach](../../generation/first-approach.md), and
[dithering](../../generation/dithering.md)'s gate 1 with the continuous arm
added. A dither at mid tone is a 50/50 marginal at every pixel, and the
phase is decided jointly. dithering.md predicted that a sampler drawing
pixels independently speckles, and that a continuous ODE breaks the phase
once and the rest follows.

**Setup.** `probes/dither_flow_toy.py`, CPU only. The task is a 32x32
two-colour image whose local density follows a smooth tone field. The truth
is a Bayer 4x4 dither of the field at one of 16 random phases. Each arm is
the same small conv U-Net conditioned on the field, trained for 3,000 steps
at batch 64:

* `flow-ce`: flow matching with a Bernoulli readout trained by CE, whose
  expectation drives the ODE; 32 Euler steps; threshold at t = 0. This is
  the recipe;
* `flow-ce+d1`: the same, plus box 2/4/8 tone MSE (weight 10) on
  straight-through Gumbel samples at t < 0.2;
* `flow-mse`: the stock head, x-prediction under MSE;
* `mask-S`: masked discrete diffusion, random order, cosine schedule, S
  steps. S = 1 is a factorised head sampled in parallel.

Each arm draws 512 samples on fresh fields. *vocab* is the share of 4x4
windows that occur in 4,096 held-out truth draws (379 distinct codes).
*tone4* is the MSE of the 4x4 box mean against the field, as a multiple of
the truth's own. Three seeds, each about 18 min on 12 E-cores (four arms in
parallel at three threads each).

| arm | vocab, seeds 0/1/2 | mean | vs flow-ce [95% t-CI, 3 seeds] | tone4 / Bayer |
|---|---|---|---|---|
| truth (Bayer) | 1.000 | 1.000 | | 1.0 |
| independent Bernoulli | 0.103 / 0.102 / 0.099 | 0.101 | | 12.7-12.8 |
| threshold (banding) | 0.874 / 0.875 / 0.874 | 0.874 | | 93 |
| **flow-ce** | 0.751 / 0.740 / 0.774 | **0.755** | | **2.8-3.0** |
| flow-ce+d1 | 0.668 / 0.683 / 0.691 | 0.681 | **−0.074 [−0.112, −0.037]** | 4.1-4.9 |
| flow-mse | 0.738 / 0.748 / 0.742 | 0.743 | −0.012 [−0.062, +0.037] | 3.1-3.3 |
| mask-1 | 0.097 / 0.091 / 0.089 | 0.092 | | 14.4-15.5 |
| mask-4 | 0.530 / 0.515 / 0.518 | 0.521 | | 6.1-7.3 |
| mask-16 | 0.721 / 0.723 / 0.713 | 0.719 | −0.036 [−0.092, +0.020] | 3.3-3.9 |
| mask-64 | 0.760 / 0.766 / 0.747 | 0.758 | +0.003 [−0.065, +0.070] | 2.8-3.5 |

(Banding scores high on vocab because flat windows are truth windows at
the field's ends; its tone4 is 93x.)

**The continuous route does not speckle.** flow-ce's windows are truth
windows 0.755 of the time, against 0.101 for independent draws at the same
marginal, and its tone sits at 3x Bayer's.

**Masked diffusion speckles exactly as predicted at few steps.** At one step
it is independent Bernoulli (0.092). It only reaches the flow's 32-step
quality at 64 steps. On a 256² native image that is a step count, not a
free lunch.

**D1 costs, in every seed.** The tone loss on samples lowered vocab by 0.074
[−0.112, −0.037] and raised tone4 by about half. The likely reason is that
a box-mean match is satisfied as well by noise at the right density as by
an ordered pattern, and at weight 10 it pulls toward the former. So the
kill-gate's condition ("if the continuous route speckles, D1 or D3 becomes
required") is not met. D1 comes out of gate 4's default arms, and would
come back only with a weight sweep if gate 4 shows speckle.

**What this toy cannot say.** It is binary, so it cannot test the reason the
recipe picks CE over MSE: a 2-level error among 256 levels. flow-mse tying
flow-ce within ±0.06 vocab is expected here and says nothing about gate 3.
The 3-seed t-intervals are wide (df = 2), so the mse and mask-64 ties are
"no difference larger than ~0.065", which is nine-tenths of what D1 cost.
