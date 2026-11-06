# 185. Discriminator guidance on the deploy sampler's noisy state, then distilled into the LoRA

* **Status quo** - the one-critic run's 56h EMA at c3s6 (s128_full56_retr_c3s6) is the baseline. 51h read DINO C2ST
  0.916, SigLIP 0.815, R@1 0.445, live-critic held-out sig 0.913 / pix 0.965 / full 0.960. Every route that moves the
  LoRA by a critic has stalled: the pull's gradient is a surrogate (todo/180), and the owner notes that best-image
  preference tuning (DPO-style) already failed, so arm A of 180 was not run.
* **Improvement** - DG (Kim et al. 2023, arXiv 2211.17091) adds grad logit d_t(x_t) of a real-vs-sampler classifier to
  every solver step. For an optimal d that is exactly the missing score, and nothing differentiates the sampler. In
  Iris's velocity it is v - w t/(1-t) grad logit (`pad.gen.dg`). Gate: per-step 5-fold AUC of real-noised against the
  sampler's x_t, on 128 training captions (`probes/dg_noisy_gate.py`). Yardstick: the same three benches as the
  baseline on scene128_retr. The live-critic held-out AUC and DINO C2ST must fall, with a CI, and R@1 must not drop.
  If it works, distil it DDO-style: regress the LoRA toward the guided velocity, refit the heads, repeat.
* **Code ready** - yes for the draw. `pad.gen.dg` (feats at trunk blocks 4/8, a logistic head per step, the `Guide`
  hook), `draw.dg` / `draw.dg_w` in deploy.toml, `tests/test_gen_dg.py`. Distillation: no.
* **Time** - ~5 h of card, queued behind the baseline draw (`scratchpad/dg.sh`). It runs the gate, then deploy draws
  with the traj heads and the fwd heads, then CPU benches beside them.

## Why the theory should hold here, and where it may not

* DG's Theorem 1: d/(1-d) = p_data_t / p_model_t, so grad log p_data_t = s_model + grad logit d. On x_t = (1-t) x0 + t eps,
  v = -(x + t s)/(1-t), so a score correction c is a velocity correction of -t/(1-t) c. The same mapping is in Feng et al.
  2025 (arXiv 2502.02150), Remark A.2. t = 1 is skipped, because the factor is infinite there and both densities are the
  same Gaussian.
* **Which fakes.** The theorem's p_model_t is the forward-noised finished fakes (fwd). Our sampler projects x0 onto a
  grid and palette and runs CFG, so its own states (traj) need not share that marginal. The gate fits both kinds and
  scores fwd heads on traj, and the chain draws both.
* **Gradient quality.** Verine et al. (arXiv 2503.16117) show that an overfit discriminator's value can be right while
  its gradient is wrong. Here a ridge-penalised linear head sits on smooth trunk features (FGM, arXiv 2410.19310: shallow
  flow-model tokens discriminate best). Their gradient-matching term is the next lever if the plain head moves logits but
  not the critics.
* **Pooling.** Mean and std over tokens may miss local texture, which is the pixel critic's tell. If pix stays at 0.96
  while sig falls, add a local statistic.

## Pixel art: the projection stays, and what it leaves DG to do

* **The sampler projects x0 at every step** (`pad.gen.solver`): onto the k grid (avg_pool, then NEAREST up) from t = 1,
  and onto a nearest-colour palette from t_fit 0.5, which Lloyd steps move until t_freeze 0.1. DG changes v, so it
  changes x0 = x - t v by +w t^2/(1-t) grad logit, *before* the projection. Nothing about this fights the theorem. A
  real x0 is grid-exact with its budget of colours, so the projection's image contains the data's support, and the
  grid half is the orthogonal projection onto it: the gradient's within-cell part is the part the data cannot have.
* **What DG can still move.** The cut sets how much it can move at each stage, so the expected effect is stage by stage:
  * Above 0.5, everything the grid keeps: layout, shapes, colour fields (x0 factor 0.5-2+).
  * From 0.5 to 0.1, the colour choice and, through the Lloyd mean, the palette itself.
  * Below 0.1 the palette is frozen and the x0 factor is under 0.011. DG then acts only by flipping pixels that sit
    on a boundary between two palette colours.
  So pixel-level tells set late (dither texture, isolated pixels) are mostly out of its reach. A pix AUC that does not
  move while sig falls reads this way, before it reads as pooling.
* **So snapping stays.** A linear head on pooled tokens is a distribution-level push and cannot make a draw
  palette-exact. The colour count is the prompt's budget (`palette.budget`), not something any score correction can
  change. A no-projection arm would ask DG to do the snap's job and confound every number with the baseline's. When
  the LoRA learns the guided velocity later, the projection stays at deploy as it does now.
* **The gate compares like with like.** The reals are snapped to `ncol_cap` as the trainer's are, upscaled NEAREST
  to the display grid, and noised with iid Gaussian noise. The trajectory's x_t is alpha * (projected x0) + t * z for
  the initial z, so the noise is iid as well. Iris's tokens cannot separate on noise statistics, only on the image
  under the noise.
* **Calibration is the adaptation that was missing.** 128 rows in 10,240 features separate perfectly, so a raw head's
  logit is overconfident, and at t near 1 (factor t/(1-t) ~ 100) it is fitted noise. `probes/dg_noisy_gate.py` now
  Platt-scales each head on its out-of-fold scores, so its logit estimates the log density ratio as the theorem needs.
  It also zeroes any step whose out-of-fold AUC interval reaches 0.5.

## Results

(pending: `logs/pad-job-dg.log`, `scratchpad/dg56/`, `scratchpad/iris_palsample/s128_full56_{retr_c3s6,dg_traj,dg_fwd}.bench.txt`)
