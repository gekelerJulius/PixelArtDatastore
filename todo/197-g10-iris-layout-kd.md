# 197. G10f's layout from Iris at the noisy end

Context: [coarse-to-fine.md](../docs/generation/palette-index/coarse-to-fine.md), the 2026-11-12 review of G10f,
point 1. Owner: later (2026-11-12), after the throughput fixes have run. Order (owner, 2026-11-12): REG (`REG=1`,
queue14), then the coarse stage (todo/198), then this; build it with the teacher's targets computed in their own pass
and stored,
so the student run does not pay an Iris forward a step.

* **Status quo** - G10f (30M, palette-index pointer head) learns layout from scratch: 0.43M windows at 130 min,
  ~4M in 24 h, where DiT-S/2 is still FID 68 at 102M samples and the shape-C student stalled at SigLIP 0.996-1.000
  with object coherence the whole gap (todo/174). G10's FD32 sat in a 42-50 band from 70 to 180 min on every arm
  while held-out CE kept falling; G10f's EMA at step 18,300 is FD32 40.3, held-out CE 1.068 (shuffled 1.090).
* **Improvement** - Iris as teacher at the noisy end: its E[x1] at t < ~0.5 (G10's convention, 0 = noise) mapped
  to slot posteriors through `lik`'s Gaussian and added as a CE term at weight w(t), w(t) from Iris's per-t bias
  measured first (the student's gate 3). Warm-starts from G10f. Yardstick: EMA FD32 and dino_auc at equal train
  time against the TREAD/cache run without the term, and the t-bins' noisy bands (0.0-0.5 model-wrong) below the
  no-KD run's.
* **Code ready** - no. `lik` exists (`scratchpad/g10e_flow.py`); Iris's sampler is `pad/gen/iris.py`. The term is
  ~40 lines; the per-t bias gate is a probe on ~300 held-out windows.
* **Time** - ~1 h of card for the gate; then a run, slower per step by one teacher forward (Iris is 70-105x the
  student per pixel), so the KD steps should be a sampled fraction.
