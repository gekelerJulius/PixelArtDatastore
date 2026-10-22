## 170. ADT: adversarial tuning on the sampler's rollouts, with a frozen DINOv2 critic and the flow loss kept

* **Status quo** - on drawn128, W (DDO round 1) reads SigLIP 0.827, pixel 0.603, named-stats
  0.799 and recall 0.725 against a floor of 0.833. DDO self-play is closed: the fake term
  saturates at tau 1e-3 and at 5e-3 alike (docs/generation/past-ddo.md).
* **Improvement** - (b) first: ADT-style tuning (arXiv 2504.11423). The 20-step Euler rollout
  starts from a noised real at t_s >= 0.3 and keeps the gradient through 3 random steps. The
  output is palette-snapped with a straight-through estimator and judged by spectral-norm heads
  on frozen DINOv2-S layers 3/6/9/12 under a hinge loss. The adversarial gradient is rescaled to
  0.5x the MSE gradient's norm. Kill-gate passed: a linear probe on those features separates W's
  fakes at 0.964 [0.950, 0.976], with rho +0.67 to the SigLIP probe (`probes/dino_c2st.py`).
  Yardstick: SigLIP and pixel C2ST on drawn128 down from 0.827 / 0.603 with recall held at
  0.725 or above. DINO is the critic being trained against, so it is never one of the scoring
  critics. (a), discriminator guidance at sampling (Kim 2023), stays behind it.
* **Code ready** - yes: `ADT=1` in `probes/iris_caption.py`, run by `scratchpad/chain_adt.sh`
  (chain-aa, 2026-10-22).
* **Time** - 2 h of card plus 25 min of sampling; the drawn128 score is ~15 min of CPU.
