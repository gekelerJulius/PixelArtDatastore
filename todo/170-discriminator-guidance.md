# 170. ADT: adversarial tuning on the sampler's rollouts, with a frozen DINOv2 critic and the flow loss kept

* **Status quo** - on drawn128, W (DDO round 1) reads SigLIP 0.827, pixel 0.603, named-stats
  0.799 and recall 0.725 against a floor of 0.833. DDO self-play is closed: the fake term
  saturates at tau 1e-3 and at 5e-3 alike (docs/generation/past-ddo.md). (b) ran 2 h and moved
  nothing: SigLIP 0.827, pixel 0.593, recall 0.693. Its online critic never got past 0.61 token
  accuracy (past-ddo.md, "ADT, 2 h from W"). (d)'s kill-gate failed: linear probes on Iris's own tokens read 0.931 at
  best against DINO's 0.964, with rho +0.13 to SigLIP within fakes against DINO's +0.29 (past-ddo.md, "(d)'s gate").
  (c)'s resample gate failed too: the best frozen head's best-of-4 pick moves SigLIP 0.820 -> 0.794, a quarter of what
  SigLIP's own pick buys (0.754), and six DINO/CLIP sizes agree (past-ddo.md, "(c)'s gate"). All four arms are closed;
  the gap sits in every seed and has to come from training.
* **Improvement** - (b), done and flat: ADT-style tuning (arXiv 2504.11423). The 20-step Euler rollout
  starts from a noised real at t_s >= 0.3 and keeps the gradient through 3 random steps. The
  output is palette-snapped with a straight-through estimator and judged by spectral-norm heads
  on frozen DINOv2-S layers 3/6/9/12 under a hinge loss. The adversarial gradient is rescaled to
  0.5x the MSE gradient's norm. Kill-gate passed: a linear probe on those features separates W's
  fakes at 0.964 [0.950, 0.976], with rho +0.67 to the SigLIP probe (`probes/dino_c2st.py`).
  Yardstick: SigLIP and pixel C2ST on drawn128 down from 0.827 / 0.603 with recall held at
  0.725 or above. DINO is the critic being trained against, so it is never one of the scoring
  critics. (a), discriminator guidance at sampling (Kim 2023), stays behind it.
  (c), if ADT's jointly trained critic games or stalls: DRL (arXiv 2606.19162). It fits a
  linear head on frozen DINOv2 once, on data against base samples, so its logit estimates
  log q/p_base. It then uses that logit as the reward for KL-regularised adjoint matching
  (lambda 10, R1 on reals, no CFG in training). Guidance-free FID on SiT goes 9.38 -> 2.62, and
  DINOv2 beats SigLIP and Inception as the feature space. Its kill-gate needs no training:
  resample N seeds per drawn128 prompt by exp(logit), with the head fitted on reals outside
  the bench, and see whether SigLIP and pixel C2ST move. If they do not, the reward is not
  aimed at the gap.
  (d), if (c)'s gate moves SigLIP but a fixed head is too weak to train against, or if it does
  not: the critic FAIL (arXiv 2602.12155) found strongest for pathwise updates, heads (LayerNorm +
  spectral-norm linear) on the flow model's own intermediate tokens, text-conditioned, its own
  LoRA on the frozen Iris base, fed FAIL-PD's one-step x0 from a renoised rollout rather than
  ADT's 3 kept steps (which sat at 11.77 of 11.86 GB). CAFM (arXiv 2604.11521) lands on the same
  critic independently: D is a copy of G with RMSNorm (LayerNorm spiked its gradients), and the
  guidance-free FID on SiT goes 8.26 -> 3.63. Its own update, a JVP through a second 3B model with
  16 D steps per G step (4.8x FM's cost per epoch), does not fit the card. Its hyperparameters do
  carry over: least-squares loss, Adam betas (0, 0.95), a centering penalty of 1e-3, and D LR 5e-5
  diverged where 1e-5 held.
* **Code ready** - yes: `ADT=1` in `probes/iris_caption.py`, run by `scratchpad/chain_adt.sh`
  (chain-aa, 2026-10-22).
* **Time** - 2 h of card plus 25 min of sampling; the drawn128 score is ~15 min of CPU.
