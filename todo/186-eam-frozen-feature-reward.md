# 186. Efficient adjoint matching on a frozen-feature reward, from the distilled LoRA

* **Status quo** - the 56h EMA at 3 / 6 reads pixel_ens 0.651, SigLIP 0.636, DINO C2ST 0.925, R@1 0.375
  (todo/185). Every route that moved the LoRA by a critic failed, and each failure had one of two causes. Either
  the gradient was a surrogate (the pull, todo/180: four cuts), or the reward had a bad shape (scratch critics give
  adversarial gradients, and a caption-agnostic pooled head drops the prompt: DG, todo/185).
  docs/generation/rereading-the-last-results.md has the re-read.
* **Improvement** - DRL's reward (arXiv 2606.19162) is a linear head on frozen features, fitted on training reals
  against base draws. Its terms are pooled SigLIP, a projection term e(c).phi with e(c) the caption's SigLIP text
  vector, and DINOv2-S layers 3/6/9/12 with random Fourier features. That reward is optimised with EAM (arXiv
  2605.11480): X1 from a 10-step no-grad ODE of the base, X_t = noised X1, and a closed-form regression target. EAM
  does not differentiate the sampler, needs no VJP through the 3B model, and costs one base forward plus one reward
  gradient per sample. `probes/feature_moments.py` bounds one round. Matching the mean leaves SigLIP at chance (RBF
  0.545 [0.474, 0.618]) and DINO at RBF 0.743, so DINO needs the RFF terms or rounds.
  **Yardstick:** a refit head on the new draws (not the trained one) loses separation, and so do the held-out judges.
  Those judges are RBF/kNN SigLIP, DINOv2-B, pixel_ens and a fresh convnext critic. Each must fall with a CI, and R@1
  must hold within its CI. A linear SigLIP C2ST is no longer a judge once SigLIP is in the reward.
* **Code ready** - no. The parts exist: `distill.Teacher`'s park and swap (for the frozen base velocity), bench.py,
  dino_c2st, prompt_clip and feature_moments. To write: the reward fit (CPU, sklearn), and `pad/gen/eam.py`, which
  needs the X1 buffer, the closed-form adjoint in Iris's t convention, and EAM's weighting.
* **Time** - 1 h for the reward fit, CPU. Its gate is out-of-fold AUC on each term, plus best-of-8 picks moving the
  held-out judges. Then a half-day to write eam.py, a 1 h card smoke, and 3-4 h per round. Gated on the distillation
  (scratchpad/distill.sh) reaching the teacher within CI. Otherwise the base is the guided velocity, at three
  forwards per X1 step.

## Translating EAM into Iris's convention

EAM writes t = 1 for data, X_t = t X1 + (1 - t) eps. Iris writes x_t = (1 - t) x + t eps, so t_EAM = 1 - t_iris,
and Iris's v = eps - x is minus EAM's velocity. Their linear base drift is D(t) = (2Ct^2 - 1) / (t (2Ct^2 - 2t + 1))
with C = 0.51, and the adjoint is a(t) = exp(int_t^1 D) grad g(X1). The terminal cost's score comes from Tweedie on the
same forward: -X1 / (2C - 1) + X_t / (1 - t) - t v(X_t, t) / (1 - t) - beta grad r(X1). Their settings were LoRA
rank 32 on SD3.5-M, AdamW 1e-4, beta 2000, and w(t) = (1 - t)^0.9 / t^1.5 on the reward term. Check the sign of
every term against a 2-D Gaussian toy first: a tilt by a linear reward has a closed form there, which the test can
assert.
