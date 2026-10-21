## 167. DDO: train the LoRA on its own samples, with MSE as the discriminator

* **Status quo** - the LoRA's x0 reaches its real's edge share as t -> 0 on
  real inputs (chain-r's ladder, gap -0.0009 at t = 0.02), yet its samples
  have 65-70% of the reals' detail and bench at pixel 0.610 / SigLIP 0.572
  (EMA30, § 14jx). Every loss so far graded the one-step x0 on real
  inputs, where nothing is wrong. None saw a sample.
* **Improvement** - Direct Discriminative Optimization (Zheng et al., ICML
  2025, arXiv 2503.01103). The discriminator is the likelihood ratio of the
  trainable LoRA against a frozen copy, read off their flow losses. With
  Δ = -(‖v_θ - v‖² - ‖v_ref - v‖²) on the same x_t, the loss is
  -log σ(βΔ) on reals and -α log(1 - σ(βΔ)) on the reference's own
  samples. Its optimum is p_data and its only term is MSE, so detail
  is what it removes from the samples' side, with no fight
  (docs/generation/detail-without-a-fight.md). Yardstick: pixel and SigLIP
  C2ST below EMA30's 0.610 / 0.572 with edge density up, on the best
  sampler from TODO 160's sweep.
* **Code ready** - partial. The trainer is `probes/iris_caption.py` and the
  adapter swap is `iris_palsample.py`'s AG. Missing: a guidance-free
  sample set from EMA30 (`ARMS=snap CFG=1`, saved with captions) and a
  `DDO=1` branch in the training step.
* **Time** - kill-gate ~2 h of card: 512 samples (~50 min), 1 h at
  α = 4, β = 0.05, one bench. Then an α/β grid and self-play rounds
  (fresh samples each round, each well under the LoRA's training time).
