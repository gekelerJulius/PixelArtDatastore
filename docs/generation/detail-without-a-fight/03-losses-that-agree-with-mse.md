# Losses that agree with MSE

previous: [Candidate causes in the sampler, with the published fix for
each](02-candidate-causes-in-the-sampler-with-the-published.md) · part of [Detail without a fight: where the Iris LoRA
loses it, and losses that agree with MSE](../detail-without-a-fight.md) · next: [Pixel-space caveats from the 2025-26
papers](04-pixel-space-caveats-from-the-2025-26-papers.md)

There are two families. Neither has a minimiser different from the data.

**(a) Reweighting MSE.** Any positive weighting of the squared error, by
time (`T_MU`, EDM, min-SNR) or by frequency in an orthonormal basis (DeCo's
DCT weights from JPEG tables, [Ma et al. 2025]), keeps E[x0 | x_t] as the
minimiser. It only moves finite capacity between noise levels or bands, so
it cannot fight MSE. The ladder says capacity on real inputs is not short,
so this family is demoted. It stays the right tool if a later ladder opens
at some t.

**(b) Objectives whose optimum is p_data, graded on the model's own
samples:**

- **DDO** ([Zheng et al. 2025]) defines the discriminator implicitly by the
  likelihood ratio between the trainable model and a frozen reference copy.
  Both start from the same weights. With per-sample
  Δ = −w(t)(‖v_θ(x_t) − v‖² − ‖v_ref(x_t) − v‖²), the loss is
  −E[log σ(βΔ) on reals] − α·E[log(1 − σ(βΔ)) on the reference's samples].
  - It is MSE turned into a classifier: be better than the reference on
    reals, worse on the samples. Whatever separates samples from reals, such
    as flat interiors, is what the gradient removes.
  - The generator *is* the discriminator, so there is no second network, no
    ODE backprop and no change at inference.
  - It works on a LoRA, with the reference being the frozen adapter (the AG
    swap already does this).
  - Reported: EDM ImageNet-64 FID 1.58 -> 0.97, each round under 1% of
    pretraining, CFG-free.
  - *Caveats:* α and β need a grid search (α 0.5-50, β 0.01-0.1). β < 1 can
    overshoot p_data. Large α can slightly weaken CFG-combined results. The
    gradient does not converge in one round, so it runs in self-play rounds
    of fresh samples. Reference samples are guidance-free in the paper.
- **DiffusionNFT** ([Zheng et al. 2025b]) is online RL on the forward
  process. Positive and negative samples, split by a reward, define the
  improvement direction inside a flow-matching loss. It is solver-agnostic,
  CFG-free and up to 25x FlowGRPO's efficiency. It needs a reward. Our
  critic's log-ratio is one, but a learned reward is hackable, so DDO is the
  cleaner instance of the same idea for "match the data".
- **Discriminator guidance** ([Kim et al. 2023]) trains a small
  time-conditioned real-vs-sample head after the fact. Its log-ratio
  gradient corrects the score to the data score at the optimum, and it
  needs no generator training. It shares DDO's sample set, but each
  sampling step needs a backward pass through the head's encoder.
- **CAFM** ([CAFM 2026]) post-trains a flow model with a discriminator
  on the velocity (a JVP). It is simulation-free and post-trained JiT and a
  6B text-to-image model. The discriminator is a copy of the generator with
  16 updates per generator step, which is out of reach on a 12 GB card at
  3B. Not planned.
- **DMD2 / ADD** (TODO 166) stay last: heavier, and they change the sampler.
