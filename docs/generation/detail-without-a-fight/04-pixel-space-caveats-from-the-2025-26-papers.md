# Pixel-space caveats from the 2025-26 papers

previous: [Losses that agree with MSE](03-losses-that-agree-with-mse.md) · part of [Detail without a fight: where the
Iris LoRA loses it, and losses that agree with MSE](../detail-without-a-fight.md) · next: [The order](05-the-order.md)

- JiT ([Li & He 2025]) shows noise- and v-prediction failing on
  high-dimensional pixel patches, where x-prediction does not. Iris predicts
  v on 16 px patches of a 4x image, whose content lies on a far smaller
  manifold. This is a reason v-prediction could spend capacity on noise,
  but the ladder says it is not the binding limit here.
- TODO 157's from-scratch design already uses x-prediction, and DeCo's
  split of a DiT plus a pixel decoder is the same shape as TODO 163's
  hybrid.
- SD-πXL ([SD-πXL 2024]) is the one paper on palette-constrained
  generation. It optimises an H×W×n palette-logit grid with Gumbel-softmax
  under score distillation. It is per-image optimisation, not a sampler, so
  it is a reference for 163's discrete output rather than a replacement.
