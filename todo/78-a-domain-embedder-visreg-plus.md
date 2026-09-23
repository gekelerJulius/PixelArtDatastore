## 78. A domain embedder: VISReg plus a SigLIP2 map

* **Status quo** — one embedder, SigLIP2 so400m, 7,385,472 vectors in
  `emb_image` (pre-dedupe; live is 7,115,340 after § 14ef). It is
  coarse-grained strong and fine-grained weak, and the gap
  is the whole case for this entry: right-vs-wrong caption AUC **0.978**,
  single-tag AUC **0.68-0.76** (`pad/finetune.py`'s docstring), suspects head
  **0.958**, and near-duplicate family retrieval **0.982 cat@1 / 0.989 mAP**
  on `--set variants` (500 images, 176 proved families, CPU, 38.8 img/min) -
  drawn from the pre-dedupe grouping, so it is a regression guard and needs a
  re-measure before it is quoted as a baseline (§ 14ef).
  Two supervised LoRA attempts on top of it have both lost: the family-positive
  fine-tune scored 0.429 [0.188, 0.679] on frame-vs-different against the base
  model's 0.536 - it learned "same drawing, different palette" -
  (docs/measured/duplicates.md § 14bl), and the suspects LoRA was -0.012 AUC
  [-0.027, +0.002] and killed at fold 0 of 5 (docs/measured/pixels-and-sheets.md
  § 14cv). Both had a label to memorise. Self-supervision over 7.12M live
  images does not.
* **Improvement** — train an embedder from scratch on the corpus with
  **VISReg + a map**, and beat SigLIP2 on the fine-grained probes it is weak
  at. VISReg (arXiv 2606.02572) is the current head of the VICReg -> SIGReg /
  LeJEPA (2511.08544) line: it keeps VICReg's per-dimension variance term for
  scale and replaces the covariance term with a Sliced-Wasserstein *sketch*
  against an isotropic Gaussian, so the embedding distribution itself is the
  thing regularised and euclidean distance is meaningful without a cosine.
  Its four terms, as published:

      L_pred   = (1/V) sum_i || mu_g - z_i ||^2         invariance
      L_scale  = (1/D) sum_j (1 - sigma_j(Z))^2         variance
      L_shape  = (1/K) sum_k || sort(Z~ w_k) - q_N ||^2 sketch, Z~ = Z/(sg(sigma)+eps)
      L_center = || mu ||^2

  with lambda 0.9 on a large set, component weights 1/1/1, K = 4096 slices
  (robust down to D/8), projection dim 256, effective batch 512, AdamW wd 5e-2,
  bf16, cosine schedule.

  **The map is not optional and not an ablation.** The owner has run plain
  VISReg and VISReg-with-an-anchor and the anchored version strictly wins; the
  literature agrees, in two shapes we can copy - a *static* map (S-JEPA /
  GMM-anchored JEPA, 2606.19398 and 2602.09040: fit a mixture once on frozen
  features, predict its **soft posteriors** by KL at masked positions, decaying
  weight, and the softness is the point because a hard cluster id collapses the
  boundary cases) and a *learned* map (Anatomy-Anchored Self-Supervision,
  2605.25402: distil a frozen foundation model through a small head). PDFs of
  all of these plus VICReg, LeJEPA, Weak-SIGReg (2603.05924), Gaussian Joint
  Embeddings (2603.26799), SiamJEPA (2607.04044) and hidden-layer
  self-distillation (2603.15553) are in `papers/`.

  **Plan the learned map first**, because its target already exists: 7.39M
  frozen SigLIP2 vectors are in `emb_image` and need no forward pass. A linear
  head g: R^256 -> R^1152 on top of the student, cosine loss against the stored
  vector for the same image, weight decaying to a floor rather than to zero
  (the anchor is a stabiliser for the whole run, not a warm-up). The static
  GMM map is the fallback and costs one k-means over the same vectors.

* **The augmentations decide this, and two of the obvious ones are wrong
  here.** Positives are augmented views of one image, BYOL-style, *not* family
  members - the family-positive attempt above is what that produces. The pool,
  for scale: 46,281 recolour families over 190,360 live images (§ 14ef), and
  2.56M images are still pending `sign`, so that is a floor. But
  **do not augment colour** and **do not horizontal-flip**: recolour is a kept
  facet that `variants.relation()` separates copy from recolour *on*, and
  facing/viewpoint is a facet `attrs` writes. An augmentation that destroys a
  facet trains the embedder to be blind to a column the corpus sells. Pick the
  set against `variants.SHARED` and the facet list: crop, scale (integer,
  nearest - this is pixel art), rotate 90, occlusion/cutout, palette *jitter
  within one hue* at most, noise, and cell-drop on sheets.

* **Yardstick, measured before the pass is booked.** A 200k-image slice, one
  epoch, then freeze and linear-probe out-of-fold on `facets.PROBES`, the
  suspects cards and `verify` triples. Require **+0.011 AUC** over SigLIP2 with
  the interval excluding zero - entry 49's visibility bar, the same one the two
  LoRAs failed. Family retrieval on `--set variants` is a **regression guard
  and not a discriminator**: it is at 0.982 of a ceiling of 1.0, so anything
  under ~0.98 means broken, and anything over it means nothing.
  Benchmark under a new name; `emb_image` is SigLIP2's table.
  **Not gated by the cheaper-looking version** - a VISReg term at 1-5% of
  `finetune.py`'s LoRA loss (an outside design review's shape). The supervised
  half of that loss is what lost twice (§ 14bl, § 14cv); a small regulariser
  on it failing would say nothing about a model with no label to memorise.
* **Code ready** — partial. `pad/embed.py`'s model registry takes a new name
  and `bench embed --set variants` scores it today; the augmentation set, the
  VISReg loss and the training loop do not exist. No new dependency: the sketch
  is a sort and a `scipy.stats.norm.ppf`.
* **Time** — a day of human work for the loss, the augmentations and the
  loader; ~6h of card for the 200k gate. The full run is only priced after the
  gate passes.
