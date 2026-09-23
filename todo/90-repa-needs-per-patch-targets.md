## 90. REPA needs per-patch targets; `emb_image` holds one pooled vector

* **Status quo** - [sprite-model.md](../docs/generation/sprite-model.md)
  calls "feed the stored `emb_image` vectors as the REPA target" the
  strongest structural advantage the store gives the sprite model. REPA
  aligns each patch of the DiT's hidden state to the encoder's feature *for
  that patch*; `emb_image` is SigLIP2's `pooler_output`, one 1152-d vector an
  image. A pooled vector serves REG's global-token term and nothing else.
  Caching the per-patch tokens is 729×1152 fp16 ≈ 1.7 MB an image - out of
  reach for a training set in the millions - and computing them on the fly
  at 61.5 img/s (§ 14v) makes the encoder, not the DiT, set the step time.
* **Improvement** - correct the doc before build step 5 relies on it, and
  decide between three options by a short bench rather than by argument:
  (a) REG-only with the stored pooled vector, (b) a small encoder
  (DINOv2-S / DINOv3-S, § 14dh already runs it) on the fly at native
  resolution, (c) a coarse cached patch grid (e.g. 4×4 pooled tokens, ~37 KB
  an image), (d) SigLIP2-NaFlex on the fly at the sprite's own aspect with a
  patch-aligned NN upscale - per-patch tokens that sit on pixel edges, and
  entry 94 measures whether that prep is the better encoder. Yardstick: FD-DINOv2 (entry 92) at a fixed step count for a
  small DiT on a 50k `sprite-core` slice, each option against no alignment;
  the winner is the cheapest option within 10% of the best.
* **Code ready** - no. The doc fix needs none; the bench needs build step 5.
* **Time** - 30 min for the doc correction; the bench is ~a day of card and
  belongs to build step 5, not before it.
