## 93. There is no augmentation policy for the generator

* **Status quo** - nothing in [docs/generation/](../docs/generation.md) says
  what a training sample may be transformed into. The design's own example
  caption carries "facing left", so a naive horizontal flip teaches the
  wrong word; a random crop cuts a sprite's silhouette; a hue shift
  contradicts the colour words `attrs` wrote.
* **Improvement** - one section in the design, from an outside design review (2026-09-22):
  (1) **hflip** at 0.5, swapping left/right in prefix and prose, and never on
  rows whose caption or tags mention text/lettering; (2) **grid-aligned
  crops for scenes and tiles only**, never sprites; (3) **no synthetic
  palette swaps** - the recolour families in `variants` are real ones with
  their own pixels, sampled as members once entry 17 says whether a member
  needs its own caption. Yardstick: 200 augmented samples drawn from
  `sprite-core` and read by a person, with the caption-contradicts-image
  share ≤ the unaugmented rate on the same deck.
* **Code ready** - no; a doc section now, and a transform in the loader of
  build step 1.
* **Time** - ~30 min for the doc, ~2h plus a 200-card deck at build time.
