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
  needs its own caption. Yardstick: 200 rows from `sprite-anneal` and
  `scene`, each read augmented and plain as "caption contradicts image", with
  the paired difference's upper bound under +0.03 (`sprite-core` does not
  exist; the doc names the sets that do).
* **Code ready** - partial. The doc is written
  ([augmentation.md](../docs/generation/augmentation.md), 2026-09-28). It
  was sized by `probes/flip_words.py`: 19.8% of train-tier sprite captions
  name a side, mostly handedness, so every side word is swapped. 5.1% mention
  writing and are not flipped. Sheets are never flipped, because 58.7% of
  their captions list panels in an order a mirror reverses. The transform in
  the loader of build step 1 does not exist yet.
* **Time** - ~2h plus the paired 200-card read, at build time.
