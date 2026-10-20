## 92. Generator eval has no distribution metric, no memorisation check, no human read

* **Status quo** - [evaluation.md](../docs/generation/evaluation.md) checks
  each output alone: grid integrity, palette, prompt cosine, identity,
  `notpix`, alpha. Nothing asks whether the outputs *as a set* look like the
  corpus, whether a sample is a training image returned, or whether a person
  prefers one checkpoint to another. Palette discipline is "requested vs
  got" per prompt, never the colour-count distribution against the data.
* **Improvement** - four rows in the table, from an outside design review (2026-09-22):
  (1) **memorisation**: each sample's nearest training neighbour through
  `emb_image` and `dupes.chunk_sim`, reported as the share above the
  copy-level cosine § 13 measured, with the pair shown; (2) **FD on DINOv2
  features per resolution bucket**, on NN-upscaled outputs, with the sample
  count that makes it stable (≥5k per bucket, or the metric is noise);
  (3) **colour-count and native-size histograms** against the training set;
  (4) **a blind side-by-side** of two checkpoints on a fixed ~100-prompt set
  through the existing `/label` card machinery. Yardstick: each metric
  separates the first-phase checkpoint from the final one in the direction a
  person's side-by-side does; one that does not is dropped.
* **Code ready** - partial. (1) is the `dupes` loader and matmul as they
  are; (3) is `features` on outputs; (4) is `/label` with a new deck. (2)
  needs DINOv2 features, which `pad bench embed` already loads.
* **Time** - ~a day of work, in build step 5; the FD samples are card time
  the step already pays for.

**2026-10-19** - this entry is build step 2, not 5: `pad bench gen` does not
exist at all, so it carries the per-output table in
[evaluation.md](../docs/generation/evaluation.md) (grid integrity through
`clean` first, palette, prompt cosine, identity against real frame pairs,
`medium.notpix_of` on outputs, alpha) as well as the four rows above, and it
is built before 156 and 157 so their first checkpoint is measurable. Its
first yardstick before any model exists: the real held-out eval split scores
as pixel art on every row it should (grid integrity on real art is the
metric's ceiling).

**2026-10-20** - add a dithering row (evaluation.md): the owner's 5s dither
8x as often as the 2s-3s (§ 14jo), and a factorised sampler fails there as
speckle, not as a lower FD. The rate, a speckle share and the off-palette
midpoint share are each a few lines of numpy over native outputs
([dithering.md](../docs/generation/dithering.md)).
