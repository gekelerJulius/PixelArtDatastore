## 108. Calibrate the noun head on the human chip answers

* **Status quo** - entry 101's noun head is fit to qwen3-vl's P(yes) only.
  The owner's chip answers are the gate deck and nothing trains on them:
  2,743 answers, 1,409 of them yes, on 340 images and 227 nouns as of
  2026-10-01. That is about 12 answers per noun.
* **Improvement** - a per-noun bias and scale, shrunk toward one shared
  bias and scale, applied to the head's logit and fit on the human answers.
  It corrects the nouns where the teacher is systematically wrong. It is
  not a tower fine-tune: 2.7k answers would overfit a LoRA in a few hundred
  steps, and the 50k-row noun BCE moved held-out loss by only 1%.
  **Yardstick:** pair AUC on the chip deck under image-grouped 5-fold
  cross-validation. Every image is scored by a fit that never saw it, so
  the gate stays clean. It is compared paired against the uncalibrated head
  on the same vector (0.847 lin / 0.854 mlp on `emb_image`, ceiling 0.889)
  and adopted if the lower bound is above 0.
* **Code ready** - partial. `probes/content_chips.py judged` reads the
  answers, and `probes/content_distill.py` fits and scores the heads. The
  calibration and the grouped folds are not written.
* **Time** - ~1h of code and minutes of CPU. The vector is `emb_image`:
  the `pixel_content` gate was flat (§ 14fv). Run it after 115, which says
  whether the teacher's errors are worth correcting.

The number scales with images, not with answers per image. The 600-card
cohort is being extended to 1,000 (`content_chips.py --draw 400`,
2026-10-01). At around 1,000 images, a second, separately dealt deck can
become the held-out gate, and this one can become training data.

**2026-10-02, ruled out** - a per-noun bias and positive scale cannot reorder
a same-noun pair, so the yardstick reads the calibration as zero by
construction; it was not run. What can move the yardstick was measured
instead (§ 14gg): a logistic combiner over the head logit, wd and the
captioners' mentions, fit on the owner's chips under image-grouped 5-fold
CV, is +0.004 [-0.002, +0.011] over the head. With qwen3-vl's P(yes) added
it is +0.032 [+0.011, +0.052], which is entry 116.
