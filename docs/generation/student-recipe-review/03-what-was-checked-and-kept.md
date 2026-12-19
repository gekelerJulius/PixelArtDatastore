# What was checked and kept

previous: [What changed](02-what-changed.md) · part of [The student's training recipe, reviewed before the 48-hour
corpus run (2026-10-24)](../student-recipe-review.md) · next: [Pictures past 512 px (added the same
day)](04-pictures-past-512-px-added-the-same-day.md)

* **x-prediction with a v-loss and 1/t² weight, T_MIN 0.05.** This is JiT's argument: pixel space at patch 8 is
  high-dimensional, so predicting the clean image keeps the output on the data manifold. It is also what made our
  grid sharp at all (student-architecture.md).
* **REPA to DINOv3-B at block DEPTH//3, weight 0.5, the canvas in at 2x NEAREST.** These are REPA's (2410.06940)
  depth and weight. NEAREST enlargement is the medium's rule, and it lines the encoder's grid up with the tokens.
  Only the switch-off was missing.
* **TREAD 0.5, Muon, LR 2e-4 with 500 warm-up steps, CFG dropout 0.1, buckets of 32 px with a mask channel and
  axial RoPE.** None of these conflicts with a finding, and each was measured or argued in student-architecture.md.
* **Augmentation is flip only.** No colour jitter and no bilinear crop (CLAUDE.md). Right-angle rotation would make
  scenes stand on their side, which our data never shows, so it was left out.
* **The caption suffix is the style tag only.** `iris_caption.SIZE` is off in the corpus run, so no size line is
  written, which the first draft of this review got wrong. Iris's captions carry the same tag, so the student learns
  the conditioning the KD stage will hand it.
