## 105. A nonlinear content head: predict the caption's subject from `emb_image`

* **Status quo** - § 14fd ruled out a *linear* content span. The ridge
  `emb_image -> stripped merged caption vector` reaches held-out cos 0.7277
  against a 0.5653 shuffled floor, with a flat learning curve (+0.0026 from 80k
  to 220k rows), and every span of it ties random on KnownWorld and neighbour
  material. The flat curve means linear capacity is saturated. It says nothing
  about a nonlinear head, and the ridge's own prediction `X Wᵀ` was never
  scored as an embedding.
* **Improvement** - an MLP head f (1 and 2 hidden layers, width 2048, cosine
  loss) on § 14fd's cached pairs, with a shuffled-target MLP and the ridge as
  controls (owner, 2026-09-28). f(X) is a vector per image, not a span, so it
  also gives a subject to the images `merged` never reached.
  **Yardstick:**
  1. Held-out cos must clearly beat 0.7277. This is the kill-gate.
  2. On § 14fd's reads, with f(X) used as-is or blended as `X + α·f(X)` for
     α in {0.5, 1, 2}, it must beat the stored vector past § 14fd's bounds
     (+0.067 KnownWorld cat@1, +0.055 neighbour material) and beat the
     shuffled head.
  Eval images are excluded from training, and so are neighbour-pool images,
  or a memorised caption would score as retrieval.
* **Code ready** - partial: `probes/content_ridge.py`'s strip, split and text
  cache, and `probes/content_eval.py`'s reads. New: `probes/content_head.py`.
* **Time** - ~2h of work and ~20 min of card, with the pipeline stopped.

**Outcome (2026-09-28): ruled out, § 14fe.** mlp1 beats the ridge by +0.0160
[+0.0157,+0.0162] held-out cos (0.7435), which passes gate 1. Gate 2 fails:
no head arm, alone or blended, beats the stored vector. The bounds are
≤ +0.029 on KnownWorld cat@1 and ≤ +0.041 on neighbour material (≤ +0.060
for the ridge's `X Wᵀ`), and the shuffled head ties every arm.
