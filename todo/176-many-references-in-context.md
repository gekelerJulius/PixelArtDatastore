## 176. Many references in context: draw a new scene from up to 8 retrieved reals

* **Status quo** - PLAN 1 h (one retrieved pick, handed over as its florence2 text) is pixel 0.612 /
  SigLIP 0.651 on `scene128`, the best SigLIP on file. Gate R0 (`probes/multiref.py`) says the set
  of up to 8 text-retrieved neighbours carries more of the target than any one pick (8-mean image
  cos 0.875 against PLAN's pick 0.802, and above the oracle best single member in 95% of prompts).
  It also says averaging that set goes to the typical image, not off the manifold. No reference
  pixels have ever been a condition; the image plan was only an SDEdit start.
* **Improvement** - Iris LoRA with up to 8 reference images as clean patch tokens at RoPE frames
  1..k, trained on self-supervised kNN sets (copies banned, k ~ 0..8, per-phrase sets for
  combinations), drawn from text retrieval at threshold 0.143. Yardstick: 1 h against PLAN 1 h,
  SigLIP 0.05 under 0.651 at held pixel **and** novelty share ≥ 0.9 within 0.1 of the reals' 0.383
  ([multiref-and-tokens](../docs/generation/multiref-and-tokens.md)). Also gives the owner's
  "give it a few reference images" feature.
* **Code ready** - partial: retrieval (`plan_prompts.py`, `multiref.py`), stored vectors, the LoRA
  trainer and bench exist; the reference-token forward, the kNN-set dataset and the drawing path
  are to write (~a day).
* **Time** - ~1 day of code, then 1 h train + 1 h draw/bench of card.
