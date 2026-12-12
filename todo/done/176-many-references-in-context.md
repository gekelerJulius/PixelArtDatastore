# 176. Many references in context: draw a new scene from up to 8 retrieved reals

* **Status quo** - **Done, ruled out as a route to the floor (2026-10-30)**: R2 trained on the sampler's own
  text-retrieved sets and reads SigLIP 0.747 (PLAN 0.651), pixel 0.563 and R@1 0.859, both the best on file. The
  mismatch explained the prompt-following loss and not the realism loss, so R stays only as a reference-image feature on
  R2's recipe (multiref-and-tokens.md § R2 result). Earlier: **R1 failed (2026-10-29)**: the R1 LoRA reads SigLIP 0.730
  with 8 references
  and 0.663 without them (PLAN 0.651), multiref-and-tokens.md § R1 result. The likely cause is kNN-image
  references in training against text-retrieved ones at sampling, so the next arm trains on `retrieve()` sets.
  Before R1: PLAN 1 h (one retrieved pick, handed over as its florence2 text) is pixel 0.612 /
  SigLIP 0.651 on `scene128`, the best SigLIP on file. Gate R0 (`probes/multiref.py`) says the set
  of up to 8 text-retrieved neighbours carries more of the target than any one pick (8-mean image
  cos 0.875 against PLAN's pick 0.802, and above the oracle best single member in 95% of prompts).
  It also says averaging that set goes to the typical image, not off the manifold. No reference
  pixels have ever been a condition; the image plan was only an SDEdit start.
* **Improvement** - Iris LoRA with up to 8 reference images as clean patch tokens at RoPE frames
  1..k, trained on self-supervised kNN sets (copies banned, k ~ 0..8, per-phrase sets for
  combinations), drawn from text retrieval at threshold 0.143. Yardstick: 1 h against PLAN 1 h,
  SigLIP 0.05 under 0.651 at held pixel **and** novelty share ≥ 0.9 within 0.1 of the reals' 0.383
  ([multiref-and-tokens](../../docs/generation/multiref-and-tokens.md)). Also gives the owner's
  "give it a few reference images" feature.
* **Code ready** - yes, minus per-phrase sets: `probes/iris_refs.py` (the frame-indexed forward,
  pixel-exact fit to `REF_TOKENS`, kNN sets, the bench's retrieval), `REFS=k` in `iris_caption.py`
  and `iris_palsample.py`. The gate is queued behind the rank gate as `scratchpad/r1.sh`.
* **Time** - 1 h train + ~1 h draw/bench of card, queued.
