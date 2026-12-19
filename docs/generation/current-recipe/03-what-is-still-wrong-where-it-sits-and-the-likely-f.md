# What is still wrong, where it sits, and the likely fix

previous: [The current best model ("W",
`scratchpad/iris_x0_ddo/last.pt`)](02-the-current-best-model-w-scratchpad-iris-x0-ddo-la.md) · part of [The current
recipe: data, model, loss, sampler, and what is still wrong (2026-10-23)](../current-recipe.md) · next: [Does Potts
flatten the drawing? (measured 2026-10-23)](04-does-potts-flatten-the-drawing-measured-2026-10-23.md)

### A. SigLIP still tells the fakes apart (0.81): the main problem

* **What it looks like:** its surest fakes are flat, vector-illustration figures; people and portraits are worst.
* **Where:** at **high t**, in composition and content, not in the final pixels.
  * Sampled from a real noised to t 0.5, the detail comes back: the low-t half can draw it, the high-t half does not
    plan for it.
  * It is in **every seed**: picking the best of 4 seeds by SigLIP itself only reaches 0.754
    (past-ddo.md, "(c)'s gate"), so no sampler trick or selection closes it. The model has to change.
  * Base Iris's prior is a clean illustration look, and the LoRA has not pulled far enough from it.
* **Ruled out:** further DDO rounds, adversarial tuning on a DINO critic (ADT), a critic on Iris's own
  tokens, frozen DINO/CLIP rewards, guidance intervals, autoguidance, epsilon scaling.
* **Next, in queue order:**
  1. ~~LoRA scale x1.3 / x1.6 at sampling~~: closed 2026-10-23. Extrapolating the delta overshoots into
     speckle, not detail: x1.3 read SigLIP 0.897 / pixel 0.842 / named 0.865 (edge share 0.40 and isolated
     pixels 0.16 against the reals' 0.19 / 0.04), x1.6 0.991 / 0.973 / 0.959 (`scratchpad/chain_scale.sh`).
  2. `T_MU 0.5`: training steps moved toward the noisy levels where the gap is decided; one LoRA is
     known to be short of capacity there (Glance, arXiv 2512.02899).
  3. Train longer: under one epoch so far, and no run with EMA has gone long. Six hours with hourly
     snapshots says whether it keeps paying.
  4. If those climb and stall: more data (pref >= 3.5 is 72k rows, 2.8x), and more capacity at high t
     (rank 256, a separate high-t LoRA, or unfrozen final blocks; TODO 164).

### B. The pixel and named-stats critics still see a difference (0.58 / 0.78)

What is left is mostly luminance high frequency (0.125 against the reals' 0.151) and dithering
(0.0016 against 0.0052). Saturation and soft gradients were fixed by chroma x0.8 and Potts. The
detail half shares A's cause, so A's fixes should move it; a post-process cannot add detail that was
never drawn. See below for what Potts itself costs.

### C. Too little variety (recall 0.70 against 0.83)

CFG 3 plus style guidance at 6 pulls each sample toward the typical drawing for its caption. Lower
guidance (CFG 2 / style 4) and CADS are measured in chain-af. The deeper fix is a stronger model that
needs less guidance.

### D. Dithering is followed weakly

A third of "dithered" prompts get it. 20% of the training captions carry the tag, so this is mainly
undertraining, and longer training is the lever; the style guidance is already the sampler's.

### Already solved, and kept

The exact grid (native-grid training, x4 NEAREST), the exact palette at the requested count (fit and
snap), crisp edges (Potts), and prompt following at the reals' level. What remains is the model's
detail and content prior, which is training, not sampling.
