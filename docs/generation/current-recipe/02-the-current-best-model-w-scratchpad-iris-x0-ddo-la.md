# The current best model ("W", `scratchpad/iris_x0_ddo/last.pt`)

previous: [Overview](01-overview.md) · part of [The current recipe: data, model, loss, sampler, and what is still wrong
(2026-10-23)](../current-recipe.md) · next: [What is still wrong, where it sits, and the likely
fix](03-what-is-still-wrong-where-it-sits-and-the-likely-f.md)

### Data in

| What | How much, what form |
|---|---|
| Images | 26,218 live, lossless rows that the owner's taste model scores >= 4, 64-192 px, on their **native grid** (`clean` restores it: one pixel is one art pixel) |
| Captions | one Qwen3-VL caption each; its last paragraph is a **style line** ("dithered shading, ... at most 16 colours") |
| Into the model | each image enlarged **x4 with NEAREST**, so one 16 px Iris patch is 4 x 4 art pixels; trained whole, never cropped, so the caption describes what the model sees; left-right flips only |
| Held out | the trainer's 64 eval rows; the long run also holds out drawn128's reals (`HOLD`) |

### Model

* **Base:** Iris-3B, a text-to-image diffusion transformer that works directly on pixels (no VAE). Frozen.
* **Trained:** a rank-64 LoRA on top, the caption-embedding refiner included.
* **Task:** flow matching. Given the image mixed with noise at level t and the caption, predict the
  direction back to the clean image. High t (mostly noise) decides composition and content; low t
  decides edges, texture and dithering.

### Loss, in three one-hour stages (`probes/iris_caption.py`)

1. **Caption stage:** flow-matching MSE, t from a logit-normal around 0.5, the caption dropped to
   empty on 10% of steps so guidance has an unconditional branch.
2. **x0 + detail:** the same MSE, plus an edge-density term. It compares the edges of the clean image
   the model predicts against the real one's in 8 px windows on the native grid (`DETAIL=map`,
   `EDGE=0.5`), only below t 0.5, where a sharp prediction is attainable. It exists because MSE
   alone predicts the *average* plausible drawing, an average of textures is flat, and seven times
   the steps under MSE alone drew fewer edges. An EMA of the weights is kept.
3. **DDO** (Direct Discriminative Optimization): a frozen copy of stage 2 draws 512 samples, and the
   "discriminator" is how much better the new model reconstructs an image than the copy does. The
   loss pushes it up on reals and down on the copy's own samples. It is still built from MSE terms
   alone, so it cannot fight the data likelihood. One round helped; further rounds saturated.

W has had about 3 h of training and has seen under one epoch of its data.

### Sampler (`probes/iris_palsample.py`, `PRESET=deploy`), 25 steps

1. **Guidance:** CFG 3 on the caption, and the style line guided on its own at 6, so the requested
   dithering and colour budget are followed harder than plain CFG would follow them. **Scenes run
   `CFG=4.5 STYLE_CFG=9`** on top of the preset: pixel_ens 0.558 against 3/6's 0.609-single-critic,
   and every move off it (6/12, 3/9, 4.5/6, APG, FDG, CFG_T, flatten, CHROMA 0.7/0.9/1) is worse paired
   (§ 14kk). The preset's own 3/6 stays for sprites, where 4.5/9 is unmeasured.
2. **Palette:** at t = 0.2 the predicted clean image is clustered in Oklab into the number of colours
   the prompt asks for; below t = 0.1 the palette is frozen and every step snaps to it.
3. **Clean-up:** Potts re-assignment (each pixel's palette colour, with a cost when neighbours differ:
   it removes near-duplicate shades and speckle), then chroma x0.8, because CFG 3 oversaturates.

The grid and the palette are therefore **exact by construction**; the model only has to draw well.

### How it is scored (drawn128: 128 real captions against their own images)

* **SigLIP C2ST:** a linear probe on SigLIP embeddings tells fakes from reals. AUC 0.5 is indistinguishable.
* **Pixel critic:** the same with a small CNN on the raw pixels.
* **Named stats:** a probe on colour count, soft-gradient share, speckle, edge density, run length, high frequency.
* **Recall / precision:** diversity and fidelity (PRDC); the reals' own recall is 0.833.
* **R@1:** does each image retrieve its own caption out of the 128 (prompt following).

| | SigLIP | pixel | named | recall | R@1 |
|---|---|---|---|---|---|
| W, 25 steps | 0.813 | 0.579 | 0.777 | 0.701 | 0.938 |
| target | ~0.5 | ~0.5 | ~0.5 | 0.833 | >= the reals' 0.891 |

Prompt following is at the reals' level. Grid and palette are exact. Pixel statistics are close.
**SigLIP is the gap.**
