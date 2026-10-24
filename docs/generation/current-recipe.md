# The current recipe: data, model, loss, sampler, and what is still wrong (2026-10-23)

A plain map of the generator as it stands, for reading before any of the detailed
documents. The reasoning and the measurements behind each step are in
[detail-without-a-fight.md](detail-without-a-fight.md) and [past-ddo.md](past-ddo.md).

**The target is scenes, and W is not one yet.** The owner's 5s have a native long side p50 of
400 px (4% <= 192), and W trained only on 64-192 px sprites at K 4 (4 display px per art px, a
1,792-token cap of 169 px a side). So W counts as the recipe, not the model. It is carried to scenes
by changing the display scale: `IRIS_K=2` holds 338 px a side under the same cap and `IRIS_K=1`
677. The 128-512 px set is `MIN_SIDE=128 MAX_SIDE=512`, 51k images. The yardstick is
`probes/scene_bench.py`'s scene128: 128 scenes, held out of training by `HOLD`. The first gate is
`scratchpad/chain_scene.sh`: one hour from W at K 2 and at K 1, plus W untrained at K 2.

| scene128, deploy sampler | pixel | SigLIP | named | R@1 | recall |
|---|---|---|---|---|---|
| W, untrained, K 2 | 0.908 | 0.927 | 0.863 | 0.914 | 0.60 |
| 1 h at K 2 (8,004 steps) | 0.706 | 0.950 | 0.900 | 0.875 | 0.56 |
| 1 h at K 1 (10,456 steps) | 0.734 | 0.979 | 0.935 | 0.836 | 0.50 |

K 2 beats K 1 on every column, so K 2 is the scale. One caveat: K 1 ran the card at a median 73%,
because at 225 tokens a scene a batch-1 step is launch-bound, so per hour it was undersold. Its
loss per step was still worse. The hour at K 2 put the grid in, with pixel 0.908 -> 0.706. It cost
SigLIP, named, R@1 and recall, and the named stats say how. Against the reals, isolated pixels
doubled (0.027 -> 0.060, reals 0.031) and edges rose (0.187 -> 0.208, reals 0.130). Lightness range
fell (0.745 -> 0.664, reals 0.790): a crisp grid, but speckled and flat. The scene problem is the
opposite of the sprites' too-few-edges.

**The flatness grows with size.** The 98th-2nd percentile lightness range by long side (<200 /
200-300 / >=300 px, 44 / 38 / 46 scenes) is 186 / 157 / 148 for W untrained and 163 / 123 / 115 after the
hour, against the reals' 167 / 181 / 184. So big canvases lose the most. That points at high t, where global tone is decided,
more than at the low-t speckle. Two reasons fit. The first is SD3's resolution argument: a bigger canvas leaves its global tone
visible at a higher t. The second is that the trainer's t is logit-normal(0, 1) with no shift (`T_MU 0`), so P(t > 0.95) is 0.16%,
and almost no steps train the noise levels where a big scene's tone is still open. The sampler then
starts from noise at SHIFT 4 in a regime the LoRA barely trained.

**The trainer's t misses where layout is decided** (`probes/band_t.py`, CPU, 200 images per group,
CSFlow's closed form r = (1-t)²S / ((1-t)²S + t²) on the model's input). The bands are octaves in
cycles per image. A band is half decided at logit t* = ln(S)/2, and it is being decided over
logit t* ± 1.1 (r 0.1-0.9). Median logit t* per band:

| group | DC | 1-2 | 2-4 | 4-8 | 8-16 | 16-32 | 32-64 |
|---|---|---|---|---|---|---|---|
| sprites K 4 | 5.04 | 3.51 | 2.59 | 1.73 | 0.92 | 0.13 | -0.63 |
| scenes K 2, long side <200 | 4.78 | 3.17 | 2.19 | 1.34 | 0.50 | -0.30 | -1.07 |
| scenes K 2, 200-300 | 5.02 | 3.31 | 2.43 | 1.51 | 0.67 | -0.14 | -0.97 |
| scenes K 2, >=300 | 5.38 | 3.51 | 2.74 | 1.89 | 1.04 | 0.20 | -0.67 |

Big scenes decide each band 0.3-0.6 logits later than small ones, which is the size effect.
Sprites at K 4 sit where big scenes do, so this offset alone does not separate the two models. The
trainer's N(T_MU, 1) is what misses. At `T_MU 0` it puts 0.8% of its steps in a big scene's 1-2 cycle
window and 5.1% in its 2-4 window. At `T_MU 1` those shares are 7.9% and 25.9%. The cost falls on the
fine end: the 32-64 band drops from 63% of the steps to 28%, and the art-pixel bands sit past 64
cycles, beyond this table. The LoRA's weights are shared across t, so what it learns at low t spills
into the high-t layout that nothing supervises. That fits W losing range in training (186 to 163 small,
148 to 115 big). The prediction is that `T_MU 1` lifts Lrange and may cost edge sharpness. If it costs
the grid, a mixture keeps both: N(0, 1) for most steps, plus a share at N(2.5, 1).

**Scene queue, in order** (a K 2 sampling arm is ~38 min; 2026-10-23):

1. `scratchpad/chain_scene3.sh`, reordered after the PDF reading: one hour from W against the 1 h K 2 row,
   `T_MU=1.0`. A logit shift of ln a is exactly SD3's shift a, so this is a = 2.7. SD3 trains with
   its shift as well as sampling with it (a = 3.0 "both during training and sampling" at 1024²),
   and JiT moved its training µ 0.8 logits toward noise, which alone took pixel-space x-prediction
   FID from 14.44 to 8.62 (JiT-B/16 at 256, Tab. 3). A sampler-only shift is the half SD3 did not stop at.
   The strongest support is Iris's own recipe ([2610.09450](https://arxiv.org/abs/2610.09450) eq. 3):
   it pretrained on the shifted logit-normal with s = 2, 3, 4 at 256, 512, 1024. `T_MU 0` is s = 1,
   below anything Iris saw. A K 2 scene canvas of 256-1024 px is s 2-4 there, `T_MU` 0.69-1.39, and
   1.0 sits inside it. DDO also fine-tunes at its pretraining t (P_mean, P_std, [2503.01103](https://arxiv.org/abs/2503.01103) App. D)
   and only widens P_std late.
   **The 4 h checkpoint backs it** (`s128_k2_4h`, three more hours of the 1 h row's recipe). By native long
   side <200 / 200-300 / >=300, Lrange went 0.743/0.585/0.581 at 1 h to 0.799/0.651/0.590, against the
   reals' 0.759/0.790/0.809. The small scenes are fixed and the big ones did not move, which is the
   high-t reading. The speckle grew: isolated pixels 0.106 to 0.154 mid-size, and big-scene runs shortened
   from 6.87 to 4.48 px (reals 8.52). Pixel critic 0.744 [0.681, 0.802] against 0.706, SigLIP 0.940
   against 0.950, recall 0.58 against 0.56. Seams read 1.20, the same as at 1 h. More of this recipe is
   not the way on, so the 4 h run stops here.
   **Result (`s128_k2_tmu1`, 2026-10-23): the best trained scene model, and big-scene contrast still flat.**
   Against the 1 h row: recall 0.612 against 0.557, colours per image 3.80 against 3.98 (reals 3.54),
   high-frequency energy 0.090 against 0.073 (reals 0.105). Big-scene edges went 0.254 to 0.225 (reals 0.142)
   and isolated pixels 0.107 to 0.090. The critics did not move, inside their intervals: SigLIP 0.923
   [0.891, 0.950] against 0.950, pixel 0.690 [0.621, 0.751] against 0.706. Lrange by size is
   0.764/0.611/0.589, so the big bin did not move (0.581 at 1 h, 0.590 at 4 h). Seams read 1.27.
   **The training AREA cap is not why** (`AREA = TOKENS * 256 / K²`, 114,688 native px at K 2, which drops
   43% of training scenes with a long side >=300). The 15 of 46 big bench scenes over the cap are flatter
   than the 31 under it: 0.531 against 0.606 at 1 h, 0.550 against 0.608 at `T_MU 1`. The reals read 0.801
   against 0.813. But the untrained W already shows a 0.053 gap (0.641 against 0.694), so training adds
   only ~0.02. Nor is plain MSE's band weighting much of the fix. `probes/loss_bands.py` puts the ideal
   residual's share below 4 cycles at 0.149 / 0.300 of a big scene's loss at t 0.9 / 0.95. Simple
   Diffusion's multiscale loss ([2301.11093](https://arxiv.org/abs/2301.11093) § 3.2) raises that only
   to 0.201 / 0.378, and the shift reaches those t's by putting more steps there.
2. `chain_scene4.sh`, one hour from W:
   MSE alone (`EDGE=0`). The edge term's one-step x0 target at t 0.3-0.5 may be teaching texture
   that a blurrier scene x0 cannot honestly hold, which would make it the speckle's source.
   Patch seams are only ~11% of the excess edges (below), so the rest is drawn inside patches.
   **Result (`s128_k2_mse`, 2026-10-23): the edge term drew a quarter of the excess edges and none of the isolated pixels, and dropping it moves the
   critics nowhere.** Against the 1 h row (edge term on, `T_MU 0`): edges 0.187 against 0.208
   (reals 0.130), isolated pixels 0.059 against 0.060 (reals 0.030), runs 3.86 against 3.70 px (reals 5.32).
   So about a quarter of the excess edge density came from the term, and the rest is the model's. The critics
   are inside each other's intervals: pixel 0.725 [0.664, 0.789] against 0.706, SigLIP 0.935 against 0.950,
   recall 0.568 against 0.557. Lrange is 0.667 against 0.664 (reals 0.790). Dithering fell further, to 0.0008
   against the reals' 0.0039, so the edge term was also carrying some of the dither. MSE alone is not the
   speckle's fix and not a critic win. Scene 5 tests it together with `T_MU 1`, the one change that did move recall.
3. `chain_scene5.sh`, **the simple recipe**: one hour from W under plain MSE at `T_MU 1`, no edge term.
   Scoring only the velocity's native-grid part (`GRIDLOSS=1`) is booked if a LADDER pass on W finds
   >=10% of its held-out loss off the grid. The input x = up(a) has no sub-block part, so the
   sub-block part of x_t is t·eps's and its velocity is exact without a network. The grid sampler arms
   already use it that way: they project x0 every step, which decays that part as t. So plain MSE
   trains outputs no sampler reads, 3/4 of the dimensions at K 2. The input keeps Iris's i.i.d. noise,
   so nothing moves off its pretraining. Weighting is the other half of a simple loss. SiD2
   ([2410.19324](https://arxiv.org/abs/2410.19324) Tab. 1) found the sigmoid weighting's best bias falls
   ~1-2 per doubling of resolution (b 1 at 128, -3/-4 at 512, -5 at 1024). It also found multiscale
   downsampling behaves like a lower bias and prefers the plain weighting. A bias step of -2 is a
   logit-t step of +1, so `T_MU` per image should rise with the canvas faster than Iris's ln s does.
   **Result (`s128_k2_simple`, 2026-10-24): the edge term is worth keeping under `T_MU 1`.** LADDER put 6.5% of W's
   held-out loss off the grid (on-grid 0.80 at t 0.1, >=0.955 from 0.3), so `GRIDLOSS` stayed off. Against tmu1
   (the same hour with the edge term): pixel 0.806 [0.750, 0.859] against 0.690, SigLIP 0.936 against 0.923, named
   0.911 against 0.893, recall 0.540 against 0.612, precision 0.742 against 0.773. Dithering fell to 0.0008 against
   the reals' 0.0039, as in scene 4. Under `T_MU 0` dropping the term cost nothing. Under `T_MU 1` it costs pixel
   outside its interval: the term carries dither and some of the drawing, and plain MSE is not the scene recipe.
4. `chain_scene7.sh`, the sampler-only arms moved from `chain_scene4.sh`'s tail onto the `T_MU 1` LoRA: SHIFT 6,
   CFG 3/3, SHIFT 2, then snap. SHIFT 6 is past Iris's s 4 and SHIFT 2 is its s at a 256 canvas. Lower
   guidance and a smaller shift both tend to flatten. CFG 2/2 is dropped unless 3/3 helps.

**Scene fixes for later, by cost.** Each waits on the queue above.

* **Size-dependent shift.** Shift grows with the side, if SHIFT 6 lifts the big scenes and costs the
  small ones. SD3 derives a = sqrt(m/n) from a constant image's tone becoming readable through more
  pixels ([2403.03206](https://arxiv.org/abs/2403.03206) eq. 23). JiT does the same in pixel space by
  scaling the noise 2x at 512 and 4x at 1024. [Simple Diffusion](https://arxiv.org/abs/2301.11093) is
  that argument's pixel-space origin. It is a sampler env with the default off, and if `T_MU` helps,
  the trainer's per-image `T_MU` follows the same rule. The rule to copy is Iris's own, s = 2, 3, 4 at a
  256, 512, 1024 canvas (log2(side / 64)), so `T_MU = ln s` per image and the sampler's SHIFT = s.
* **Patch seams, measured and small.** Iris reports a 16 px patch grid in its own outputs (curvature by
  a border 1.6-2.2x elsewhere, 2610.09450 Tab. 5). On our fakes, `probes/patch_seam.py` counts colour
  changes across a patch border against inside one. Reals read 1.02. The 1 h K 2 fakes read 1.23 (0.391
  against 0.316 off the border), so seams are about 11% of their excess change rate over the reals'
  0.24. The other 89% sits inside patches. The untrained W at K 2 instead changes colour mostly on even
  columns (0.37 against 0.14): it still draws its K 4 grid, and an hour of K 2 training removed that.
  Iris credits a head that mixes neighbouring patches (PixelShuffle, from PixelUMM) with suppressing
  the grid. It is a fix for later, sized by that 11%.
* **The rollout step-size loss (`STEP=0.5`, § 14kf).** One hour from tmu1 took scene128 to SigLIP 0.900, pixel 0.637, recall 0.632, R@1 0.906, the first training term to move the scene critic. The second hour plateaued (SigLIP 0.904), and DDO beat it.
* **DDO at K 2 - the scene LoRA now** (§ 14kh, `scratchpad/iris_scene_k2_ddo/last.pt`). One hour from tmu1 against 512 guidance-free tmu1 fakes took scene128 to SigLIP 0.882, pixel 0.609, recall 0.674, precision 0.844, R@1 0.922, with dither kept. Round 2 (`chain_ddo2.sh`) moves the reference and the fakes to r1 and draws 1,024; rounds continue while the bench improves.
* **Flatten near shades, last** (§ 14ki, `probes/flatten.flatten(tau=0.1)`). After the deploy sampler, each pixel takes the commonest colour within 0.1 Oklab of its own in its 5x5 window. It turns the scenes' contour-noise backgrounds into flat shading, lands the step table on the reals', and costs neither critic.
* **[Synthetic Self-Guidance](https://arxiv.org/abs/2607.29122)** (arXiv 2607.29122). A small head on
  an intermediate block decodes a coarse x0, with the backbone frozen. Sampling guides along final
  minus intermediate, which is a high-frequency direction. The head trains on the model's own
  samples at under 1% of the backbone's training compute. It cut JiT's FID by over half without CFG,
  but only by 5-12% on top of CFG (JiT-H/16 1.86 to 1.67, Tab. 1). We sample with CFG, so expect the
  smaller gain. What the PDF adds: the head is 1-2 transformer blocks plus a linear layer. A linear
  layer alone is worse than no guidance and leaves patch seams (Tab. 6). Early-to-middle layers work
  best (JiT-B layers 4-6 of 12, Fig. 5a), which would be about block 8-12 of Iris's 24. 10K samples
  train it as well as 1M (Tab. 5). With CFG it guides the conditional and unconditional x0 separately,
  over t in [0.1, 1]. It fits a frozen Iris plus a LoRA, and it is a sampler-side alternative to the
  edge term.
* **[CSFlow](https://arxiv.org/abs/2606.08833)** (arXiv 2606.08833). It weights timesteps, in training or
  only in the sampler's step grid, by the human contrast sensitivity of the frequency bands each
  interval newly makes recoverable. It is measured on pixel-space models and the gain is small: FID
  -4.7%, and JiT-H 1.88 to 1.79 from the sampler alone. Its weights would need care for us, since the
  eye's sensitivity is in cycles per degree and our K x NEAREST enlargement moves that. The cheaper
  part is its recoverability measure r_signal(f, t) (§4.1). On scene128's reals at each canvas size it
  says at which t each band is decided, on the CPU, before another `T_MU` hour is spent.
* **A per-patch detail head** ([DiP](https://arxiv.org/abs/2511.18822), a small convolutional U-Net on
  the DiT's features and the noisy patch, 0.3% of the parameters but co-trained from scratch; [PixelDiT](https://arxiv.org/abs/2511.20645), a pixel-level
  DiT under the patch DiT). It is for when local texture is still the gap once tone is right. It
  needs new trained modules, so it costs the most here.
* **Not for the LoRA: x-prediction** ([JiT](https://arxiv.org/abs/2511.13720)). v-prediction fails
  when a patch's dimension approaches the network's width (768 against 768 in JiT-B/16, where v-prediction scored FID 96.5 against x-prediction's 8.6; at 48-dim patches all targets worked). Iris's
  width is 2,560 against a 768-dim patch at every K (3.3x), so it is not our failure. It stays in TODO 157's scratch
  design.
* **A conv refiner with a patch discriminator** (MFlow's ConvRefiner, [2610.23854](https://arxiv.org/abs/2610.23854)):
  a small conv net over the near-clean x0, trained against a PatchGAN with the backbone frozen. The
  high-frequency deficit it was built for is JiT's linear head, and Iris's PiT head does not show it
  (our fakes carry *less* hf than reals, 0.073 against 0.105, but more edges). What carries over is
  the setup: a local adversarial loss on x0 is the pixel discriminator's own question, asked during
  training. It is for after `T_MU` and guidance, if pixel stays the gap with SigLIP closed.
* **Read and not for us, as a new loss** (2026-10-23). [Drifting Models](https://arxiv.org/abs/2602.04770)
  trains a one-step generator from scratch with a kernel field over batches of 4,096 in a frozen
  encoder's features, and needs many positives per class. We fine-tune at batch 1.
  [Distributional diffusion](https://arxiv.org/abs/2502.02483) replaces MSE with an energy score over m
  samples per x_t. Its gain is at few steps, and it ties MSE at 100. Simple Diffusion's multiscale loss
  moves a big scene's below-4-cycle share of the ideal residual only from 0.149 / 0.300 to 0.201 / 0.378
  at t 0.9 / 0.95 (`probes/loss_bands.py`), and it lost to plain sigmoid weighting in SiD2.
* **Read and not for us:** NoiseShift ([2510.02307](https://arxiv.org/abs/2510.02307)) recalibrates
  sampling below the training resolution, and our canvases sit inside Iris's. Lin et al.
  ([2305.08891](https://arxiv.org/abs/2305.08891)) fix a terminal-SNR leak, and our grid starts at t
  0.99975, where 0.001 of the DC signal is left. MixFlow ([2512.19311](https://arxiv.org/abs/2512.19311))
  targets exposure bias, a family DDO rounds and epsilon scaling already ruled out on sprites.

## The current best model ("W", `scratchpad/iris_x0_ddo/last.pt`)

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

## What is still wrong, where it sits, and the likely fix

### A. SigLIP still tells the fakes apart (0.81): the main problem

* **What it looks like:** its surest fakes are flat, vector-illustration figures; people and portraits are worst.
* **Where:** at **high t**, in composition and content, not in the final pixels.
  * Sampled from a real noised to t 0.5, the detail comes back: the low-t half can draw it, the high-t half does not plan for it.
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

## Does Potts flatten the drawing? (measured 2026-10-23)

No, but it erases dithering. The same 128 deploy samples (W, 25 steps, chroma x0.8 on both rows),
scored with and without it (`scratchpad/score_nopotts.sh`):

| | SigLIP | pixel | named | dither | soft | edge | isolated | hf | recall |
|---|---|---|---|---|---|---|---|---|---|
| no Potts | 0.844 | 0.567 | 0.875 | 0.0131 | 0.41 | 0.164 | 0.107 | 0.118 | 0.707 |
| Potts (deploy) | **0.813** | 0.579 | **0.777** | 0.0016 | ~0.10 | 0.224 | 0.064 | 0.125 | 0.701 |
| reals | | | | 0.0052 | 0.10 | 0.194 | 0.038 | 0.151 | 0.833 |

Edge density and high frequency both rise under Potts: merging near-duplicate shades turns soft
steps into real edges. SigLIP and the named stats improve clearly, and the pixel critic and recall
do not move. What Potts does flatten is the checker: a 2 x 2 checker pixel disagrees with all four
neighbours, so it pays the "differ at all" cost on every pixel. The raw sample has 2.5x the reals'
dither pattern, much of it noise, and Potts leaves 0.3x. TODO 169 had measured the fix, a Potts that
holds the drawing's checkers on prompts that ask for dither (requested dither tripled with every
critic unmoved), and the deploy preset never took it. On the same deploy samples it again moves no
critic (pixel 0.580, SigLIP 0.816, named 0.773, recall 0.701) and lifts dither's rank agreement with
the matched real from +0.47 to +0.55, but the share only goes 0.0016 -> 0.0018: at CFG 3 the model
draws few checkers for it to hold. So the post-process is not the dither problem; the drawing is.
TODO 169's CFG 2 drew the reals' requested dither raw. The hold is `DITHER_HOLD=1` in the sampler,
opt-in until the queued benches that pair against today's deploy are read, and the default after.

## Why not train from scratch, or a bigger LoRA?

**From scratch removes the wrong prior by construction, and pays for it in content.** A model that
has only seen pixel art cannot have a vector-illustration prior, and our canvases are small: a
128 px sprite at its native grid is a few hundred to a thousand tokens. A sixteenth of what Iris
processes at x4. The design exists (TODO 157, [sprite-model.md](sprite-model.md)): a 200-400M
pixel-space transformer at native resolution, x-prediction, REPA/REG against a frozen encoder for
semantics, trained broad on the 5.86M gated pool and annealed on the 4s and 5s. What Iris gives us
that a scratch model must learn from our captions alone is *what things are*. Prompt following is
at the reals' level now (R@1 0.938), and a scratch model starts at zero there. Published cheap
text-to-image recipes are days on 8 H100s, which is weeks of a 4070. TODO 157's kill-gate is the
"lightweight variant first" check: two shapes, s/step and memory, and the loss at equal wall-clock,
in about 2 h of card. It is worth booking as soon as the card frees, because it prices the
alternative instead of arguing about it.

**The middle path is to wash the prior out with volume.** W has seen under one epoch of 26,218
images, 0.5% of the gated pool, so the prior has barely been asked to move. In order:

1. The 6 h long run: does SigLIP keep falling with training? If it does, the prior is being
   overridden and nothing structural is needed yet.
2. More data: continue on pref >= 3.5 (72k) or a broad sprite-sized slice, then anneal back on the
   4s. This is the continued-pretraining version of TODO 157's curriculum, on a base that already
   knows the concepts.
3. More capacity: rank 256 warm-started from W (the extra directions start at zero output, so step 0
   is W exactly), then unfreezing the final blocks (TODO 164). It was demoted because the model's
   denoising of *real* inputs matches the reals' detail at low t. The gap now sits at high t, where
   that test said nothing, so it is back on the list behind T_MU.

**Why the LoRA trains at batch 1, and why that is not the limit** (2026-10-23). Iris-3B's weights are
~6 GB in bf16, and a 1,792-token scene takes ~10 of the 12 GB at batch 1 (2,304 OOM'd, § 14jr). Every
image also has its own native shape, so a batch needs buckets. A bigger batch would not buy much: on a
big scene the card already reads 97-100% at batch 1, so images per hour would barely move. The gradient
noise a batch averages is free through accumulation. Only small images leave the card idle. The limit
is the rate, ~2.1 steps/s or ~7,500 images an hour, so a 1 h arm sees 15% of the 51,048 scenes and the
4 h run under one epoch.

**A small model is the compute lever, and capacity is not its risk.** Cost per image scales with
parameters x tokens. A 300M student has 1/10 Iris's parameters, and at the native grid it sees 1/K² of
the pixels (1/4 at K 2), so it gets ~40x the images per hour at batches of 32+. JiT-B (131M) models
ImageNet, which is broader than pixel art. The risks are content (Iris's prompt following, R@1 0.938,
starts at zero), composition from ~51k scenes, and total compute. The native grid also gives the
student `GRIDLOSS` by construction. TODO 157's kill-gate (`chain_gate.sh`, ~2.5 h, queued behind
`chain_scene5.sh`) prices it: s/step, memory and loss at equal wall-clock for PixelU at two sizes x
two patches, plus a DINOv2-S REPA arm.

**Distilling Iris into the student keeps most of the lever if it is distilled at high t only.**

| what transfers | how | cost | keeps the rate |
|---|---|---|---|
| language | Iris's frozen text encoder, captions embedded once | ~0 | yes |
| what things are | REPA/REG to a frozen encoder's features of the clean image (`emb_image` is stored corpus-wide) | ~0 | yes |
| layout and concepts | at high t, the target is mixed toward Iris-LoRA's x0 for the same x_t | one Iris forward per distilled step (~1/3 of a LoRA step) | mostly, at ~30% of steps distilled |
| synthetic data | train on Iris samples | ~10 img/min, 100k = ~160 h | no |
| a pruned Iris | keep some of its blocks | >1B params on the same tokens | no |

At high t a real image is one noisy draw of the posterior mean the loss asks for, and Iris's x0 is a
lower-variance estimate of the same mean. That is where Iris's composition and concepts live. Below it
the student learns the pixels, palette and dithering from reals only, which is where Iris carries the
photo prior and the speckle. The student's native x_t is avg_pool of Iris's display x_t, whose noise is
t/K, so a teacher step maps to the student's t' of equal SNR, and the target is avg_pool of Iris's x0.
One caveat: Iris's own big scenes are flat too (W untrained reads Lrange 0.69 against the reals' 0.81
big), so the teacher term is mixed with the real target rather than replacing it. It is the arm after
the gate, against the gate's from-scratch student at equal wall-clock, and is built only if the gate
says a student learns at all.

**The teacher's weight per t is measured, not chosen** (the owner, 2026-10-23: Iris's low-level
composition is not pixel art's either). The teacher is Iris-LoRA, already adapted, and a real x0 is the
posterior mean plus irreducible noise of known size (CSFlow's r, `probes/loss_bands.py`). So per t bin
on held-out scenes, Iris-LoRA's x0 error minus that noise is its bias at that t. The distillation weight
is the share of the student's error that the teacher's bias does not explain, and it falls to 0 at any
t where the student's own held-out loss drops below the teacher's. Where the domain gap is, the reals
win by construction, and the high-t cutoff follows from that, not from a guess. The same caution
applies to REPA's encoder: DINOv2 has never seen pixel art, and SigLIP2 is the eval's discriminator,
so aligning to it would grade the student on its own target.

Coded (2026-10-23): `probes/iris_teacher.py` measures L_T, V and w per student t on scene128 through
the exact bridge (`bias.json`); `probes/iris_kd_cache.py` stores Iris-LoRA's pooled x0 for each training
image at a seeded t in [0.5, 0.98], biggest first, so it pays the teacher once instead of per step;
and `probes/student.py` with `KD=<cache>` makes `KD_P` (0.3) of its batches from those draws: the same t
and noise, and the target (1 - w) real + w Iris, where w comes from its own latest held-out eval and
is 0 at any t where it already beats the teacher.

**Measured (`scratchpad/iris_teacher/bias.json`, 2026-10-23): w is 1 from t 0.3 up and 0.75 at t 0.1, but
the variance behind it is an upper bound, not a value.** The first V treated the posterior as Gaussian. It
came out above L_T at every t (0.059 against 0.019 at t 0.5), which is impossible because L_T = B + V, so it
gave w = 1 everywhere and said nothing. Tweedie's V uses the trace of the denoiser's Jacobian, from a
Rademacher probe and a central difference. It is lower, but still above L_T from t 0.3 up:

| t | L_T | V (δ 0.05 t) | V (δ 0.2 t) |
|---|---|---|---|
| 0.1 | 0.0015 | 0.0011 | 0.0012 |
| 0.5 | 0.0188 | 0.0236 | 0.0321 |
| 0.7 | 0.0416 | 0.0583 | 0.1039 |
| 0.95 | 0.140 | 0.294 | 0.344 |

The value grows with δ, and doubles with it at t 0.7. So the finite difference has not converged, and a
smaller δ reads lower. bf16 puts a floor under δ. Tweedie also holds only for the exact posterior mean,
which a LoRA is not. What the measurement can say is that V ≲ L_T at high t, so most of Iris's error there
cannot be removed by any denoiser, and w ≈ 1 is the right side. That is the "high t only" the plan
assumed. The cache's t range of [0.5, 0.98] keeps the term where this holds, and the student's own eval
zeroes w wherever it beats the teacher. The first KD arm did not run: the cache crashed on an
import-time assert in iris_caption at `IRIS_K=2`, now moved into `train()`. `student/all_kd` therefore trained
with no cached draws and is the no-KD baseline, and `chain_kd2.sh` is the arm against it.

**What decides between them:** if SigLIP plateaus around 0.8 while the eval loss is still falling,
the LoRA is learning without moving the look, which points at capacity (3), then at scratch. If
both plateau together, the data is exhausted, which points at (2).
