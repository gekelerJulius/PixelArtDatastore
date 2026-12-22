# Overview

part of [The current recipe: data, model, loss, sampler, and what is still wrong (2026-10-23)](../current-recipe.md) ·
next: [The current best model ("W",
`scratchpad/iris_x0_ddo/last.pt`)](02-the-current-best-model-w-scratchpad-iris-x0-ddo-la.md)

A plain map of the generator as it stands, for reading before any of the detailed
documents. The reasoning and the measurements behind each step are in
[detail-without-a-fight.md](../detail-without-a-fight.md) and [past-ddo.md](../past-ddo.md).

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
hour, against the reals' 167 / 181 / 184. So big canvases lose the most. That points at high t, where global tone is
decided,
more than at the low-t speckle. Two reasons fit. The first is SD3's resolution argument: a bigger canvas leaves its
global tone
visible at a higher t. The second is that the trainer's t is logit-normal(0, 1) with no shift (`T_MU 0`), so P(t > 0.95)
is 0.16%,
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
   1.0 sits inside it. DDO also fine-tunes at its pretraining t (P_mean, P_std,
   [2503.01103](https://arxiv.org/abs/2503.01103) App. D)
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
   **Result (`s128_k2_mse`, 2026-10-23): the edge term drew a quarter of the excess edges and none of the isolated
   pixels, and dropping it moves the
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
* **The rollout step-size loss (`STEP=0.5`, § 14kf).** One hour from tmu1 took scene128 to SigLIP 0.900, pixel 0.637,
  recall 0.632, R@1 0.906, the first training term to move the scene critic. The second hour plateaued (SigLIP 0.904),
  and DDO beat it.
* **DDO at K 2 - the scene LoRA now** (§ 14kh, `scratchpad/iris_scene_k2_ddo/last.pt`). One hour from tmu1 against 512
  guidance-free tmu1 fakes took scene128 to SigLIP 0.882, pixel 0.609, recall 0.674, precision 0.844, R@1 0.922, with
  dither kept. Round 2 (`chain_ddo2.sh`) moves the reference and the fakes to r1 and draws 1,024; rounds continue while
  the bench improves.
* **Flatten near shades, last** (§ 14ki, `probes/flatten.flatten(tau=0.1)`). After the deploy sampler, each pixel takes
  the commonest colour within 0.1 Oklab of its own in its 5x5 window. It turns the scenes' contour-noise backgrounds
  into flat shading, lands the step table on the reals', and costs neither critic.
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
  the DiT's features and the noisy patch, 0.3% of the parameters but co-trained from scratch;
  [PixelDiT](https://arxiv.org/abs/2511.20645), a pixel-level
  DiT under the patch DiT). It is for when local texture is still the gap once tone is right. It
  needs new trained modules, so it costs the most here.
* **Not for the LoRA: x-prediction** ([JiT](https://arxiv.org/abs/2511.13720)). v-prediction fails
  when a patch's dimension approaches the network's width (768 against 768 in JiT-B/16, where v-prediction scored FID
  96.5 against x-prediction's 8.6; at 48-dim patches all targets worked). Iris's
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
