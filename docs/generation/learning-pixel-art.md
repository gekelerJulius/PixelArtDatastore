# Learning pixel art at the root: output space, loss, data

**Draft (2026-10-20), not a decision.** This is the second research pass
behind [the target](the-target.md). The owner's brief: a model that learns
true pixel art **from its loss and its data**, not one fixed afterwards by
snapping and quantising its output. [The target](the-target.md)'s options C1
and C4 are such fixes. They stay as baselines to beat, not as the plan.

## Why today's generators blur, in one paragraph

Every model in [the target](the-target.md)'s survey, pixel-space ones
included, predicts **continuous RGB under an MSE-type loss**. When the model
is unsure whether a pixel is shade 3 or shade 5 of a ramp, MSE is minimised
by predicting the *average*: shade 4, a colour the artist never used. The
same holds for an edge it is unsure about: half a pixel to either side
averages to an anti-aliased edge. So in-between colours and soft cells are
not a bug of a particular model. They are the optimum of the loss
whenever there is uncertainty, and only the final sampling steps (or a
post-hoc snap) squeeze them out. A VAE adds its own blur on top (§ 14jn),
but removing the VAE does not remove this.

The sharpest case is **dithering**, which the owner's 5s use 8x as often as
the 2s and 3s (§ 14jo). A dither's phase is arbitrary, so even a categorical
loss learns 50/50 marginals there and a parallel sampler speckles. The fix
is a tone loss at coarser scales on sampled pixels plus a sampler that makes
joint choices. [Dithering](dithering.md) has the measurements and the menu.

The root fix has three parts:

1. an **output space that is pixel art**: the native grid, one output per
   art pixel, so the grid cannot be wrong;
2. a **loss over discrete colours** (cross-entropy, a likelihood), whose
   optimum under uncertainty is to *pick* one plausible colour rather than
   average them;
3. **semantics carried in from pretrained models through training** (init,
   representation alignment, distillation), not through their outputs.

## 1. Output space

| | what the model outputs | grid | palette | cost |
|---|---|---|---|---|
| **O1** continuous RGB at k× | today (klein, Iris) | learned, can drift | learned, averages | k² pixels per art pixel |
| **O2** continuous RGB, native grid | one RGB per art pixel | by construction | still averages | 1 |
| **O3** bytes, native grid | 3 × 256-way categorical per art pixel (alpha a 4th, or a "transparent" class) | by construction | any exact 8-bit colour; discipline learned from CE | 768 logits per pixel |
| **O4** palette + indices, native grid | a per-image palette of K colours, plus per pixel a pointer into it | by construction | **exact and limited by construction** | K logits per pixel |

Grid by construction means the native grid (which `clean` restores) is the
training target. Display is an integer NEAREST upscale, which the
CLAUDE.md rules already demand.

**O4's indices have no fixed order.** A softmax over "slot 1..K" would have
to learn an arbitrary slot order. The fix from the literature is a
**pointer head**: each palette colour gets an embedding, and the pixel's
logits are dot products against those embeddings, so the model is
permutation-equivariant and needs no canonical order (the palette branch +
index branch of CQFormer is this shape, used for quantisation, not
generation). A fixed *global* codebook is not an option: our targets
separate shades 2–4 levels apart, and any codebook coarse enough to learn
merges them.

**Where the palette comes from in O4:** generated jointly as a set of K
continuous OKLab tokens in the same transformer (a mixed continuous/discrete
model), or given by the user (C2's palette conditioning becomes exact, not a
hint). **The data supervises this directly: 188,971 gated live images sit in
54,107 proved `variants` families** (copy/recolour, `groups.kind='variant'`),
17,895 of them at `pref_pred` ≥ 3.5 and 1,043 at ≥ 4.0 (2026-10-20). A
recolour pair is the same index map under two palettes, which is the factorisation
O4 assumes, observed.

**Token budget.** On the native grid with p×p art pixels per token, the
`pref_pred` ≥ 4 median (256² native) is 4,096 tokens at p = 4 and 1,024 at
p = 8. That is Iris-3B's own budget at 1 MP (16-px patches). Feeding a 4×
NEAREST upscale to Iris puts exactly 4×4 art pixels in each of its patches,
and at 1 MP that covers 256² native: the median target. The >1,024 px tail
(10%) still needs crops plus tiling or DyPE (B in the target doc).

## 2. Loss and generative process

* **L1 categorical diffusion.** Discrete diffusion over O3/O4 tokens:
  masked (MaskGIT, MDLM, MD4), uniform (URSA, ICLR 2026), or discrete flow
  matching. MD4 already treats each pixel as a 256-way token. ReDDiT finds
  neighbour-weighted ("discrete Gaussian") noise beats a pure absorbing
  state at pixel level, which suits palette ramps. *Gap in the literature:*
  nobody has done palette-index diffusion for pixel art.
* **L2 continuous diffusion with a categorical readout** (CDCD, "continuous
  diffusion for categorical data"; Analog Bits; boundary-conditional
  diffusion). The noisy input stays continuous RGB, so **a pretrained
  pixel-space backbone such as Iris-3B keeps working**. Only the head
  changes: x̂ becomes a distribution over colours (O3 or O4), trained with
  cross-entropy, and the velocity is computed from its expectation. Late in
  sampling the distribution collapses onto one colour per art pixel, by
  training rather than by a snap. **This is the route that keeps pretrained
  knowledge and changes the loss at the root.**
* **L3 representation alignment.** REPA-family auxiliary losses pull the
  generator's features toward a frozen encoder's, and they matter most in
  pixel space: PixelREPA (2603.14366) gives >2× faster convergence where
  plain REPA hurts; PixelDiT2's representation grounding reaches ImageNet FID
  1.46 with no latent; spatial structure, not global semantics, is what
  transfers (2512.10794). We have SigLIP2 stored for every row (REG's global
  token for free) and DINOv3 to hand.
* **L4 adversarial / perceptual.** A relativistic GAN loss with modern
  backbones (R3GAN) on the native grid. Pixel art is a narrow, crisp
  domain, which suits GANs: no averaging pressure, so cells stay sharp. As a
  second loss beside diffusion it is the DMD2 / "ConvRefiner + adversarial"
  shape (2610.23854). PixelGen's LPIPS + DINO perceptual loss beat latent
  diffusion from pixels. LPIPS is photo-trained, so a perceptual loss here
  uses our own encoder's features, on integer upscales.
* **L5 drifting** (Kaiming He's group, NeurIPS 2026 oral): one-step
  generation whose loss is a drift field in a pretrained feature space,
  FID 1.61 in pixel space. New and unreplicated, but it is a pure
  distribution-matching loss with no averaging target, and that is the property we
  want.
* **L6 reward and preference.** Discrete models have exact likelihoods, so
  policy-gradient reward fine-tuning is exact (MMaDA's UniGRPO; Lumina-DiMOO
  uses the same family). For continuous models it is DiffusionNFT. The
  reward is the taste head plus the owner's pairs (`/pairs`, the A/B decks)
  as DPO-style preferences.
* **Not at the root, for contrast:** observation operators (2608.21885)
  supervise through a Gaussian-Lanczos pyramid (FID 1.52, faster), a
  curriculum idea that could use integer-NEAREST pyramids instead. SD-πXL
  shows Gumbel-softmax over a palette carries a teacher's gradient into an
  exact-palette image, but it optimises one image at a time.

## 3. Where semantics come from

* **K1. A transplanted pretrained body** (Iris-3B, Apache 2.0): keep its
  backbone and patch embedding, feed 4× (or 2×) NEAREST art, and replace the
  output head with the native-grid categorical head of L2. This is A1 with
  the loss fixed.
* **K2. From scratch, aligned.** A native-grid model trained only on our
  data, with L3 alignment to SigLIP2 / DINOv3. PixelART (NeurIPS 2026)
  trained a from-scratch pixel-space rectified-flow transformer on 4M design
  images at up to 1024² and found **text-to-image initialisation gave
  "marginal" to "no measurable" final gain** in that data-rich setting. We
  have 1.85M gated rows plus captions, which is the same order.
* **K3. Latent-to-pixel transfer** (2608.16887; the Iris conversion of
  klein-4B in 30k steps): learn priors in a latent first, then move to pixel
  space. The study says latent knowledge is "highly transferable". Here the
  move would go to the native grid and categorical head, not to RGB.
* **K4. Distillation into a pixel-art student.** The student outputs O3/O4.
  A teacher (klein or Iris with a pixel-art LoRA) scores the student's
  integer upscale in DMD/VSD style, with gradients through Gumbel-softmax,
  and a GAN critic on real 4s and 5s corrects the teacher's photo priors
  (DMD2 shape). The teacher's composition flows in. The student cannot emit
  off-grid or off-palette pixels. *Risk*: the teacher's taste for gradients
  teaches the student to dither.
* **K5. A pretrained LLM as the body** (Lumina-DiMOO on LLaDA with VQ
  tokens; Transfusion). Out at 12 GB (8B), and its VQ tokens are exactly the
  lossy bottleneck we are removing.
* Raw next-pixel autoregression (2511.08704) needs 10–20× more tokens per
  parameter than text and is forecast "feasible in about five years". A
  native grid shrinks the problem 16–64× against the display image, but it
  stays a slow route.

## 4. Data

* **Native grid for everything.** `clean`'s grid restoration is the data
  pipeline, not a fix on outputs. Its errors become label noise, so
  training draws rows whose grid `clean` found confidently.
* **Quality as a condition, then an anneal.** Train on all gated rows with
  `pref_pred` (and the owner's score where it exists) as an input, as SDXL's
  micro-conditioning does, so the model learns what separates a 2 from a 5
  from 1.85M rows instead of 130k. Sample at 5, then anneal on ≥ 4 and the
  owner's 3,161 human 4s and 5s (D1).
* **Recolour families as palette supervision**, the 54k families above: O4's
  index map should be identical under a palette swap. That is a free
  consistency loss, and an exact palette-conditioning task.
* **Native size as a condition** with NiT-style packing (variable-length
  sequences, no padding, NeurIPS 2025), and grid-aligned crops above the
  token budget.
* Animation frames and `variants.parts` stay available as auxiliary signals,
  but nothing here needs them yet.

## The route this points to (a hypothesis, not a decision)

**Iris-3B body + native-grid categorical head (L2 over O3 first, O4 next) +
REPA-style alignment + quality conditioning, then anneal and preference
fine-tuning.** It keeps pretrained composition, removes the VAE, makes the
grid structural and makes the palette a learned discrete choice. The
from-scratch twin (K2 with the same head and losses) is its control, and the
sprite model (TODO 157) is K2 at small size already.
[The first approach](first-approach.md) composes this route with
[dithering](dithering.md)'s and the target's gates into one recipe.

## Gates, cheapest first

1. **Iris round trip** (the target doc's A1, ~1 h). If its backbone cannot
   carry art at 4× through denoising, K1 is dead and K2 leads.
2. **Head-only probe (~1–2 h).** Freeze Iris and train only a native-grid
   categorical head (L2/O3) on grid-aligned `pref_pred` ≥ 3.5 crops. At
   matched t, compare exact-colour accuracy and palette counts of x̂ against
   the stock RGB head followed by nearest-colour snapping. *Kill*: the CE
   head is no better than RGB + snap at the late timesteps, so the loss
   change buys nothing on this body.
3. **Small from-scratch twin (~2 h, folds into TODO 157's kill-gate).** The
   same head as masked discrete diffusion (L1) against continuous x-pred on
   ≤64 px sprites, 200 steps each, card read beside, loss at equal
   wall-clock.
4. **LoRA + head memory at 1 MP on the 4070**, before any long run.
5. **Only then** O4 (palette set + pointer) and the recolour consistency
   loss, measured on whether generated palettes match the targets'
   colour-count distribution (TODO 92's histogram row).

## Sources

* Discrete diffusion: [MD4](https://arxiv.org/abs/2406.04329),
  [Discrete Flow Matching](https://arxiv.org/abs/2407.15595),
  [URSA, uniform discrete diffusion with metric
  path](https://proceedings.iclr.cc/paper_files/paper/2026/file/daf8364f0715a41a469c677c0adc4754-Paper-Conference.pdf),
  [ReDDiT](https://arxiv.org/abs/2505.19656),
  [Exact guidance for DFM](https://arxiv.org/abs/2509.21912),
  [MaskGIT](https://arxiv.org/abs/2202.04200),
  [Meissonic](https://arxiv.org/abs/2410.08261),
  [Discrete Spatial Diffusion](https://arxiv.org/abs/2505.01917)
* Continuous diffusion on categorical data:
  [Analog Bits](https://arxiv.org/abs/2208.04202),
  [Boundary conditional diffusion](https://arxiv.org/abs/2410.22380),
  CDCD (Dieleman et al., 2022, arXiv 2211.15089)
* Pixel-space models and alignment:
  [PixelREPA](https://arxiv.org/abs/2603.14366),
  [What matters for REPA](https://arxiv.org/abs/2512.10794),
  [MaskAlign](https://arxiv.org/abs/2606.08788),
  [PixelDiT2](https://arxiv.org/abs/2609.24919),
  [PixelDiT](https://arxiv.org/abs/2511.20645),
  [PixelGen](https://arxiv.org/abs/2602.02493),
  [Vanilla pixel DiT design space](https://arxiv.org/html/2610.23854),
  [Observation operators](https://arxiv.org/abs/2608.21885),
  [Pixel-space DiT survey](https://arxiv.org/abs/2607.17585),
  [PixelART, from scratch without latents or T2I pretraining](https://arxiv.org/abs/2609.22789),
  [Pixel-space T2I training study](https://arxiv.org/abs/2608.16887),
  [Iris-3B](https://huggingface.co/speridlabs/iris-3b),
  [Native-resolution image synthesis (NiT)](https://arxiv.org/abs/2506.03131)
* Other losses: [R3GAN](https://arxiv.org/abs/2501.05441),
  [Drifting models](https://arxiv.org/abs/2602.04770),
  [Diffusion2GAN](https://arxiv.org/abs/2405.05967),
  [LADD](https://arxiv.org/abs/2403.12015),
  [Noise-conditional VSD](https://arxiv.org/abs/2506.09416),
  [SD-πXL](https://arxiv.org/abs/2410.06236)
* Palettes and pixelisation:
  [CQFormer](https://arxiv.org/abs/2212.03434),
  [PixDiff-PIG](https://www.researchgate.net/publication/398825200_PixDiff-PIG_Palette-Informed_Diffusion_for_Pixel_Art_Generation),
  [Make Your Own
  Sprites](https://researchportal.bath.ac.uk/en/publications/make-your-own-sprites-aliasing-aware-and-cell-controllable-pixeli/)
* LLM bodies and autoregression:
  [Lumina-DiMOO](https://arxiv.org/abs/2510.06308),
  [Next-pixel prediction scaling](https://arxiv.org/abs/2511.08704),
  [MAR](https://arxiv.org/abs/2406.11838)
