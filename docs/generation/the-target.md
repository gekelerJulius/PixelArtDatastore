# The target: pixel art like the owner's 4s and 5s

**Draft (2026-10-19), not a decision.** This file restates the problem, what
the field had as of October 2026, and the options that follow. Nothing here
is a build step yet. Each option names the cheap measurement that would
decide it, and the decisions come after those measurements. Where it
disagrees with [the split](the-split.md) or [scene model](scene-model.md),
those files describe the earlier plan, and this file is the question that
replaces them.

## Goal

Generate **true, high-quality pixel art** that reads like the images the
owner scored 4 or 5:

* **a fixed, correct grid**: every art pixel is one flat square at one
  integer scale. There is no sub-pixel blending, no anti-aliasing the artist
  did not draw, and no drift in cell width.
* **a limited palette**: a small set of deliberate colours, exact within the
  image, with nothing invented between shades. Close shades stay distinct.
* **the quality of the 4s and 5s**: composition, readability and craft, not
  only a passing grid.

There are two ways to get composition and semantics, and both are open:
reuse a pretrained generator's knowledge, or learn it from our 1.85M gated
images. Either way, the final model is annealed on the 4s and 5s.

## What the targets look like

Native grid after `clean`. The owner's answers are non-bulk `pref` facts;
`pref_pred` is the taste head's score (`conf`) over the 1.85M gated live
rows that carry one, read on a 40k uniform sample.

| | n | long side p25 / p50 / p75 / p90 | ≤170 | 171–256 | 257–512 | 513–1024 | >1024 | median colours |
|---|---|---|---|---|---|---|---|---|
| owner's 4s | 1,809 | 200 / 288 / 490 / 1014 | 0.18 | 0.27 | 0.33 | 0.22 (>512) | | 42 |
| owner's 5s | 1,352 | 265 / 390 / 640 / 1400 | 0.02 | 0.21 | 0.43 | 0.33 (>512) | | 59 |
| `pref_pred` ≥ 4.0 (~130k) | | 180 / 256 / 491 / 1050 | 0.24 | 0.27 | 0.28 | 0.11 | 0.10 | 48 |
| `pref_pred` ≥ 3.5 (~485k) | | 150 / 256 / 410 / 777 | 0.29 | 0.27 | 0.27 | 0.10 | 0.07 | 42 |

So the targets are mostly **scenes and illustrations between ~170 and
~1,400 px native, with 40–60 colours**. Sprites at ≤128 px, which the
sprite model was designed around, are 1–11% of them.

## Key problems

1. **A latent VAE does not keep pixel art.** klein's VAE (8x down, 32
   channels) drifts colours uniformly by 2–4 levels and merges close shades.
   At 8x it keeps the drawing on palettes 16+ levels apart (0.977) and loses
   it under 4 levels apart (0.116). At 2–4x, `clean` finds the grid on only
   0.30–0.81 of rows (§ 14jn). The targets are exactly the many-colour,
   close-shade case. This is the general finding too: "autoencoder mismatch
   introduces texture smoothing or colour shifts" (PixelDiT), and a VAE is
   "not pixel-equivalent".
2. **Resolution against the integer scale.** A latent model needs about 8x
   to keep the grid. 8x of a 390 px native image is 3,120 px, and klein
   trains at ≤1024 (its documented bucket limit is (W·H)/256 ≤ 4096 tokens).
   In pixel space the scale can be 1–2x. There, 79% of the ≥4 pool fits a
   ~1 MP canvas at 2x and 90% at 1x.
3. **A diffusion loss knows nothing about grids or palettes.** An MSE (or
   v/x-prediction) loss on continuous values does not reward flat cells,
   integer edges or a small exact palette, so off-grid and in-between
   colours are cheap mistakes for it. Everyone in the field fixes this after
   sampling (below). Nobody fixes it inside the model.
4. **Pretrained knowledge comes with photographic priors.** Web-trained
   generators blend, anti-alias and shade smoothly. "FLUX Dev gets close to
   grid-aligned pixels, but the final step is hard" (Retro Diffusion's
   founder).
5. **Learning from scratch is slow, and the data is small for scenes.**
   Pixel-space pretraining "converges substantially more slowly than in
   latent space" (arXiv 2608.16887). We have 1.85M gated images and
   ~130k–485k near the target quality, which is small for a model that also
   has to learn composition and text.
6. **12 GB of VRAM.** LoRA on a 3–4B model at ~1 MP fits (BFL documents
   klein-4B LoRA at 12 GB). 8B at 2048 px is inference-only on FP8 (~10 GB),
   and training at that size is unverified.
7. **Measuring "like a 4 or 5".** Grid and palette are measurable (`clean`,
   TODO 92). Quality needs the taste head (`pref`), which is a ridge on
   SigLIP2 vectors and can be gamed, and in the end a person's side-by-side.

## What the field has (2026-10)

**Pixel art specifically: post-processing on general generators.** Nobody
publishes a model that makes large, true pixel art.

* **Retro Diffusion** fine-tunes FLUX (RD_FLUX), trains at ≤256 px native on
  curated limited-colour art, and fixes the grid and palette *after*
  sampling, using "a proprietary downscaling algorithm [that] uses
  clustering to pick ideal colours for each section" plus colour
  quantization. A user can pass a palette.
* **PixelLab** uses two models, BitForge for small images and PixFlux for
  medium to extra-large ones. Its internals are unpublished.
* **pixie.haus** and **Scenario** run general models (Flux Schnell,
  Nano Banana and others) and then snap to a grid, aggressively quantize
  (16 colours by default), or snap to a Lospec palette.
* **Community LoRAs** (Pixel Art XL, Pixel Party XL) ask for an 8x NEAREST
  downscale. The usual workflow is grid detect → downscale → quantize
  (ComfyUI-PixelArt-Detector: 58k colours → 20). One SDXL LoRA trained on
  16 px icons upscaled by NEAREST gets a true lattice, but fragments
  subjects at full strength.
* **Academic work** is small and low-resolution:
  * SD-πXL distils a score into a palette image through Gumbel-softmax, so
    the output is exactly palette-indexed, but it is slow per image.
  * PixDiff-PIG is a tiny DDPM for sprites with k-means palettes and OKLab.
  * Palette-Adapter (CGF 2026) and palette guidance (ACM MM 2025) improve
    palette adherence but never make it exact.

That is the gap we have: true pixel art from 170 to 1,400 px native,
measured, with the grid and palette inside the model and not only after it.
`clean` is already a better snap than the community's, since § 14jn reads
it at 0.94–0.99 scale recovery.

**Pretrained pixel-space generators now exist, which is new in 2026.** They
remove problem 1 entirely while keeping pretrained semantics:

| model | params | space | licence | resolution | text encoder | fine-tuning |
|---|---|---|---|---|---|---|
| **Iris-3B** (SperidLabs, 2026-10-07) | 3B | pixels, 16×16 patches, PiT head | Apache 2.0 | ~1 MP, 7 aspect buckets | Qwen3-VL-4B (frozen) | training code released; a community rank-64 LoRA exists; 4-step Turbo |
| **HiDream-O1-Image** (2026-05) | 8B | pixels, unified transformer, no VAE, no separate text encoder | MIT | to 2048² | built in | DiffSynth-Studio and ai-toolkit LoRA scripts; FP8 inference ~10 GB at 2048² on 12 GB cards; training VRAM unverified |
| **PRX Pixel** (Photoroom, 2026-07) | ~7B | pixels, x-prediction, REPA (DINOv3) + LPIPS/DINO losses | Apache 2.0 | 1024 | Qwen3-VL | diffusers; no fine-tune docs |
| FLUX.2 klein-base-4B (baseline) | 4B | latent, 32-ch VAE | Apache 2.0 | ≤1024 for LoRA | Qwen3 | mature (ai-toolkit, musubi, BFL guide); multi-reference editing (style/character) |
| Qwen-Image-2.1 (2026-09) | 7B | latent, 64-ch **RGBA** autoencoder | research licence (fine for a private model) | | Qwen3-VL-8B | a community decoder-only fine-tune exists (Texture-Fix-VAE) |
| Z-Image (2026-01) | 6B | latent | Apache 2.0 | | | ai-toolkit, musubi |

Iris-3B also **converted klein-4B to pixel space** (a new input projection
and pixel head, 30k steps) and published how. That is a recipe for "klein
without its VAE" if we wanted klein specifically. Its own finding is that a
pixel prior did not beat the latent one on depth and restoration, and that
it leaves a faint 16×16 patch grid in dense outputs. That faint patch grid
is something to watch on pixel art, where the patch and the art grid can
interfere.

**Methods that carry over:**

* **Decoder-only VAE fine-tunes keep the latent space** (UltraFlux on FLUX,
  Texture-Fix-VAE on Qwen-Image: ~5k steps, LR 3e-5, top two decoder stages
  and the head). Their loss notes: pure MSE blurs, LPIPS checkerboards, and
  an adversarial term sharpens. Nobody has tried this on pixel art.
  **PiD** (NVIDIA, 2026-05) replaces the decoder with a 4-step pixel
  diffusion that decodes and upsamples 4–8x. That is the heavy version of a
  "decode straight to the native grid" decoder.
* **Resolution beyond training, training-free:** DyPE (FLUX to 4K+, no extra
  cost), MultiDiffusion/tiling (averaged overlaps; repeats objects), HiPrompt
  (local captions per tile against repetition), PixelRush.
* **Reward fine-tuning that needs no likelihoods:** DiffusionNFT (ICLR 2026)
  trains from clean samples and their rewards, so any sampler works,
  including one with a snap in it. Flow-GRPO, Direct-Align/SRPO (FLUX, with
  negative rewards against over-saturation), and cheaper follow-ups
  (DiffusionRVGE, V-GRPO). Rewards can be rule-based, which is the point
  here: grid integrity and palette size are rewards `clean` computes.
* **x-prediction suits a snap.** The model's x̂ at each step is an image,
  so `clean` can project it onto a grid and palette mid-sampling (JiT,
  PixelU and PRX all predict x).

## Options (open)

Each option is grouped under the problem it attacks. They combine; they do
not compete one for one.

**A. The base: where semantics come from**

* **A1. A pretrained pixel-space model + LoRA, at 1–2x.** Iris-3B first, as
  the one that fits the card. HiDream-O1 if 8B trains. This removes the VAE
  problem, and at 1–2x most targets fit ~1 MP natively.
  *Risk*: the 16×16 patch head's own grid against the art's grid, and
  priors trained at 1024-scale photographs seeing art at 1x.
  *Gate (~1 h)*: an SDEdit round trip (noise real 4s and 5s to t ≈ 0.3–0.5
  and denoise) at 1x / 2x / 4x, scored with § 14jn's structure metric by
  palette gap, beside LoRA memory and s/step at 1 MP on the 4070.
* **A2. klein latent + a pixel-art decoder.** Fine-tune the decoder only, on
  4x upscales, with a loss that punishes drift (palette-nearest or
  per-cell variance terms, maybe adversarial). Optionally decode to the
  native grid.
  *Gate (~1–2 h)*: 4x structure ≥ today's 8x in every gap band.
  *Ceiling*: 256 native at 1024, and larger only by tiling.
* **A3. Convert klein to pixel space ourselves**, on pixel art, by Iris's
  recipe. Only if A1's models lose to klein on semantics.
* **A4. From scratch** (the sprite model). It stays for sprites. For 4/5
  scenes, problem 5 argues against it, unless the latent-to-pixel recipe
  (2608.16887) is applied.

**B. Size beyond one canvas.** Train on grid-aligned crops at the base's
native size. Generate the >1 MP tail with DyPE or tiled sampling, measured
for object repetition.

**C. Grid and palette inside the model.**

C1 and C4 fix the output after the model has made it. The owner wants the
model itself to learn the grid and palette from its loss and data, so these
two are baselines to beat. [Learning pixel art at the root](learning-pixel-art.md)
has the native-grid, categorical-loss routes that replace them, and
[dithering](dithering.md) has what those routes must add for the 5s'
dithered shading (§ 14jo).

* **C1. Snap inside the sampler**: `clean` on x̂ at late steps.
* **C2. Palette conditioning**: train with the target's own palette as an
  input, as a sparse histogram in the style of Palette-Adapter, so a user
  can pass one at generation.
* **C3. Rule-based rewards** in the reward stage (D2): grid integrity, cell
  flatness, palette count, close-shade separation.
* **C4. A final `clean` snap**, always. It is the floor, not the solution.

**D. Getting to the 4s and 5s.**

* **D1. A supervised quality anneal**: all gated → `pref_pred` ≥ 3.5 →
  ≥ 4.0 → the owner's human 4s and 5s (3,161 images), with a low LR and
  replay, which [data selection](data-selection.md) already describes for
  the sprite model.
* **D2. Reward fine-tuning** (DiffusionNFT-style, LoRA) on the taste head
  plus C3's rules, checked by an owner blind side-by-side, because a ridge
  on SigLIP2 can be gamed.

**E. Measurement.** `pad bench gen` (TODO 92) runs first. Its structure and
palette scoring is § 14jn's, and the taste head plus a blind side-by-side
stand in for "like a 4 or 5".

The cheapest gates that decide the most come first: A1's round trip and
memory, then A2's decoder fine-tune. Both are an hour or two of card and
need no training-set build.

## Sources

Retro Diffusion: [runware.ai](https://runware.ai/blog/retro-diffusion-creating-authentic-pixel-art-with-ai-at-scale),
[scenario](https://help.scenario.com/en/articles/retro-diffusion-models-the-essentials/) ·
PixelLab: [docs](https://www.pixellab.ai/docs/ways-to-use-pixellab) ·
pixie.haus: [config](https://pixie.haus/resources/getting-started-configuring-the-ai-pixel-art-generator) ·
community workflow: [pixel-perfect output](https://aigaming.nuilab.org/workflows/pixel-perfect-output/),
[pixel-icon LoRA](https://huggingface.co/lizozom/pixel-icon-lora-sdxl) ·
SD-πXL: [2410.06236](https://arxiv.org/abs/2410.06236) ·
PixDiff-PIG:
[researchgate](https://www.researchgate.net/publication/398825200_PixDiff-PIG_Palette-Informed_Diffusion_for_Pixel_Art_Generation)
·
Palette-Adapter: [CGF 2026](https://diglib.eg.org/handle/10.1111/cgf70384) ·
palette guidance: [2508.08754](https://arxiv.org/abs/2508.08754) ·
Iris-3B: [2610.09450](https://huggingface.co/papers/2610.09450), [weights](https://huggingface.co/speridlabs/iris-3b) ·
HiDream-O1: [weights](https://huggingface.co/HiDream-ai/HiDream-O1-Image),
[2605.11061](https://arxiv.org/abs/2605.11061), [FP8](https://huggingface.co/drbaph/HiDream-O1-Image-FP8),
[DiffSynth](https://diffsynth-studio-doc.readthedocs.io/en/latest/Model_Details/HiDream-O1-Image.html) ·
PRX Pixel: [blog](https://www.photoroom.com/blog/prx-pixel-photoroom-s-open-source-pixel-space-image-model),
[weights](https://huggingface.co/Photoroom/prxpixel-t2i) ·
pixel-space T2I training: [2608.16887](https://arxiv.org/abs/2608.16887) ·
PixelDiT: [2511.20645](https://arxiv.org/abs/2511.20645) ·
klein LoRA: [HF blog](https://huggingface.co/blog/black-forest-labs/flux-2-klein-lora),
[BFL](https://docs.bfl.ml/flux_2/flux2_klein_training) ·
decoder fine-tunes: [Texture-Fix-VAE](https://comfyui-wiki.com/en/news/2026-09-24-texture-fix-vae-qwen-image-2-1),
[UltraFlux](https://www.emergentmind.com/topics/ultraflux) ·
PiD: [2605.23902](https://arxiv.org/abs/2605.23902) ·
pixel-equivalence: [2512.05198](https://arxiv.org/html/2512.05198) ·
DyPE: [2510.20766](https://arxiv.org/abs/2510.20766) ·
HiPrompt: [IJCV 2026](https://link.springer.com/article/10.1007/s11263-026-02736-z) ·
PixelRush: [2602.12769](https://arxiv.org/abs/2602.12769) ·
DiffusionNFT: [2509.16117](https://arxiv.org/abs/2509.16117) ·
Flow-GRPO: [2505.05470](https://arxiv.org/abs/2505.05470) ·
SRPO: [2509.06942](https://arxiv.org/abs/2509.06942) ·
DiffusionRVGE: [2610.22973](https://arxiv.org/html/2610.22973)
