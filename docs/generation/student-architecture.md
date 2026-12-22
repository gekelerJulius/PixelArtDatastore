# The student's architecture: what a small from-scratch model should be, for pixel art

*2026-10-23. The question: now that we train our own model, which architecture fits pixel art on one 4070.
The constraint is that it must still take what Iris and the other pretrained models know.
Every paper cited here was read from its PDF (papers/README.md). The expected effects are my estimates
from those papers' ablations, not our measurements, and the kill-gate on each entry is how one becomes a
measurement.*

## What our case fixes before any paper is read

1. **The output is a native-grid image, so the grid can be exact by construction.** `clean` restores every
   image to its native grid. A student that generates native pixels and is shown through an integer NEAREST
   upscale *cannot* produce an off-grid pixel. The Iris LoRA works in display space at K=2 and has to
   learn the grid. Its patch_seam and off-grid measurements are a cost the student does not pay. Of the
   goal's three criteria (palette, grid, dithering), grid comes free; the other two do not.
2. **Sizes run from a 16 px sprite to a ~400-512 px scene (the owner's 5s: p50 400 px).** At patch 4, a 400²
   scene is 10,000 tokens and a 128² sprite is 1,024. A flat transformer with global attention at patch 4
   is fine for sprites and quadratic for scenes, and scenes are the priority.
3. **A palette is global and a pixel decision is local.** The palette is one colour set shared by the whole image,
   which needs global context. A 1 px outline, a dither checkerboard and an anti-aliasing step are
   decided in a 3x3 to 8x8 neighbourhood. So the architecture should keep its global context coarse and its
   per-pixel decisions local, and both papers that set out to fix pixel detail (DeCo, PixelU) land there.
4. **The teacher is in another space, but the bridge between the spaces is exact.**
   Cross-Space Distillation (2606.32020) needed a learned bridge between a teacher's latent grid and a student's,
   and named resolution and latent mismatch as the barriers that matter. Architecture mismatch was "comparatively
   minor".
   Ours is deterministic in both directions. Student to Iris is a NEAREST upscale by K. Iris's x0 back to
   the student is avg_pool(K). Iris's noise maps by eps_n = avg_pool(eps)·K and t' = t/(K(1−t)+t),
   which is current-recipe.md's design. SD-πXL (2410.06236) proves the other half: gradients from a big
   photo-trained teacher through a NEAREST upscale into palette logits give crisp pixel art.
5. **Data: millions of captioned images, not 26 thousand.** ImageNet-T2I (2502.21318) reached GenEval 0.67
   from 1.2M images. Dense captions were most of that (short captions 0.11 against long 0.55).
   Compositionality was flat from L to H, so it is data-bound, not capacity-bound. A pixel-space model did not
   overfit 1.2M images, and CutMix and crops *hurt* pixel-space models. The gate's 26,218 pref ≥ 4 rows are a
   finetune set. Pretraining belongs on the gated corpus, which is ~7.9M live images.
6. **One 4070, 12 GB, bf16.** HDM (2509.06068) trained a 343M from-scratch T2I model on one domain in
   385 h on 4x RTX5090. That's ~3-4 weeks of our card for the equivalent, so the levers below are judged by
   samples per hour as much as by quality per sample.

## The decisions, and what the literature says about each

### Backbone shape

| option | what it is | for us | cost |
|---|---|---|---|
| **A. flat U-ViT (PixelU, 2606.27760)**: today's gate | one transformer at patch 4, long concat skips, one 2x2 downsample | best-ablated at 128²; global attention at every block makes 400² scenes 10k tokens, which is quadratic | built (probes/sprite_gate.py) |
| **B. hourglass (HDiT, 2401.11605)** | pixel-unshuffle levels; **global attention only at the coarse levels** (16²-32² tokens), neighbourhood attention at the finer ones; lerp/add skips | linear in pixels, so one model covers sprites to 512² scenes. Axial RoPE "removes patch artifacts", which is our seam problem. torch 2.14's `flex_attention` gives the 2D window without NATTEN | ~1-2 days to build and bench |
| **C. coarse transformer + pixel decoder (DDT 2504.05741, DeCo 2511.19365)** | most of the parameters in a patch-8/16 transformer, then a small decoder at patch 1 (DeCo: attention-free, d=32, 3 blocks, 8.5M, per-pixel adaLN from the coarse token; DDT: conv decoder ≈ attention) | the cheapest scalable shape: a 400² scene at patch 8 is 2,500 global tokens. DDT measured that the bottleneck is semantic encoding at high noise, so capacity belongs in the coarse half. DDT can reuse the encoder across adjacent sampling steps | ~1 day: A's code with a new head |

B and C converge: both keep global context coarse and decide pixels locally, which is point 3 above. C
replaces B's fine local-attention levels with a per-pixel decoder. PixelU's evidence against pixel decoders
(they add little under x-prediction) was measured at patch 16 on photos. Our 1 px detail is the signal,
and C is what that question costs to answer. Skip merge: PixelU found concat best in a flat U-ViT, and HDiT
found lerp ≈ add ≫ concat in a hierarchy. Each claim holds in its own shape, so take the merge that matches the shape.

### Resolution: native size, packed (NiT 2506.03131, HDM, PixelFlow 2504.07963)

- **NiT:** pack variable-size images into a fixed token budget with a varlen/document attention mask, and use axial 2D
  RoPE.
  Zero-shot to unseen sizes and aspects; models with absolute position embeddings fail there. No pad, no crop.
  It replaces the gate's "128 canvas, pad masked", where the pad is pure waste: 41% of the gate's rows don't fit at all.
- **HDM's position-map crop:** train on crops of a big scene that carry their global coordinates, then sample
  the whole canvas. That covers scenes past the packing budget, and position-map edits give zoom and camera control as a
  by-product.
- **PixelFlow:** a cascade from coarse to fine with one shared model, where an 8x8-token start ≈ the uncascaded
  baseline at lower cost. Its resampling is bilinear, which is wrong for us. The cascade idea is mostly
  subsumed by B/C, and our native grid already *is* the free low-resolution stage.

### Text: per-token states, not one pooled vector

The gate conditions on one pooled Qwen3-Embedding vector, and that is likely its weakest link.
- Every T2I paper read here uses per-token LLM states: ImageNet-T2I, DiT-Air (2503.10618), HDM (Qwen3-0.6B final state),
  PixelGen (Qwen3-1.7B), PixelFlow (Flan-T5).
- DiT-Air: in-context concatenation of text and image tokens with **one shared adaLN** ≈ MMDiT at 34% of
  the params. The middle layer plus the ~3/4-depth layer beats the last. Validation loss does not measure prompt
  following.
- At our size, in-context text at the coarse level is cheapest: ~64 text tokens beside 1-2.5k image tokens.
  The alternative is cross-attention, which PixelFlow, NiT and SnapGen use (SnapGen from the first stage).

### Where the semantics come from (the point the owner made: a small model only works with borrowed knowledge)

| source | what it gives | the domain-gap answer | evidence |
|---|---|---|---|
| **Iris KD at high t** (current-recipe.md) | layout, concepts, prompt following; output x0 through the exact bridge | weight per t = min(L_T, L_S)/L_T **measured** on held-out reals, so where Iris's low level is wrong the reals win | SnapGen (2412.09619): output KD alone was unstable under the capacity gap; output plus **last-layer feature KD** (2-conv projector) gave +5 GenEval. SnapGen weights the teacher most at t→0 and t→1; our gap argues for high t only |
| **Iris feature KD** | the teacher's last-layer tokens aligned to the student's coarse level | features at high t only, same w(t) | SnapGen; free once the teacher forward runs anyway |
| **REPA from a frozen encoder** | faster convergence, structure | choose the encoder by **LDS on pixel art** (iREPA 2512.10794: gFID follows spatial structure, \|r\| 0.85, not probe accuracy, \|r\| 0.26); conv projector + spatial norm; weight 0.01-0.1; stop early | PixelU +REPA 30.88→26.86; PixelREPA (2603.14366): plain REPA *hurts* JiT at 256 late ("feature hacking" on images that are pixel-diverse but semantically clustered, which describes pixel art, recolours at cos 0.99); its masked adapter fixes it |
| **self-made target** (Self-Transcendence 2601.07773) | REPA without an outside encoder: warm-up model, then its CFG-guided feature as the target | sidesteps pixel art being OOD for DINO | ≥ REPA on SiT/LightningDiT, but it costs a second run |
| **perceptual loss on x_θ** (PixelGen 2602.02493) | x-prediction makes a loss on the predicted image free | in *our* measured space (palette, edges, isolated pixels, the pixel discriminator's features), not LPIPS-VGG's photo prior; gated off at high noise | 23.67→7.53 FID with LPIPS + P-DINO; ungated it hurt recall |
| **DMD2 phase 2** (2405.14867) | few-step student; teacher score minus an online fake critic, **plus a GAN on real data** | the GAN on our real pixel art corrects the teacher's low-level statistics at the distribution level, so the student can beat the teacher | without the GAN, SDXL came out oversmoothed; without DM, alignment was poor. Three networks, so after a pretrained student exists |

### Output head

- Linear unpatchify (today's).
- DeCo's per-pixel decoder (option C).
- **Palette logits:** per-pixel logits over a per-image palette, decoded by Gumbel-softmax (SD-πXL), which makes the
  palette exact by construction. Our earlier palette fitting measured where a snap after the fact falls short,
  so this is the principled form of what the post-process tries.
  It needs a palette prediction (a set head at the coarse level) and is the riskiest item here. Ask it only once grid
  and composition are solved.

### Training efficiency (each is samples per hour, so each compounds with everything else)

- **TREAD (2501.04765):** route 50% of random tokens from block 2 to block B−4 as identity. DiT-B 43.47→21.34 FID,
  1.86→3.03 it/s, composes with REPA. 0.75 is worse. A short unrouted finetune helps CFG. HDM ran it at
  0.5 throughout and used it as free autoguidance (route more for the unconditional pass). No parameters, a few lines.
  MicroDiT's deferred masking (75% drop after a 4-block mixer) and MaskAlign are the same family.
  TREAD loses no information and needs no loss mask.
- **Muon:** `torch.optim.Muon` is in our torch 2.14. PixelART (2609.22789): +0.91 dB over AdamW on flat-colour
  design content, the closest published domain to ours. One line.
- **t sampling:**
  - Terminal-boosted t (PixelART: a 10% mixture near pure noise, which is where discrete choices like which colour and
    which object get made).
  - A logit-normal shift toward noise (DDT, MicroDiT −0.6). Our T_MU sweep already measures this.
- **Coarse-to-fine targets** (Observation Operators 2608.21885): a low-passed x0 target at high noise, consistent across
  backbones. Ours must be the NEAREST/mode downsample, never a blur. probes/band_t.py already has the
  per-band t* to set the schedule.
- Ignored: memorization is not a risk at millions of images and a 4070's step budget (2505.16959,
  2605.06077). A held-out loss beside the train loss is the free monitor. Smaller batches reached better peak
  fidelity there, so 12 GB is no handicap on that axis.

## Three combinations

All three share the native grid, packing with axial RoPE, per-token Qwen text, x-prediction with the v-loss,
TREAD, Muon and Iris KD at high t. They differ in where the pixel decisions are made.

| | **A+: PixelU, upgraded** | **C: coarse transformer + pixel decoder** (my pick) | **B: native hourglass** |
|---|---|---|---|
| shape | today's gate; text in-context; patch 4 | ~150-250M transformer at patch 8 (global attention, text in-context, REPA/KD here) + 3x3-conv/MLP decoder at patch 1 with per-pixel adaLN | patch 2 → 4 (2D neighbourhood attention via flex_attention) → 8/16 (global) and back, lerp skips |
| sprites | best-understood; ready soonest | as good, if the decoder holds 1 px detail (the risk) | as good |
| 400-512² scenes | 10-16k global tokens: slow, ~6-10x a sprite step | 2.5-4k global tokens: fits | linear; fits, the best fine detail |
| build | ~½ day | ~1 day | ~2 days, with flex_attention compile risk |
| main risk | scenes never fit the card's budget | seams at period 8 and dither across block edges (the conv decoder and RoPE are the defence; patch_seam measures it) | local-attention speed on the 4070; most code |
| expected | sprites: crisp, grid exact, composition limited by data and text; scenes: a second model or patch 8 | **one model for sprites and scenes**, ~2-3x A+'s samples/h at scene sizes | like C at higher fine-detail quality, slower to get running |

## Kill-gates: each is minutes, before its arm is booked

1. **Step price per shape.** s/step and memory for A+, B and C at 128² and 400² in bf16 with compile, 200 steps each,
   card utilisation beside the rate.
   Decides whether A+ can do scenes at all.
   **Measured for C (§ 14kc, throughput.md):** 1.90 Mpx/s at 512², 2.83 at 128², with the card saturated and 5-6 GiB in
   use.
2. **Encoder LDS on pixel art.** DINOv2-S, DINOv3-S, SigLIP2-ours, SAM2-S and Iris-LoRA's hidden layers on a few hundred
   scenes.
   It chooses REPA's target, or rules REPA out, before any training run.
   **Measured (§ 14kd, embedder.md):** DINOv3-B 0.128 on scenes and SAM2.1-S 0.127 on sprites, against the pixel floor's
   0.008. SigLIP2 is 0.047. REPA stays in, and its scene target is DINOv3-B.
3. **Iris's bias per t.** The measurement current-recipe.md already specifies, on held-out scenes. It sets w(t), and
   where it is 0 there is no teacher term to build.
4. **Text: pooled vs per-token.** The same arm, 25 minutes each, on the loss and on caption-retrieval of the samples.
   Validation loss alone does not measure this (DiT-Air).

## The order I'd run, by value per hour

1. Kill-gates 1-3: an hour of card, and they decide the backbone, REPA and the KD weight.
2. **C** with per-token text, TREAD and Muon on the gate's data, against today's A at equal wall-clock (the queued
   chain_gate is A's baseline).
3. Add Iris KD at high t, with w(t) from gate 3.
4. Pretrain on the gated corpus with packing at native sizes, then finetune on the 4s/5s.
5. REPA/feature KD if gate 2 finds an encoder with structure on pixel art.
6. Phase 2: DMD2 with a GAN on our reals, for few-step sampling and the last of the domain gap.

Palette logits and the coarse-to-fine target stay behind these until grid and composition are solved.

## The owner's choice (2026-10-23)

C first: a coarse transformer plus a per-pixel decoder. The order: the four kill-gates, then C with the shared upgrades,
then Iris KD at
high t, then the corpus pretrain, then REPA and DMD2. The queued chain_gate keeps running as A's from-scratch
baseline, the one C has to beat at equal wall-clock.

**C's first real-data run (`student/all_kd`, 2026-10-23).** This ran 3600 s on `DATA=all`, sprites plus the 128-512
px scenes, with per-token text and no KD. That makes it the baseline: the cache it was meant to read had crashed.
It took 13,690 steps at 1.82 Mpx/s with the card at 96-100%. The held-out loss was flat over the last 250 s, at
1.6x Iris-LoRA's at t 0.1, 1.3x at t 0.5 and 1.2x at t 0.95. Scored on `scene128`:

| | pixel | SigLIP | named | recall | R@1 |
|---|---|---|---|---|---|
| C raw | 0.806 | 1.000 | 1.000 | 0.004 | 0.039 |
| C + deploy's palette finish after the fact (`probes/student_pal.py`) | 0.811 | 1.000 | 0.932 | 0.012 | 0.023 |
| Iris tmu1, deploy | 0.690 | 0.923 | 0.893 | 0.612 | 0.883 |

The palette is not the gap. Raw, C writes a continuous colour per pixel: 97.5% of pixels are isolated, against
the reals' 3%, and the median image has 28k colours against 34. The finish repairs the named statistics and
the dither correlation (-0.15 -> +0.53). It leaves the pixel CNN where it was, and SigLIP still separates every
image. The samples have the layout and colour of scenes (sky, cloud, grass, interiors) but no objects, and
almost no retrieval from their prompts. So what is missing is content and text binding. One hour on 12k images
does not buy them, and this is the yardstick for the KD arm (`chain_kd2`) and the corpus pretrain.

**The KD arm (`student/all_kd2`, 2026-10-23) changed nothing.** Same run, plus `KD=scratchpad/iris_kd`: Iris's
x0 on 24,064 cached draws, weighted `min(1, V/L_T)`, which is 1.0 at every t but 0.1 (0.753). The cache stopped
there - `probes/iris_kd_cache.py` ran out of memory in Iris's Qwen3-VL text embed at chunk 47 of 62,124 images and
nothing retried it - so KD covered two fifths of the training images. 13,785 steps; the held-out loss at the end
was 0.0028 / 0.0262 / 0.1745 at t 0.1 / 0.5 / 0.95, the baseline's curve within its own step-to-step wobble.

| | pixel | SigLIP | named | recall | R@1 | dither |
|---|---|---|---|---|---|---|
| C, no KD (`all_kd`) | 0.806 | 1.000 | 1.000 | 0.004 | 0.039 | -0.148 |
| C, KD (`all_kd2`) | 0.774 | 1.000 | 1.000 | 0.000 | 0.031 | -0.027 |

The pixel CNN's 0.03 is inside the run-to-run noise at n=256. An hour of Iris's targets on 12k images does not buy
content or prompt binding any more than an hour of the data did, which is the reading `where-we-stand.md` gave
before the run: the student is short of images, not of targets. The corpus pretrain is next for C; KD returns at
DMD2 time, where the teacher scores the student's own samples instead of the reals, and the cache's OOM gets fixed
then.

**Kill-gate 2's training half (`chain_gate2.sh`, `probes/sprite_gate.py`, 2026-10-23).** This was A at S/p4 (768 x 12,
patch 4, 141M parameters, batch 16) for 1500 s on sprites, with and without REPA to `facebook/dinov2-small` at weight
0.5. The held-out flow loss is a single eval set, so the step-to-step wobble is the only noise floor on hand:

| held-out loss | 300 s | 600 s | 900 s | 1200 s | 1500 s |
|---|---|---|---|---|---|
| A | 0.4345 | 0.3064 | 0.2476 | 0.2343 | 0.2150 |
| A + REPA dinov2-small | 0.5155 | 0.2690 | 0.2516 | 0.2118 | 0.2064 |

REPA ran 5% fewer steps (0.306 s a step against 0.29). It finished 4% lower and was ahead at three of the five
evals. That is the right sign at a size the wobble could make up, from a small encoder that § 14kd did not pick:
DINOv3-B is the scene target. So REPA stays in the plan at step 5 and the corpus pretrain carries it. No
sample-level bench was run on these sprite-only checkpoints.

**Kill-gate 4, text (`chain_text2.sh`, 2026-10-24).** C on sprites for 1500 s each, with per-token Qwen states
against one pooled vector. The held-out loss came out equal: 0.1889 per-token and 0.1875 pooled. Pooled ran
8,385 steps against 6,107 (0.145 against 0.189 s a step, 4.9 against 8.0 GB). Gate 4 asked for caption retrieval as
well, because loss does not measure binding, and these runs drew no samples (`bench_side 0`). At an hour, both
C runs retrieve nothing (R@1 0.03-0.04), so retrieval cannot separate them yet either. Per-token text stays, as
every paper read here uses it, and the corpus pretrain is the run that will show binding.

**The recipe was reviewed before the corpus run (2026-10-24).** Size-shifted t, a power EMA, scene-loss best.pt, Muon
weight decay, a self-ending REPA, no flip on left/right captions, and no held-out near-duplicates in training:
[student-recipe-review.md](student-recipe-review.md).
