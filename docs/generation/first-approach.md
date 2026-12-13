# The first approach: one recipe from the three drafts

**Draft (2026-10-20), not a decision.** This file composes
[the target](the-target.md), [learning pixel art at the root](learning-pixel-art.md)
and [dithering](dithering.md) into one design that can be tried now, with
gates in the order they should run. Each part names the measurement behind
it, and the option it took over the others. Where this file and an older one
disagree (the klein-first [build order](build-order.md), the
[scene model](scene-model.md)), this is the newer proposal. Those files
stand until a gate below changes them.

## The recipe in one paragraph

**Iris-3B's pretrained pixel-space body, LoRA-tuned on integer NEAREST
upscales of our art, with its output head replaced by a categorical head on
the native grid.** The head predicts one exact 8-bit colour distribution
per art pixel. It is trained with cross-entropy, and its expectation drives
an ordinary flow-matching ODE. The model is conditioned on text,
`pref_pred`, `dither`, `n_colors` and native size. It trains on all gated
rows, then anneals on the 4s and 5s. The output is read by argmax at the
last step, straight onto the native grid. There is no VAE, no snap and no
quantiser. `clean` measures the output and never edits it.

## Why each part, and what it replaces

| part | choice | why | what it beat |
|---|---|---|---|
| **body** | Iris-3B (Apache 2.0, 16 px patches, frozen Qwen3-VL-4B text encoder, training code released) | Pretrained composition without a VAE. klein's VAE merges shades under 4 levels apart (0.116 kept) and needs 8x (§ 14jn). Iris is the one pixel-space model that fits the 4070. | klein + LoRA + `clean` (the target's A1 against A2/C4). HiDream-O1 is 8B and its training VRAM is unverified. Training from scratch is the control, not the lead. |
| **grid** | native grid as the output space (O2/O3) | The grid is right by construction. At 4x, one 16 px Iris patch holds exactly 4x4 art pixels, and 1 MP covers 256² native, the `pref_pred` ≥ 4 median. | Learning the grid at k× and snapping it afterwards (C1/C4) |
| **loss** | CE over 256 levels per channel (O3), x̂ = the head's expectation (L2, CDCD shape) | MSE pays almost nothing for a 2-level error, and that is klein's drift. CE pays the full price. The head can hold "a or b" as two peaks instead of their mean. The last step's argmax is the model's own discrete choice. | Stock velocity/MSE head + snap: the control arm, same body and data |
| **sampler** | continuous ODE, categorical read only at t = 0 | The ODE makes joint choices: it breaks a dither's phase once and the rest follows, so it can draw an ordered dither and not speckle (dithering.md D2) | Masked discrete diffusion (L1), which speckles at few steps by construction |
| **dithering** | the `dither` condition (D6) by default; the multi-scale tone loss on samples (D1) as an arm | The 5s dither 8x as often as the 2s and 3s, and 80% of dithered pairs have no palette colour at their midpoint (§ 14jo). The condition is free. D1 was the arm until gate 0 measured it: on the toy it costs −0.074 [−0.112, −0.037] of ordered windows, and the plain flow already dithers (§ 14jp). | A fixed Bayer head (D3, a crutch); GANs (D5) until a gate shows they are needed |
| **quality** | condition on `pref_pred`, then anneal ≥ 4 and on the owner's 3,161 human 4s and 5s, then reward | The model learns what separates a 2 from a 5 out of 1.85M rows, not 130k | Training only on the top slice |
| **palette** | learned from CE plus the `n_colors` condition | The simplest form that can be exact | The per-image palette with pointer head (O4), held back until near-duplicate colours show it is needed |

Why CE helps even though the ideal MSE denoiser and the CE expectation are
the same function: the difference is in what each pays for while learning
it. At low noise the right colour is 2–4 levels from a wrong one. MSE scores
that as ~10⁻⁴ (on a 0–1 scale) and CE scores it as a wrong class. So CE learns exact
colours where MSE settles for drift. This is the assumption gate 3 tests.

## The training step

1. **Data.** Rows come from TODO 153's set: gated live rows where `clean`
   found the scale confidently, preferring lossless rows (JPEG has already
   eaten its dither, dithering.md). Each row is a grid-aligned native crop
   of at most 256² at k = 4 (512² at k = 2), with alpha composited onto one
   fixed background (CLAUDE.md "alpha is not a colour"). The default crop is
   128² native (512² display): the step costs the same per token at both
   sizes, so 256² is 4.2x the card per image (1.64 against 0.39 img/s,
   § 14jr) and is kept for a short last stage if one is wanted. Augmentation is
   flips, right-angle rotations and grid-aligned crops only
   ([augmentation](augmentation.md)), which keeps a checkerboard a
   checkerboard. Each author is weighted `1/sqrt(n)` (153).
2. **Conditions.** The caption (`nouns.captions` or a stored caption, as
   Qwen3-VL-4B features, which are 61 KB per token and about 7 TB for the
   corpus (§ 14jr), so they are encoded in chunks that swap with training
   on the card; the 4B encoder never shares it), `pref_pred`, `image_stats.dither`, `n_colors`
   and the native w×h. Each is dropped about 10% of the time for CFG.
3. **Noise at display resolution.** x₀ is the native image. The training
   input is xₜ = (1−t)·up_k(x₀) + t·ε, with ε iid per display pixel, which
   is Iris's own noise distribution. A k×k block of noise averages to σ/k
   per art pixel, so the art's effective SNR is k² higher than the display
   pixels say. **The timestep shift must move toward high noise**, and gate
   3 sweeps it.
4. **Head.** A new per-token layer from Iris's last hidden state to
   (16/k)² art pixels × 3 × 256 logits replaces the pixel head. Loss: CE
   against the native colour of each channel. Pixels where the composited
   source had alpha 0 are masked (or the background is a class; this is
   decided at gate 3).
5. **Dithering arm (D1), out of the default since gate 0** (§ 14jp: it cost
   ordered windows in every seed). Kept only as a fallback with a weight
   sweep, if gate 4 shows speckle. At t < 0.2, draw a straight-through Gumbel sample
   ŝ from the head and add Σₖ wₖ‖boxₖ(ŝ) − boxₖ(x₀)‖² for k ∈ {2, 4, 8}.
   At low noise, xₜ has already fixed the dither's phase, so the coarse
   term rewards an ordered pattern over noise without fighting CE.
6. **Precision and checkpoints.** bf16 autocast, LoRA rank 64 on the body,
   the head fully trained, full activation checkpointing (nothing lighter
   fits 12 GB even at 512², § 14jr). `last.pt` on a 30-minute
   train-time clock, `best.pt` when the bench improves. Run through
   `./gpu-job.sh` with the pipeline stopped.

**Sampling.** Run the ODE at about 28–50 steps with v = (xₜ − up_k(x̂))/t,
CFG on text and `pref_pred` = 5, and `dither` set to whatever the user
wants. At the last step, take the argmax per channel. The result is an
exact-colour image on the native grid, and display is an integer NEAREST
upscale. **The categorical is never sampled independently per pixel at
intermediate t.** That is the speckle route (dithering.md), and the ODE
makes the joint choices instead.

## What the bench reads (TODO 92)

Grid integrity is 1 by construction here, so the bench reads what can
still go wrong:

* **Colour-count histogram** against the training set at the same
  `pref_pred` and `n_colors`, plus the **near-duplicate share**: colours
  within 4 levels of another colour in the same output that a target at the
  same band would not hold. This is O3's risk, and if it fails, O4 is next.
* **Dithering**: `dither.of` rate per condition value against the
  training set's band (§ 14jo), the speckle share, and the off-palette
  midpoint share (evaluation.md's row).
* Prompt cosine, `medium.notpix_of`, memorisation, and `pref_pred` of the
  outputs. The taste head is dither-blind at 384 bilinear, so it is never
  the only quality number.
* **An owner blind side-by-side**, 100 cards against the control arm.
  "Like a 4 or 5" is the owner's to say.

## Gates, in order

None of gates 0–2 waits on a training set or on the bench.

| # | what | cost | kill / decision |
|---|---|---|---|
| 0 | **The toy, on CPU.** Train tiny models on synthetic two-colour ramps and dithered shapes: a flow model with a categorical readout (this recipe), the same ± D1, factorised CE sampled in parallel, and masked diffusion at 1/4/16 steps. Read the speckle share and box-4 tone against Bayer (dithering gate 1, plus the continuous arm). | an hour, no card | If the continuous route speckles too, D1, or D3's tone+pattern head, becomes required, not an arm. **Done: no speckle; D1 hurts (§ 14jp).** |
| 1 | **Iris round trip.** SDEdit real 4s and 5s at t ≈ 0.3–0.5 at 1x/2x/4x, scored with § 14jn's structure metric by palette gap and `dither_vae.py`'s checkerboard survival. | ~1 h card | Picks k. If no k beats klein at 8x, the body falls back: see below. **Done: k = 4, the body stays (§ 14jq).** |
| 2 | **Memory and rate.** LoRA plus the new head at 1 MP, bf16, cached text, 200 steps, `nvidia-smi` beside the rate. | ~30 min | Must fit 12 GB. If it does not, use smaller crops before giving up. **Done: fits, 1.64 img/s at 512² (§ 14jr).** |
| 3 | **Head-only probe.** Freeze the body, train only the head on ≥ 3.5 crops (an ad-hoc gated query is enough), and sweep the timestep shift. At matched t, compare exact-colour accuracy and colour count of the argmax against the stock head plus nearest-colour snapping. | 1–2 h | If CE is no better at low t, the loss change buys nothing on this body. Stop and reread. **Done: the kill condition is met for a head alone; CE with LoRA is untested (§ 14js).** |
| 4 | **Short LoRA run.** Head + LoRA with all conditions, ± D1, against the control arm (stock head + the same LoRA + `clean`) at equal steps. | ~a day of card | The bench rows above, plus the owner's 100 cards. This is the go/no-go for the long run. |

**Results so far (2026-10-20).**

* **Gate 0 passed (§ 14jp).** The continuous flow with a CE readout draws an
  ordered dither (0.755 truth windows against 0.101 for independent draws).
  Masked diffusion speckles at few steps. D1 hurts, so it is out of the
  default.
* **Gate 1 passed (§ 14jq).** At k = 4, Iris's one-step estimate through
  t = 0.1 keeps +0.046 [+0.018, +0.078] more structure than klein's
  noiseless VAE, and ties it at t = 0.3. **k = 4.** The stock prior loses
  close shades and dither, which is the head's headroom.
* **Gate 2 passed (§ 14jr), with changes.** 1.64 img/s at 128² native, only
  under full checkpointing. Text is encoded in chunks rather than cached.
  Gate 4's day of card is about 142k crops.

* **Gate 3 failed as specified (§ 14js).** On the frozen body, the CE head
  loses palette-snapped structure to the stock head at every t (−0.177
  [−0.199, −0.157] at t = 0.1). Its exact-colour lead is below the
  most-common-colour baseline. So a head alone buys nothing. The open
  question is whether CE with LoRA beats MSE with the same LoRA. Gate 4's
  control arm already asks that, but a day of card is too much for the
  question, so the reread is a short paired LoRA run (CE against MSE, same
  crops and steps) before gate 4 is booked.
* **Gate 3b failed its kill-gate (§ 14jt).** A head centred on Iris's own
  x0, with a timestep and the pixel stage, reached 0.277 raw exact at
  t = 0.1 in 15 minutes on the frozen body, against the 0.443 modal-colour
  bar, and lost partition while it trained. MSE + LoRA reads 0.842 on the
  fixed partition metric. `ce` (CE through LoRA) was not run, and neither
  was gate 4's palette arm, which was chained behind this head.
* **Gate 4 failed its kill-gate (§ 14jv).** Run alone, the palette arm
  (LoRA + the centred head + 65 palette tokens on the text stream, 900 s)
  moves the output onto a swapped-in palette by +0.00005 [+0.000005, +0.0001]
  against the 0.3 the gate needed. The tokens trained and they perturb 30% of
  crops, but with no direction. Its exact-colour gain at t = 0.1 (0.774
  joint, 0.390 raw) comes from scoring the head over the given palette, a
  readout any arm can use. The win rule's `mse` snapped to the given palette
  was not run.
* **Gate 5 passed (§ 14jw): the grid and the palette are the sampler's
  job.** On every solver step, Iris's x0 is projected onto the k = 4 grid
  and onto a 16-colour Oklab palette (fitted at t = 0.5, frozen at 0.2).
  Every output then lands exactly on both, with no training. The cost is
  -0.015 [-0.056, +0.019] pref against snapping afterwards, and P is 0.994.
  This moves "native grid and palette by design" from the network to the
  sampler. Quality is all that is left: pref ~3.5 against real art's 4.0.
  Gate 6 (`probes/iris_caption.py`) is the LoRA trained on that target:
  26,218 gated, lossless, pref ≥ 4 images, each whole at native 64-192 px,
  with their Qwen3-VL captions. It is sampled through gate 5.
* **Gate 6 draws clean pixel art and stops short on detail (§ 14jx).**
  Outputs are on the grid and palette, crisp and on-prompt, at pixel C2ST
  0.66 and SigLIP C2ST 0.85; SigLIP's separation is the taste axis, and its
  measured form is detail (edge share 0.076 against 0.156). Seven times the
  training and every sampler knob tried left it there, so the objective
  changes: a detail-map loss and a patch discriminator on the predicted x0
  (TODO 160).

After gate 4: the broad run, then the anneal (≥ 4, then the human 4s and 5s,
with replay at low LR). Then reward fine-tuning, DiffusionNFT on the LoRA
(L6), with rewards computed on the native grid: speckle, near-duplicate
colours, colour count against the condition, the taste head, and the owner's
A/B pairs as preferences.

## Fallbacks, and what waits

* **If gate 1 kills Iris,** the body is the from-scratch twin (K2) with the
  same head, condition and loss. PixelART found that T2I initialisation buys
  "marginal" to "no measurable" gain at 4M images, and we have the same order
  of data. TODO 157's sprite model is that twin at small size, and its
  kill-gate runs this head as one arm. klein + LoRA + `clean` (TODO 156)
  becomes the reference arm in the bench, not a step the plan waits on.
* **Held back until a gate asks for them:**
  * O4, palette pointers and recolour consistency: only if near-duplicate
    colours fail.
  * D3's tone+pattern head and D4/D5: only if gate 0 or 4 shows speckle or
    the wrong kind of dither.
  * D7 discrete noise and the masked route: they belong to the discrete body
    this recipe did not pick.
  * K4 distillation.
* **Out of this first try:**
  * Alpha. The targets are mostly scenes, and sprites with alpha are 157's.
  * Outputs over 256² native at 4x. They need DyPE or tiling (the target's
    B), measured for repetition.
  * Reference conditioning (155). It comes after the base works.

## Where this sits in the build order

The [build order](build-order.md)'s steps 1 (153) and 2 (92) are unchanged
and still come first for gates 3–4. Step 3 was "klein scene LoRA". Under
this proposal, gates 0–2 run now, alongside 153. Gates 3–4 take step 3's
slot, and klein's run becomes the bench's reference arm. The sources are in
the three drafts this file composes.
