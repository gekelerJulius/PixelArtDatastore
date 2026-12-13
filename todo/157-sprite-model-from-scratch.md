# 157. Build step 5: the sprite model, from scratch - if it can beat klein

* **Status quo** - designed, not built: a pixel-space diffusion transformer
  at native resolution, x-prediction, REG from the stored `emb_image` and
  REPA from a small encoder on the fly
  ([sprite model](../docs/generation/sprite-model.md), § 14fi), resolution
  stages, then a quality anneal on `gen_set_sprite_anneal` (153, with 50's
  and 86's cuts). No non-pixel phase (done/154). Two shapes are open:
  PixelDiT's patch + pixel levels, and a plain transformer with U-shaped
  skips (PixelU).
* **Improvement** - text -> one sprite on a true native grid, with alpha,
  **better than klein's sprite arm** (156) with `clean` after sampling and
  with the grid snap inside it. Where it can win
  is measured: klein's VAE keeps the drawing on palettes 16+ levels apart
  (0.977) and loses it under 4 apart (0.116, median 54 colours; § 14jn), so
  every row is reported by palette gap. Yardsticks from `pad bench gen` (92): on-grid
  rate after `clean` (if it is poor, open-questions.md's palette-token model
  is the alternative), palette counts and native sizes against the training
  set, prompt cosine, nearest-neighbour memorisation share, and a blind
  side-by-side against klein's arm. The REPA target bench (none, REG only,
  DINOv2-S, DINOv3-S, DINOv2-B, NaFlex-64) and the timestep-shift sweep run
  at a fixed step count before the long run.
* **Code ready** - the kill-gate is (`probes/sprite_gate.py`, `scratchpad/chain_gate.sh`; PixelU only, PixelDiT's pixel
  level is not built, queued as `chain_gate.sh` behind `chain_scene5.sh` on 2026-10-23, ahead of the sampler-only scene
  arms). Kill-gate: s/step and memory at the first resolution
  stage for **both shapes** at two sizes, 200 steps each under bf16 autocast,
  card read beside it, plus the loss at equal wall-clock. The long run is
  booked only if the projected run beats klein's arm on the 200-prompt bench
  at its own first checkpoint, not on faith.
* **Time** - days of card, unmeasured until the kill-gate (~2h for four
  arms). Waits on 153, 92 and 156's sprite arm; the anneal waits on 50 and 86.

**2026-10-20** - put `image_stats.dither` in both arms' conditioning at the
kill-gate (dithering.md D6, free) and read the 200 samples' dither rate and
speckle share by condition. Masked-diffusion arms sweep the step count,
because parallel decoding speckles where the 5s dither (§ 14jo).

**2026-10-23** - the owner asked for the student as the compute lever for scenes, not only sprites: ~40x
Iris-LoRA's images per hour (1/10 the parameters, 1/K² the pixels at the native grid). If the gate says a
student learns, the next arm distils Iris-LoRA's x0 into it at high t only, mixed with the real target,
and learns the pixels from reals below that. Then a scene-canvas gate (native, patch 8, about Iris's
K 2 token count at 1/10 the parameters). Reasoning and costs: current-recipe.md, "Why the LoRA trains at
batch 1" and the distillation table after it.
