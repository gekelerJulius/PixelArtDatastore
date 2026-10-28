# Is iterating enough? The structural limits, the moonshots, and their gates (2026-10-27)

The owner asked for a step back: progress is steady, but "true pixel art indistinguishable from the dataset"
still looks far, and it is unclear whether the current loop gets there. This page reads what limits us at the
level of architecture, not knobs, assesses the candidate paradigms (the owner's and new ones), credits what
earlier pages already explored, and books the cheap gates that decide between them.

## Where the current path stands

The best scene arm today is SANA-0.6B with a corpus LoRA (2 h) drawing the layout, w3 finishing from t 0.6,
and `student_pal`'s palette finish: pixel 0.620, SigLIP 0.988, KID 0.105, R@1 0.891 on scene128
(time-budget.md). Iris + DDO, the best arm ever, is pixel 0.515 / SigLIP 0.869 / KID 0.033 / R@1 0.930, and the
bar ([where-we-stand.md](where-we-stand.md)) is the real-vs-real floor: pixel 0.43, SigLIP 0.475.

**Iris itself is caught by SigLIP 87% of the time, so "match Iris" is not the finish line.** Every arm since
2026-10-20 sits at SigLIP 0.84-0.99, through LoRAs, samplers, refiners, DDO, students and post-processing. That
flat line across very different interventions is the signal that the limit is structural.

## The structural problems

1. **A continuous model on a discrete medium.** Pixel art is a choice per pixel from a small palette on a fixed
   grid. Every body we have run regresses continuous values under an averaging loss, and the grid and palette
   are imposed afterwards (NEAREST canvases, palette fit, Potts). The palette, the grid and dithering are never
   the model's decisions, only corrections applied to it ([learning-pixel-art.md](learning-pixel-art.md)'s
   O1/O2; [dithering.md](dithering.md) shows the per-pixel optimum on a dither is its mean).
2. **The medium holds very little information, and we model it as if it held a lot.** Measured below: a median
   scene has 41 colours, 43% of its 4x4 tiles are one colour, and its palette-blind structure is 9.3 bits per
   tile, about 0.6 bits per pixel. A 256 px scene is ~5 KB of decisions. A model whose unit is the decision
   could be small and fast.
3. **Composition and rendering are entangled.** Composition needs general world knowledge, which only big
   pretrained models have (the student alone: R@1 0.48). Rendering needs exact craft, which only the corpus
   has. Today they meet in one continuous image through a renoise hand-off, and each side damages the other.
4. **The loss is not the judge.** Training minimises an averaging error; the bar is two critics. Only
   adversarial or reward objectives aim at the critic, and on a continuous model they were fragile (DDO's
   critic is the generator, [past-ddo.md](past-ddo.md); § 14kj).
5. **What SigLIP reads is distribution-level, not pixel-level.** § 14ke: the scene critic reads speckle, low
   contrast and missing detail over 8-16 directions, and no post-process reaches it. A representation fix makes
   the pixels exact; it does not by itself move the detail and contrast statistics. That needs a
   distribution-matching objective, so problem 4 is where the SigLIP gap is decided.

## What was already explored (not re-litigated here)

Most of the "discrete" family is already on file. The new material on this page is the measurements below,
the artist-order forward process (B), the VLM director (E) and the ranking.

| idea | where | result |
|---|---|---|
| per-image palette + pointer head (O4), recolours as supervision | learning-pixel-art.md § 1, § 4 | designed, held back |
| masked discrete diffusion over pixels (L1) | § 14jp toy | speckles at 1-4 steps (vocab 0.09-0.52); **ties the flow at 64 steps** (0.758 vs 0.755) |
| MaskGIT palette-index refiner on a soft image | `probes/pix_render.py`, § 14jx | pixel C2ST 0.634 on Iris, SigLIP 0.838: exact and crisp, but adds no detail the soft image lacks |
| categorical colour head on Iris (O3, CE) | first-approach.md gates 3b/4, § 14jt/14jv | failed its kill-gates |
| grid and palette as the sampler's projection | § 14jw | passed: exact at no cost; the residual is quality |
| UniGRPO / DiffusionNFT rewards (L6), DMD2 + GAN (K4, L4) | learning-pixel-art.md § 2-3 | not run on a discrete body |
| raw next-pixel AR | learning-pixel-art.md § 3 | rejected: tokens, slow |

The masked route was set aside for dithering (speckle at few steps). The toy says the step count fixes it, and
the student already spends 50 steps, so that objection is a cost, not a wall.

## The candidates

| paradigm | verdict | why |
|---|---|---|
| more diffusion tuning (today) | composer, not renderer; likely plateaus near Iris | inherits 1 and 4 |
| GAN as the generator | component only | sharp and distribution-matching (the part SigLIP reads), weak on prompts and diversity; best as the critic of D |
| single-pixel AR painter | only inside a coarse-to-fine scheme | exact, but 160k raster steps per scene and poor global layout |
| VLM painting with tool calls | no as painter | imprecise placement, thousands of operations per scene |
| VLM as planner and judge | yes, outer loop (E) | layout plans and rejection are what VLMs are good at |
| artist-process model | yes, via B | no process recordings exist, but the stages can be derived from finished art |

**A. A native renderer: palette + index map, never RGB.** A per-image palette and a pointer head per pixel
(O4), decoded by masked iteration with enough rounds to dither (§ 14jp). Grid and palette are exact by
construction, there is nothing to snap, and a dither is a pattern the model chooses. Palette hue shifts in
Oklab and the 54k recolour families are augmentation that stays in the medium.

**B. Artist-order forward process.** Replace Gaussian noise with the degradations an artist's work reverses:
nested colour merges down to a 2-4 colour flat draft, dithering and anti-aliasing removed. Every intermediate
state is crisp pixel art, so generation runs as an artist works: flat colours, then splits into shading, then
detail, with stages the user can stop or skip ("no dithering"). Measured below: **colour merging gives
artist-like drafts, and resolution pooling does not**, so the chain is colour-first at full resolution.

**C. SANA composes, the native renderer draws.** The LoRA becomes the composer: its draw (or its x0 at mid t)
is the condition, and the renderer decides every pixel. This reuses everything built since 2026-10-27 and puts
pretrained knowledge only where photo-style precision does not matter.

**D. Critic rewards on the discrete renderer.** Exact likelihoods make policy-gradient training exact
(UniGRPO). Rewards: the pixel critic and a SigLIP real/fake head, prompt similarity, palette and cluster
hygiene; critics refitted on a schedule so the renderer cannot exploit a stale one (a GAN with the generator's
update made stable). This is problem 4 and 5's lever, and it is where SigLIP is decided.

**E. VLM director, best-of-N.** Qwen3-VL turns the prompt into a layout plan, reviews 4-8 drafts and sends a
stage back with a note. Sub-second drafts make this fit the one-minute budget.

**F. Learned motif tokens.** Palette-blind 4x4 tiles: the top 4,096 cover 76% and 65k cover 85%. A tile
tokenizer with a per-pixel fallback shortens the sequence and makes a dither phase one decision (dithering.md
D2's patch tokens, measured). Optional: it speeds A, it is not required by it.

**The bet:** C (A as the renderer, trained along B's colour order) → D, with E outside.

**The SANA LoRA is paused at 4 h (s8615), not trained on.** What C needs from SANA is composition, and the LoRA has
not bought any: untuned SANA + w3 from 0.6 was KID 0.082 / R@1 0.914, and ft8615 + w3 from 0.6 is 0.114 / 0.883.
What the LoRA bought is the look (pixel 0.852 → 0.553 through the palette finish), which is the renderer's job in C,
and that number is already under the finish's own floor on reals (0.571), so the critic is reading the finish more
than the generator. SigLIP did not move in 4 h (0.988 → 0.984). Held-out loss fell 0.0017 between 2 h and 4 h. It
also holds 9 GB of the card that gate 2's renderer would otherwise get, and a composer that keeps moving drifts away
from the checkpoint the renderer's pairs were made with. It resumes from `last.pt` if gate 2 dies and the
SANA + finish arm is again the best path; if C passes, the composer question is untuned SANA (better KID and R@1)
or a larger one, not more LoRA.

## Measurements (2026-10-27)

**How discrete scenes are** (`probes/artist_chain.py entropy`, 3,000 random scenes from the scene set, CPU).
Colours per image p10/p50/p90 10 / 41 / 850; 43% of 4x4 tiles are one colour; 1.57M distinct palette-blind
tile shapes over 12.3M tiles; top 16 / 256 / 4,096 / 65,536 cover 0.524 / 0.653 / 0.755 / 0.845; 9.34 bits per
tile. The p90 of 850 colours is the soft-glow and gradient tail (18% of a 400-scene sample have > 300), which a
renderer must still serve: a larger palette, or a residual on top of the indices.

**Artist order** (`probes/artist_chain.py chain`, 400 scenes, contact sheet in
`scratchpad/artist_chain/sheet.png`). Nested count-weighted Ward merges in Oklab at k = 8, 4, 2 against
2x majority-colour pooling:

* k = 4 reads as a flat-colour draft (a portrait's planes, a figure's silhouette and shadow, a tonal underpainting
  of a painting), k = 8 is close to final. Colour merging is a usable forward process.
* k = 2 under count weighting erases small high-contrast subjects (a sea monster merges into the water).
  Down-weighting counts does not fix it, it moves the loss upward: merging on count^0.5 loses the same monster
  at k = 4 and count^0 at k = 8, while count^1 keeps it through k = 4 (`POW=0.5|0`, sheets beside the first).
  A two-tone draft cannot hold a dark-on-dark subject under any colour-only weight, so **B's coarsest stage is
  k = 4**, and k = 2 would need a spatial term (region size or boundary length), which is not worth building
  before C is shown to work.
* Majority pooling is not: at 1/4 it is speckle wherever the art has detail or dither. 35-48% of 2x2 blocks
  are not one colour at each level and 16-18% are 2-2 ties, where any pooling rule picks arbitrarily.

**Gate 1, is the bar fair?** Mostly measured before: the real-vs-real floor (pixel 0.43, SigLIP 0.475 at
n = 256; past-ddo.md) and the bench's reals scored through the embedding path (§ 14ke, cleared). The one part
never run was the reals through our own palette finish (`student_pal.py` on scene128's reals, CPU bench):

| arm | pixel | SigLIP | KID | named | recall | precision | R@1 | dither |
|---|---|---|---|---|---|---|---|---|
| reals | 0.406 | 0.092 | 0.000 | 0.299 | 0.816 | 0.844 | 0.906 | 1.000 |
| reals + palette finish, chroma 0.8 | 0.571 | 0.247 | 0.005 | 0.743 | 0.758 | 0.859 | 0.914 | 0.702 |
| reals + palette finish, chroma 1.0 | 0.447 | 0.183 | 0.003 | 0.802 | 0.771 | 0.844 | 0.914 | 0.703 |

**The finish we ship is itself a tell.** Applied to the dataset it lifts the pixel critic by 0.165 and SigLIP by
0.155, and it removes 30% of the dithering (k-means at the budget plus Potts flattens dither pairs into one
colour). Chroma ×0.8 costs 0.124 of the pixel lift alone. So part of `ft42750.6_pal`'s 0.620 is the
post-process, not the generator, and a renderer that picks indices itself (A/C) removes this cost as well as
the soft-image one. Chroma 1.0 is not the fix on the SANA arm: `ft42750.6` finished at chroma 1.0 is pixel
0.771 against 0.620 at 0.8 (SigLIP 0.989, KID 0.116), so its draws are oversaturated and the ×0.8 corrects them.
**Read against the floor, the SANA arm is pixel 0.620 where the same finish on the dataset itself is 0.571** - on
the pixel critic, most of what is left is the finish, and the generator's share is about 0.05. On SigLIP (0.988
against 0.247) the generator is still nearly all of it.

**Gate 2, the native renderer on SANA's composition** (`probes/sana_pairs.py`, renderer `pix_render_sana2`,
WIDTH 128, NCOLS 8-64, 2 h; held-out CE 1.158). Drawn on scene128 from the s8615 LoRA's draws, renoised to t:

| arm | pixel | SigLIP | KID | R@1 |
|---|---|---|---|---|
| ft86150.6_pal (w3 finish + palette, the bar) | 0.553 | 0.984 | 0.102 | 0.875 |
| renderer, t 0.3 | 0.719 [0.656, 0.781] | 0.984 | 0.102 | 0.820 |
| renderer, t 0.5 | 0.694 | 0.988 | 0.113 | 0.818 |
| recon ceiling: reals -> x0 t 0.3 -> renderer, real palette | 0.526 | 0.929 | 0.064 | |
| recon ceiling, palette from the x0 | 0.657 | 0.938 | 0.070 | |

**Gate 2 fails its kill rule**: worse on pixel than the bar, tied on KID. Three causes, each measured:
the pairs ran under student's sprite default (64-128 px) while the bench is scenes (p50 192), now
`MIN_LONG=128`; the palette is the pixel critic's lever (0.526 from the real's, 0.657 from the x0's k-means,
which sits at mid-tones); and CE taught the renderer to restate its condition. On what SigLIP reads, the recon
scores the same as snapping its condition to the real palette (0.951 vs 0.937), and the condition is already
soft at SANA's VAE (§ 14kl: a palette-exact VAE round trip reads 0.827, a palette-exact 1 px blur 0.946).
**C stays, as the substrate for D.** A palette-index renderer cannot blur, and it is the only stage of the path
that can be trained against both critics through its draw (pix_adv: a straight-through replay of the MaskGIT
rounds, a palette head, linear heads on frozen SigLIP2 layers plus MMD, and the pixel critic).

## Gates booked

1. **Bar fairness** (CPU, done above).
2. **Native renderer on SANA's composition** (GPU, ~3 h, after the SANA LoRA's 4 h bench): pairs of SANA-LoRA
   x0 at mid t of a real and that real; a palette-pointer MaskGIT renderer with a receptive field over the whole
   crop, 32-64 rounds; drawn on scene128 from SANA's draws and benched against `ft42750.6_pal`. Kill: no better
   than the w3 finish + palette on pixel and KID at matched draws. **Killed as a CE-only renderer** (above).
3. **Contrast-aware colour merge** (CPU, done above): colour-only weights fail; the draft floor is k = 4.
4. **D on the renderer** (`probes/pix_adv.py`, GPU, 2 h, booked on scene pairs). Its eval is the recon shape (held-out
   reals' x0 at t 0.2-0.6, group-CV probe, no path offset), so the bar is its own init eval. Kill: after 1 h,
   SigLIP not 0.05 under init (about two standard errors at n 128) while pixel holds. Then E. **Killed** (§ 14km): two
   runs paid SigLIP in speckle (1 h: SigLIP 0.944 -> 0.927, pixel 0.399 -> 0.522), and the critics' best of 8 draws
   moves SigLIP 0.008, so no objective on this renderer can reach the tell. A 1024 canvas keeps what SANA's VAE
   lost at 512 (snapped round trip 0.827 -> 0.655), so the detail goes into the condition instead.
5. **SANA at a 1024 canvas** (GPU). First the one-step x0 of scene128 at TOP 1024 with s8615, snapped
   (`SANA_TOP=1024 siglip_why sana`), against 0.870 / 0.937 at t 0.1 / 0.3 under TOP 512. If it drops, the LoRA
   is fine-tuned at 1024 and gate 2's recon is redrawn on it.
   **Drawn (§ 14km, scene128):** the 512 LoRA at a 1024 canvas is worse than at 512 (raw pixel 0.950 vs 0.872,
   R@1 0.805 vs 0.883), because it is off its training size. The untuned `Sana_600M_1024px` with the palette finish
   scores SigLIP **0.949** (KID 0.074, R@1 0.914), the first arm under the 0.983 bar on SigLIP, but pixel 0.883.
   So the LoRA is retrained on the 1024 base at TOP 1024 (`scratchpad/sana_ft/b1024`).
