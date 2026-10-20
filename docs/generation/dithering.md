# Dithering: the in-between colour, drawn with two

**Draft (2026-10-20), not a decision.** This extends
[learning pixel art at the root](learning-pixel-art.md). The owner's brief:
the model must use dithering for shading and gradients the way pixel artists
do, because the 4s and 5s are full of it. The brief also notes that dithering
is the other side of the regression-loss problem, where a model unsure
between two palette colours should *dither* rather than average them, and a
loss should reward that.

## What the corpus says (§ 14jo)

* **The owner's 5s dither 8x as often as the 2s and 3s.** At `dither` >=
  0.0178 the shares are 0.258 [0.235, 0.282] against 0.027-0.031, and at the
  stricter 0.0562 they are 0.106 against 0.005-0.010. The 4s sit between, at
  0.108. `pref_pred` climbs the same way over the whole gated corpus (0.014
  under 2.5, 0.179 at 4.5+), so this is not an artefact of which cards were
  dealt. Anti-aliasing runs the opposite way: a 3 is 4x as likely as a 5 to
  carry it. The detector sees only 2x2 checkerboards, so these are lower
  bounds.
* **The dither *is* the missing colour.** In about 80% of the checkerboard
  pairs in dithered 4s and 5s, the palette has no colour at the pair's
  midpoint. The midpoint is in the palette 0.218 of the time against a chance
  rate of 0.237. That midpoint is exactly what an averaging loss writes. So
  wherever an artist dithered, a regression model would put an off-palette
  colour four times in five. That is the owner's intuition, measured.
* **It is local and wide-stepped.** Dithering covers a median 10% of a
  dithered image's pixels (p90 21%). The two colours are a median 62-66
  levels L1 apart, about two ramp steps, not neighbouring shades. About
  three quarters of the 5s fall under the detector's cut, so it is a
  choice and a style, not a texture laid over everything.
* **klein's VAE does not single it out from 4x.** At 1x a checkerboard dies
  first (-0.065 against other multi-colour windows). From 4x it survives as
  well as an edge does (-0.005 [-0.035, +0.022]), and from 6x slightly better.
  Reproducing a dither through the VAE is not the problem. *Choosing* to
  dither is.

## Why every standard loss fails, in one table

A pixel that is 50/50 between palette colours `a` and `b` can be resolved
four ways:

| strategy | what it draws | which loss leads there |
|---|---|---|
| average | one off-palette colour | MSE / x-prediction (the mean) |
| pick the likelier | flat `a`: banding, the ramp loses a step | L1 (the median), argmax / low-temperature decoding |
| sample per pixel, independently | the right tone, as *salt-and-pepper noise* | CE with a factorised head, sampled in parallel |
| **sample jointly, anti-correlated** | **a dither: the right tone, in a regular pattern** | nothing per-pixel; needs a joint sampler *and* a loss that sees more than one pixel |

`probes/dither_loss_toy.py` scores the renderings of a 64x64 two-colour ramp
under candidate losses. Lower is better:

| rendering | per-pixel MSE | box 2 | box 4 | Gaussian σ=1 | per-pixel vs a phase-shifted dithered truth |
|---|---|---|---|---|---|
| mean (off-palette) | **0.000** | 0.000 | 0.000 | 0.000 | **0.166** |
| argmax (banding) | 0.082 | 0.078 | 0.073 | 0.074 | 0.250 |
| independent samples | 0.164 | 0.041 | 0.010 | 0.013 | 0.329 |
| Bayer 4x4 | 0.166 | **0.010** | **0.0006** | 0.0013 | 0.250 |
| Floyd-Steinberg | 0.162 | 0.011 | 0.0014 | **0.0009** | 0.326 |

Three readings:

1. **A per-pixel loss is blind to dithering, or worse.** Among palette-exact
   renderings it prefers banding: 0.082 against 0.16 for every dither.
2. **Dithered training data makes this worse.** A dither's phase is
   arbitrary, so a checkerboard and its one-pixel shift are equally right.
   Against a truth whose phase the model cannot know, the per-pixel optimum
   is the *mean* (0.166). A correct dither in the wrong phase (0.250) scores
   no better than banding. Even a categorical head learns marginals of 50/50
   on every dithered pixel, and sampling those independently gives noise.
   **So it is the dithered rows, the 5s, that teach a per-pixel model to blur
   or to speckle.** This is the MAE/MSE problem at its sharpest, and it is
   why it is worst exactly where the owner's best images live.
3. **A tone loss at a coarser scale, computed on palette-exact pixels, ranks
   them the right way round.** At box 4 an ordered dither scores 0.0006,
   noise 0.010 (17x worse) and banding 0.073 (120x worse). It is
   phase-blind, so it does not care which checkerboard the model drew.

## The two-scale objective

The owner's "look at different scales" idea is, almost word for word, the
objective of model-based halftoning (direct binary search, Analoui and
Allebach 1992): find the **discrete** image whose **low-pass-filtered**
version matches the continuous target. For us the two scales are:

* **fine scale (native grid):** every pixel is a palette colour. This is a
  constraint, enforced by the output space (O3/O4 in
  [learning pixel art](learning-pixel-art.md)) and the CE term;
* **coarse scale (a blur G, or box pyramids 2/4/8):** the *tone* matches the
  truth's tone, by MSE. **Averaging is the right loss here**, because tone
  *is* an average. Regression is the correct tool at this scale and the wrong
  one at the fine scale.

Why this rewards dithering rather than noise falls out of one line. For a
pixel distribution p and a sample s, with G linear,

> E‖G∗(s − y)‖² = ‖G∗(E[s] − y)‖² + E‖G∗(s − E[s])‖²

The first term is tone bias, which kills banding. The second is the sampling
noise *after the blur*. White noise from independent draws keeps
Σ G² p(1−p) of its variance at low frequencies, where G passes it.
Anti-correlated choices (a checkerboard, blue noise) push it to high
frequencies, where G removes it. So **the loss is minimised by a sampler
whose choices are anti-correlated**, which is the definition of a dither.

Two consequences decide the design:

* **The loss must be computed on *samples*, not on the predicted
  expectation.** On E[s] the second term vanishes, and the mean, an
  off-palette blur, wins again. Gradients go through Gumbel-softmax /
  straight-through samples (Jang et al. 2017; SD-πXL already does this over
  a palette), or through a reward if the sampler is not differentiable.
* **A factorised head cannot reach the optimum, whatever the loss.** With
  independent per-pixel draws the best the coarse loss can buy is
  p = tone, which is noise (0.010 at box 4). The 17x gap down to an ordered
  dither needs a sampler that makes joint choices. The loss names the
  target, and the architecture has to be able to hit it. Recent work names
  this the **factorisation error** of parallel discrete decoding (DEMASK,
  2604.02560; FeF-DLLM, 2605.14305; "Breaking the Factorization Barrier",
  2603.00045), which language models feel as incoherent tokens and we would
  see as speckle.

## The menu

Each item says which part of [learning pixel art](learning-pixel-art.md) it
plugs into. They combine; none is chosen.

**D1. Multi-scale tone loss on sampled outputs.** Native CE plus
Σₖ wₖ‖boxₖ(ŝ) − boxₖ(y)‖² over k ∈ {2, 4, 8} on straight-through samples ŝ,
or one HVS-like Gaussian. It is phase-blind, cheap, and needs no model.
It fits wherever a sample exists during training:
* a one-step generator (L4's GAN / DMD2 shape, L5 drifting, K4's student),
  where x = f(z) is a sample and correlated by construction;
* continuous diffusion (L2) at *low* noise only, where the x̂ readout is
  near a sample;
* a reward (L6) for samplers with no gradient path.
On dithered rows, the coarse term is what stops the phase ambiguity from
being learned as blur.
*Measured on the continuous case (§ 14jp):* at t < 0.2 and weight 10 it
cost the flow −0.074 [−0.112, −0.037] of ordered 4x4 windows in all three
seeds, because a box mean is matched as well by noise at the right density.
The one-step-generator case is still unmeasured.

**D2. Joint sampling, so the model *can* dither.**
* *Continuous diffusion (L2)* already samples jointly: the ODE/SDE breaks
  the phase symmetry once and the rest follows. It is the safest body for
  dithering. The categorical readout only has to commit late.
* *Masked discrete diffusion (L1)* is joint only through its steps. With
  enough steps (a pixel decided, then its neighbours conditioned on it) a
  checkerboard is easy. A few-step or distilled sampler decodes neighbours
  in parallel and speckles. **Step count is a dither knob, and the
  evaluation must sweep it.** Dependency-aware unmasking orders (DEMASK's
  greedy low-dependency selection) or never unmasking adjacent pixels in the
  same step (a checkerboard *schedule*, which suits this case) are the
  cheap fixes.
* *Patch tokens.* Predict 2x2 (or 4x4) native patches as one categorical
  over their joint colour configuration, restricted to the image palette:
  K⁴ classes for 2x2, which is 65k at K=16, so the head is factored
  (low-rank or a short autoregression over the four cells). A checkerboard
  and its phase-shift are then two tokens of one decision, so there is no
  factorisation error inside a patch.

**D3. Tone + pattern output parametrisation (the "unsure between two
colours" head).** This is the most literal form of the owner's idea. Per
pixel, the model emits a pair of palette pointers (a, b) and a *tone*
t ∈ [0, 1]. A threshold field M renders `a if t > M(x, y) else b`. The
uncertainty becomes t, where regression is correct, and the pattern lives in
M.
* With a fixed Bayer M this is ordered dithering inside the network: fully
  differentiable through t, exact palette, never noise. It is also a
  crutch: it fixes the pattern family, and some artists' dithers (sparse
  25% dots, lines, hand-placed clusters) are not Bayer levels.
* With M *learned*, or picked from a vocabulary mined from the corpus
  (gate 2), it is learned dithering with a structural guarantee against
  speckle. Labels come free from data: on two-colour regions of the truth,
  t is the local density of `a` and M's pattern is read off.
* It needs an extra "flat" state (t pinned to 0 or 1) so that flat shading,
  which most 5s use, stays the default.

**D4. Phase-invariant pattern statistics.** Penalise the difference in the
*statistics* of local configurations between samples and truth, not the
pixels: the histogram of two-colour 2x2/3x3 configurations, Gram matrices of
features (Gatys), or sliced-Wasserstein over native patches. These reward
the right *kind* of dither (checkerboard vs sparse vs lines) at the right
*rate*, without caring where its phase falls. It complements D1, which
rewards tone but is indifferent between Bayer and Floyd-Steinberg.

**D5. Adversarial, multi-scale (L4).** A discriminator on native patches at
two or three scales is phase-invariant and distribution-matching by nature.
It is the general version of D4, and it is the loss most likely to teach an
artist's dither *placement*: on shading terminators and in large ramps, not
everywhere. Pixel art's narrow domain suits it. Its weakness is the usual
one: training instability, and a critic that can be fooled by speckle if
its receptive field is all fine-scale. That is why it is multi-scale.

**D6. Dithering as a condition.** `image_stats.dither` is on every row, so
it goes in the conditioning beside `pref_pred` (learning-pixel-art.md § 4).
The model learns dithered and flat shading as distinct, requestable styles.
CFG on it is a handle at sampling, and an anneal on ≥ 4 inherits the 5s'
dither rate rather than averaging it with the 3s'. This is cheap, needs no
new loss, and makes every other item measurable per condition.

**D7. Ramp-aware discrete noise.** ReDDiT's neighbour-weighted noise
(learning-pixel-art.md L1) corrupts a pixel toward *nearby* colours. Over an
O4 palette, "nearby" can mean the ramp neighbours, so the forward process
itself produces two-colour mixtures that look like dither. The reverse
process then learns to resolve them into patterns, not means. It is
untested, and it matters only on the discrete route.

**D8. Reward fine-tuning on dither quality (L6).** For a sampler with no
gradient path (masked diffusion, AR), the D1 tone error and a speckle penalty
(below) are rewards. UniGRPO is exact for discrete models. One caveat ties
this to our own models: **the taste head reads SigLIP at 384 through a
bilinear resize**, and a checkerboard under bilinear averaging becomes a
flat colour, so a taste reward is partly blind to whether the dither is
ordered or speckled. A dither reward has to be computed on the native grid.

## What in our own pipeline erases dithering

* **klein's VAE at 1-2x**: measured, gone (§ 14jo). It is no worse than
  anything else from 4x up.
* **Snapping (the target doc's C1)**: block-median at a wrong scale merges a
  checkerboard into its mean. A palette merge at `clean`'s `WEBP_MERGE` is
  safe, because pairs are a median 62 levels apart.
* **Any averaging resize** (CLAUDE.md "pixel art is not a photo"):
  bilinear, bicubic and box all turn a checkerboard into its midpoint, which
  is the very colour the palette lacks 80% of the time. This includes every
  encoder's own preprocessing. REPA/REG targets (L3) and the taste head see
  dither as a flat tone, so alignment to them cannot teach it.
* **Augmentation off the grid**: a half-pixel crop or non-integer scale
  shifts the phase *and* blends. Grid-aligned crops, flips and right-angle
  rotations keep a checkerboard a checkerboard.
* **JPEG rows**: chroma subsampling eats it first. `clean`'s lossy path
  (`detect_scale`'s tolerance) is where a JPEG's dither is already gone, so
  training draws lossless rows where dither statistics are read.

## Evaluation (for `pad bench gen`, TODO 92)

* **Dither rate** of generations, with the same `dither.of` detector, per
  conditioning value of D6, against the training set's rate at the same
  `pref_pred` band (§ 14jo's table is the reference).
* **Speckle share**: near-colour pixels that differ from all four
  neighbours but sit in no checkerboard window. A factorised sampler shows
  up here first. The training set's own rate is the baseline.
* **Off-palette midpoints**: share of generated pixels that sit within
  MID_TOL of the midpoint of two neighbouring palette colours. This counts
  averaging where a dither belonged, and should match the truth's low rate.
* **Coarse-tone fidelity** (D1's loss as a metric) on reconstructions, at
  box 2/4/8, read beside per-pixel accuracy.
* **Sweep the sampler**: steps (D2), temperature, and the D6 condition's CFG,
  since each moves dither in ways a single FID never shows.

## Gates, cheapest first

1. **A toy that tests the theory on a model, CPU, minutes.** Train tiny
   generators on synthetic two-colour ramps and dithered shapes:
   (a) factorised CE, (b) (a) + D1 on straight-through samples,
   (c) masked diffusion at 1/4/16 steps, (d) a small one-step generator
   with D1 + D4. Read speckle share and box-4 tone against Bayer.
   *Prediction*: (a) speckles, (b) speckles less but cannot order,
   (c) orders with steps, (d) orders. A miss tells us the analysis above
   is wrong before any card time. *Run with the continuous flow added
   (§ 14jp):* (c) held at 1/4/16 steps, and the flow ordered without D1,
   which cost it.
2. **Pattern vocabulary from the 5s (CPU, minutes).** Over two-colour 4x4
   windows of dithered 4s/5s, how many distinct patterns (up to colour
   swap) cover 90% of windows, and what share are Bayer levels? This
   decides D3: a small vocabulary means a learned M is cheap, and a long
   tail means D4/D5 carry it.
3. **D6 in TODO 157's kill-gate run (free).** Add `dither` to the
   conditioning of both arms and read the dither rate of 200 samples by
   condition. It costs nothing extra.
4. **D1 as a second loss** in whichever arm survives 157 and the Iris
   head-only probe (learning-pixel-art gate 2), against the same arm
   without it, on the speckle and dither-rate rows above.

## Sources

* Halftoning as optimisation: Analoui and Allebach, [Model-based halftoning
  using direct binary search](https://proceedings.spiedigitallibrary.org/conference-proceedings-of-spie/1666/0000/Model-based-halftoning-using-direct-binary-search/10.1117/12.135959.full)
  (SPIE 1992); [Noise shaping for DBS](https://ebooks.spiedigitallibrary.org/journals/journal-of-electronic-imaging/volume-29/issue-3/033003/Noise-shaping-for-direct-binary-search-image-halftoning/10.1117/1.JEI.29.3.033003.full)
  (JEI 2020); Ulichney, *Digital Halftoning* (MIT Press 1987) for blue
  noise.
* Learned halftoning: Xia et al., [Deep Halftoning with Reversible Binary
  Pattern](https://openaccess.thecvf.com/content/ICCV2021/html/Xia_Deep_Halftoning_With_Reversible_Binary_Pattern_ICCV_2021_paper.html)
  (ICCV 2021): tone + blue-noise objectives on a binary CNN output, and a
  noise-incentive block against CNNs' flat-region degradation.
* Discrete gradients: [Gumbel-softmax](https://arxiv.org/abs/1611.01144)
  and its straight-through variant;
  [Gapped straight-through](https://arxiv.org/abs/2206.07235).
* Factorisation error in parallel discrete decoding:
  [DEMASK](https://arxiv.org/abs/2604.02560),
  [FeF-DLLM](https://arxiv.org/abs/2605.14305),
  [Breaking the Factorization Barrier](https://arxiv.org/html/2603.00045),
  [Jump Your Steps](https://arxiv.org/abs/2410.07761).
* Texture statistics: Gatys et al., *Texture synthesis using convolutional
  neural networks* (NeurIPS 2015).
* The rest (ReDDiT, UniGRPO, DMD2, drifting, SD-πXL) are cited in
  [learning pixel art](learning-pixel-art.md#sources).
