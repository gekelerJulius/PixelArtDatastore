# The plan read, and a scene prior conditioned on the caption

Part 17 measured fork A on real plans. At deploy the plan is drawn, so this part asks what a drawn plan costs and
why. It then sets out the owner's plan (2026-11-20): one model draws a window's palette, colour count and plan
together, conditioned on the scene caption.

## The plan prior's statistics (CPU, `probes/palette/plan_prior_sweep.py`)

The plan prior (`scratchpad/plan_prior/run2/best.pt`) inpaints the 943 held plans. It is given their real outside
cells and colour count, as links_mdm6's `PLAN_PRIOR` gives them.

| plans | distinct codes | neighbour agreement | code TV | nn |
|---|---|---|---|---|
| held real | 31.96 | 0.495 | 0 | 0.268 |
| train real (floor) | 31.71 | 0.497 | 0.154 | 0.267 |
| T 1.0 linear | 45.68 | 0.410 | 0.281 | 0.211 |
| T 0.9 linear | 38.84 | 0.471 | 0.317 | 0.235 |
| T 0.8 linear | 34.13 | 0.519 | 0.372 | 0.265 |
| T 1.0 sq | 33.89 | 0.511 | 0.307 | 0.261 |
| T 0.9 sq | 28.14 | 0.574 | 0.353 | 0.291 |

At T 1.0 the drawn plans are too busy. Lowering T, or drawing on u², brings their busyness to the real level, but
it moves the code histogram away from the reals (TV rises). The arms below cover both kinds of fix.

## The plan read (card, `scratchpad/queue_planread.sh`)

Fork A plus region B at the 240-min save (step 60693) draw with A on u² at 512 steps and KEEP 0. Two seeds were read.
Retrieval gives each window the real plan of another held window with the same outside cells. It is a control for
the prior, never a deploy sampler.

| plan | DINO FD s0 / s100 (mean) | CLIP FD s0 / s100 (mean) |
|---|---|---|
| real | 7.91 / 8.54 (8.22) | 3.29 / 3.37 (3.33) |
| prior T 1.0 linear | 11.90 / 12.96 (12.43) | 4.63 / 5.39 (5.01) |
| prior T 0.9 linear | 10.52 / 11.13 (10.82) | 4.65 / 5.20 (4.92) |
| prior T 0.8 linear | 11.21 / 11.02 (11.12) | 4.56 / 4.89 (4.72) |
| prior T 0.9 sq | 10.41 / 12.68 (11.54) | 4.90 / 5.09 (5.00) |
| retrieval | 10.32 / 11.55 (10.94) | 4.43 / 4.77 (4.60) |

- **A drawn plan costs 2.6-4.2 DINO points and 1.4-1.7 CLIP points.** That is more than all the schedule work of
  part 17 bought.
- **Retrieval costs as much as the prior.** A real plan, with real code statistics, ties the best prior arm within
  the seed spread (up to 2.3). So the cost is not the prior's statistics. It is the pairing: B colours the plan with
  the window's own palette and count, which were never drawn with that plan.
- **Temperature and schedule are not the lever.** The three tempered arms tie within the seed spread.

## The scene prior (owner 2026-11-20)

The fix follows from the pairing. One masked-diffusion transformer, `probes/palette/scene_prior.py`, draws the
window's 64 palette slots and its 256 plan cells together. The colour count is the number of used slots.

- **The condition is deploy-known.** It is the scene caption, composed per visit as `pad.gen.captions.compose`
  keeps parts (10% dropout to the learned null), and the window's place and extent in the scene (`geo`).
- **The text encoder is SigLIP2's text tower, pooled.** It is image-aligned, and the corpus's caption segments are
  already cached in it (`scratchpad/g10e/tcache`, checked against the live tower at cos 0.9999).
- **The ceiling arm is the window's own SigLIP2 vector** (`COND=vec`). It is never a deploy input. For a whole scene
  this is the stored vector. A crop gets the vision tower on the crop cut to its scene box (a rebuilt whole scene
  reads cos 0.93-1.00 against its stored vector, against 0.64-0.80 to another scene's).
- **Palette slots are tokens.** Each is a code of a 1024-way k-means of slot Oklab, or 'unused'. The quantisation
  error is logged at start.
- **It starts warm from the plan prior's weights.** The cell embedding, the body and the cell head are copied: the
  plan cells' held loss at hide rate 0.5 starts at 1.22 instead of 7.1.

`probes/palette/cond_cache.py` caches the conditions beside plan_cache's plans. It rebuilds each window with
plan_cache's own rng and asserts that the plan's outside cells and the colour count match.

**The yardstick is the shuffled caption.** At each eval, the held loss with each window's real caption is compared
with the loss when the caption is rolled to another window, by hide rate, for palette and cells apart. C1 found the
caption worth 0.082 nats a cell with nothing drawn on the old plan model, and nothing once 10% showed. A gain at hide
rate 1.0 says the scene prior follows the caption. The `vec` arm bounds what any caption could buy.

## The scene read (card, `probes/palette/scene_read.py` via `scratchpad/queue_sceneread.sh`)

A+B as in the plan read, but each bench window's palette, count and plan are drawn by the scene prior's 120-min EMA
(step 152751) at T 1.0. The bench scenes were never in its training set. `shuf` rolls each caption one window on.

| arm | DINO FD s0 / s100 (mean) | CLIP FD s0 / s100 (mean) | struct AUC s0 / s100 | plan codes |
|---|---|---|---|---|
| real caption | 10.00 / 9.67 (9.83) | 4.19 / 4.31 (4.25) | 0.687 / 0.716 | 36.4-36.6 |
| shuffled caption | 10.35 / 9.65 (10.00) | 4.24 / 4.22 (4.23) | 0.674 / 0.679 | 38.2 |

- **Drawing the pair together pays.** Both arms beat retrieval (10.94 / 4.60) and every plan-prior arm. That fits
  the plan read's diagnosis: the cost was the pairing.
- **FD cannot tell the two arms apart, by construction.** Real minus shuffled is -0.17 DINO and +0.02 CLIP, inside
  the seed spread. But rolling the captions leaves the set of captions as it was, so a perfect follower would tie
  too. Following needs a paired score: `probes/palette/scene_follow.py` compares each draw with its own caption and
  real window against the neighbour's (the shuffled arm's caption).
- **The paired score says it follows.** Own minus neighbour cosine, 95% bootstrap intervals over the 256 windows:

  | draws | SigLIP2 text | SigLIP2 to real | DINOv2 to real |
  |---|---|---|---|
  | reals (ceiling) | +0.120 [0.111, 0.129] | +0.278 | - |
  | real caption s0 / s100 | +0.034 / +0.037 | +0.050 / +0.052 | +0.052 / +0.057 |
  | shuffled s0 / s100 | -0.034 / -0.036 | -0.039 / -0.040 | -0.020 / -0.025 |

  Every interval excludes 0, and the shuffled arm flips sign, as it should if the draws follow the caption they were
  given. The draws follow at about 0.30 of the reals' text gap (`follow` 0.28-0.31), and the two seeds differ by 0.03.
- **The plans are still too busy** (36-38 codes, against 31.7 real; link share 0.735 against 0.683).
- **By eye** (48 real-caption windows): palette and mood track the caption (sunsets, night, foliage), and the coarse
  layout is often right. No character is recognisable, textures speckle, and skies show horizontal streaks.

**Caption metrics (owner 2026-11-20).** Every read whose draws see a caption also runs
`probes/palette/caption_metrics.py` on its dump. Two of them join the stall rule's metrics, and a new best on either
one counts as improvement:
- `follow`: the SigLIP2 image-text gap of each draw to its own caption minus its neighbour's, as a fraction of the
  reals' gap.
- `fjd`: Frechet Joint Distance on [image, caption].

The others are logged for variety: R@1 and R@5 own-caption retrieval, and the paired SigLIP2 and DINOv2 gaps to the
window's own real. The scene prior's own rule adds rc_gain_cell_r1 beside held NLL. A paired (image, caption) critic is
left out for now, because fjd already reads the joint.

The first read (the scene read's dumps, `caption_metrics.py`; the reals' fjd is 0 by construction):

| draws | follow [95%] | fjd | R@1 | R@5 |
|---|---|---|---|---|
| reals | 1 | 0 (rolled captions 0.020) | 0.410 | 0.680 |
| real caption s0 / s100 | 0.281 [0.22, 0.35] / 0.311 [0.25, 0.37] | 0.036 / 0.037 | 0.062 / 0.066 | 0.164 / 0.125 |
| shuffled s0 / s100 | -0.279 / -0.299 | 0.050 / 0.049 | 0.004 / 0.000 | 0.008 / 0.023 |

Chance R@1 is 1/256 = 0.004. fjd parts the two arms by 0.013, and the seeds by 0.001; it also holds the image
marginal, which is why the draws read above the reals with rolled captions. A new best is set beyond the seed spread
for now: `follow` by >= 0.03, `fjd` by >= 0.003. Both get revised once more seeds are read.

## Steps or temperature? (card, `scratchpad/queue_scenetemp.sh`, 2026-11-20)

The drawn plans are too busy. Either the sampler's independent draws per step cause it, and more steps fix it, or
the model's own conditionals are too flat, and only training or a lower T does. The read uses the prior's 180-min EMA
(step 228157) with `SCENE_STEPS` and `SCENE_T`, and A+B as in the scene read. Mean of seeds 0 and 100:

| prior draw | DINO FD | CLIP FD | struct AUC | stat_gap | colours | plan codes |
|---|---|---|---|---|---|---|
| reals / real-plan read | 8.22 | 3.33 | | | 20.4 | 31.7 |
| T 1.0, 32 steps | 10.20 | 4.19 | 0.683 | 0.336 | 20.8 | 37.2 |
| T 1.0, 128 steps | 10.52 | 4.05 | 0.690 | 0.245 | 21.4 | 36.3 |
| T 1.0, 512 steps | 10.29 | 4.10 | 0.679 | 0.308 | 21.1 | 36.3 |
| T 0.9, 128 steps | 8.01 | 3.86 | 0.712 | 0.775 | 15.1 | 29.2 |

- **Steps do nothing.** 32 to 512 steps tie on every metric, so the busyness is the model's. Deploy draws 32 steps.
- **T 0.9 is the cooling trade of part 03.** DINO reaches the real-plan level, but stat_gap rises 2-3x and struct
  AUC worsens. Colours and codes undershoot the reals (15.1 against 20.4, 29.2 against 31.7). By eye the windows
  are flatter, but palettes go garish and many stay speckled. Evals keep T 1.0; T is set at the end of the recipe.
- **The caption metrics agree** (`caption_metrics.py`, two-seed means). The step arms tie: follow 0.30 / 0.29 / 0.31
  and fjd 0.037 / 0.037 / 0.037 at 32 / 128 / 512 steps. T 0.9 follows better (follow 0.35, fjd 0.031), both past the
  new-best margins. A cooler draw commits to the caption's mode, but with fewer colours than the reals.
- **The prior's training has not reached the chain yet.** From 120 to 180 min, held NLL fell 3.089 to 3.069, but the
  chain read at seed 0 went 10.00 to 10.33 DINO and 4.19 to 4.42 CLIP, inside the seed spread.

## A cold start, by part (card, `probes/palette/cold_start.py`, 2026-11-21)

The link ladder put A's errors in its early decisions, and a flat T 0.9 on the prior costs stat_gap. So cool only the
first decisions: `T0:FRAC` draws at T0 until FRAC of a window's decisions are committed, then at T 1.0. `COLD_A` sets
A, `COLD_P` the prior's plan cells, `COLD_PAL` its palette slots (default: as the cells). The prior is the 180-min
EMA at 32 steps. The wrapper matched the originals at T 1 on the CPU. On the card the same seed differs between reads
by about 6% of links and 0.3 DINO, so a gap under the seed spread (0.6) is a tie. Mean of seeds 0 and 100, except *s0
only*:

| arm | DINO FD | CLIP FD | struct AUC | stat_gap | colours | follow / fjd |
|---|---|---|---|---|---|---|
| none | 10.07 | 4.20 | 0.682 | 0.33 | 20.8 | 0.28 / 0.038 *s0* |
| A 0.9:0.3 | 8.79 | 4.08 | 0.697 | 0.31 | 20.8 | 0.30 / 0.035 |
| A 0.9:0.15 / 0.9:0.5 / 0.9 flat | 9.02 / 9.11 / 8.89 | 3.93-4.02 | 0.71-0.72 | 0.31 | | |
| A 0.85:0.3 | 8.56 | 3.99 | 0.735 | 0.42 | | |
| A 0.8:0.3 | 8.35 | 3.96 | 0.754 | 0.55 | | 0.29 / 0.033 |
| A 0.8:0.3, bias -0.1 / -0.4 (-0.4 *s0*) | 8.52 / 11.37 | 4.47 / 6.60 | 0.77 / 0.87 | 0.33 / 2.08 | | |
| prior 0.8:0.3, all of it *s0* | 8.14 | 3.85 | 0.718 | 0.84 | 13.3 | 0.35 / 0.032 |
| A + prior, all of it *s0* | 9.35 | 4.51 | 0.778 | 0.91 | 13.3 | 0.35 / 0.028 |
| **A 0.9:0.3 + prior cells 0.8:0.3** | **7.50** | **3.68** | 0.706 | 0.43 | 19.7 | |
| A 0.9:0.3 + prior cells 0.9 flat | 7.81 | 3.73 | 0.711 | 0.43 | 19.6 | 0.36 / 0.031 |
| prior 240-min EMA: A 0.9:0.3 + cells 0.8:0.3 | 7.51 | 3.60 | 0.711 | 0.42 | 20.2 | 0.35 / 0.031 |
| prior 240-min EMA: A 1.0 + cells 0.8:0.3 | 8.50 | 3.64 | 0.696 | 0.35 | 20.2 | 0.35 / 0.034 |

- **A at T 0.9 is free.** It buys 1.3 DINO with stat_gap held, and the cooled share does not matter. Below 0.9 the
  trade starts (stat_gap and struct AUC rise). Cooling A leaves caption follow where it was.
- **The prior's palette slots must stay at T 1.0.** Cooling them leaves 13 colours, and stat_gap is their count.
  Cooling only the plan cells keeps 19.7 colours (real 20.4) and reads below the real-plan read (8.22 DINO).
- **The cost left is flatness** (`probes/palette/stat_gap_read.py`, gaps in the reals' IQR): run length +0.31 / +0.45
  and colours a draw -0.40, against +0.25 and -0.31 with the prior at T 1.0. Plan codes undershoot (28.7, real 31.7).
- **A cold-phase logit bias shatters regions.** At -0.4, lone pixels quadruple (0.22) and the join share falls to 0.56.
- **Caption follow is the prior's.** Cooling the prior lifts follow 0.28 to 0.35 and fjd to 0.028-0.032. Cooling A
  does not move it.

- **The prior's 180 to 240 min did not reach the chain.** Held NLL fell 3.069 to 3.061, and every chain metric tied.
  Cooling A still adds 1.0 DINO on top of the cooled cells. So the card went to A's RP=3 fork (part 17's ladder: A
  errs early) at 02:32, and the prior waits at 240 min.

The cold start by part is the chain read's sampler from here: the prior's cells at 0.8:0.3 and A at 0.9:0.3. Model
evals keep T 1.0 (learnings 14).

Next, if it follows:

1. B colours the drawn pairs (a plan read with scene-prior plans and palettes, against real and retrieval).
2. Best-of-k by a plan-to-SigLIP scorer, then policy gradient (todo/195) if the gain at hide rate 1.0 stays small.

A/B caption FiLM waits until the scene prior follows the caption, because the caption reaches A and B mostly
through the plan.

## Best-of-k: a plan scorer and its CPU gate (2026-11-21, end order step 3)

`probes/palette/plan_scorer.py` scores a window's (palette codes, plan cells, geo) against its scene caption's SigLIP2
text vector, contrastively (InfoNCE, so the score is log p(caption | plan) up to a constant). It has 1.8M parameters
and trained on the CPU beside the card's job. Held InfoNCE over 512 held scenes, one window each (chance R@1 0.002):

| train-min | 30 | 60 | 120 | 180 |
|---|---|---|---|---|
| held InfoNCE | 1.249 | 1.036 | **0.980** | 1.029 |
| R@1 plan → caption | 0.668 | 0.697 | 0.711 | 0.719 |

It overfit after 120 min (held loss up while R@1 held), so best.pt is the 120-min EMA.

`probes/palette/bok_gate.py` is the kill-gate before the card. The prior draws 8 (palette, plan) pairs per held
caption and the scorer keeps one. The scorer cannot judge its own pick, so a fixed hand feature judges: the plan codes
pooled on a 4 × 4 grid plus the used colours' Oklab mean and spread, ranking the scene's own real plan among the 512.

| | judge rank of own scene, mean | R@1 | R@10 |
|---|---|---|---|
| a random candidate | 23.8 | 0.238 | 0.562 |
| best of 2 / 4 | 19.5 / 17.4 | | 0.615 / 0.619 |
| **best of 8** | **16.0** | **0.301** | **0.652** |

- **It passes.** The kept draw ranks its own scene 7.7 ± 2.0 places higher (95% CI) than the mean candidate.
- **It leaves the plan stats alone.** Distinct codes 36.5 against 36.6 for a random candidate (real 30.9), equal
  neighbours 0.469 against 0.471 (real 0.500), colours 20.5 (real 20.8). Best-of-k buys fit to the caption, not
  realism, and the prior's busier plans (more codes, fewer equal neighbours at T 1.0) stay its own gap.
- The scorer spreads candidates (per-caption std 3.25) less than it separates them from real plans (20.41 against about
  17.5): the draws are still easy to tell from real plans by caption fit.

The card read (`probes/palette/best_of_k.py`, BOK_K 1/4/8 over cold_start.py) waits for B's stall. If it passes,
the owner's next step distils best-of-k into the prior (fine-tune on its own top-of-k draws mixed with real data,
guarded by held NLL, diversity and held-out critics), so a deploy needs no k draws.
