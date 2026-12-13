# The edge-then-colour model: state, weaknesses and options (2026-11-19, afternoon)

previous: [Why the MDM stalls](11-stall-diagnosis.md) · [index](../8-any-vs-raster.md)
next: [Draw steps and link logic](13-draw-steps-and-link-logic.md)

This part consolidates where the edge-then-colour model stands, what still holds it back, and what could be done,
after the links5 60-min read and a discussion with the owner about the joint net and the plan's resolution. The
ranked step list is in [part 11](11-stall-diagnosis.md); this part holds the reasoning behind its order.

## What the model is, and how it works

Both stages are masked-discrete-diffusion nets over 64 px scenes. Each starts with everything hidden and commits a
share a step over 256 steps, so they start undecided and become decided; the early steps see little, so coarse
structure settles first by construction. The order is random, not coarse-first, and the plan is fixed, not refined.

- **Stage A (edges, `links_mdm2.py`).** A palette-free net over links, the binary variable "this pixel equals its
  neighbour" for right, down, down-right and down-left. It sees the DINO plan (one k-means code per 4x4 block) and
  its own soft guesses for hidden links (`SELF=1`). 15.9M parameters, BCE on hidden links.
- **Stage B (colours, `mdm.py` with `LINKS=1`).** The pixel MDM with the links as stem channels, the plan, and the
  window's palette. With the constrained sampler (`draw_c`) a committed colour goes to its whole joined region and a
  cut forbids a neighbouring committed colour.
- **Run in sequence.** A draws every link, then B draws every pixel. B is trained on real links and meets drawn ones.

## Where it stands

| arm (plan arm, real plan and palette) | DINO FD | CLIP FD | struct | stat_gap |
|---|---|---|---|---|
| no links, 600 min | 25.2 | 6.76 | 0.864 | |
| A+B constrained, links4 (A at 180 min) | 25.26 | 8.17 | 0.853 | 0.374 |
| A+B constrained, links5 at +30 min (v2) | 25.61 | 8.97 | 0.840 | 0.526 |
| A+B constrained, links5 at +60 min (v2) | 23.40 | 8.74 | 0.851 | 0.673 |
| A+B constrained, links5b at +120 min (v2) | 23.44 | 7.77 | 0.791 | 0.487 |
| oracle constrained (real links) | 9.1 | 2.94 | 0.712 | |
| real against real, n 256 | 3.8 | 1.3 | 0.5 | 0.11-0.21 |

links5's held-out link BCE at 10 / 50 / 90% hidden fell 0.0322 / 0.0802 / 0.3278 to 0.0296 / 0.0765 / 0.3256.
DINO gained 2.2 in the hour and BCE fell 0.0026 to 0.0037, so by the B1 rule training continues (`links5b`). The
reading is a small win on DINO (1.9 under the baseline, a little short of the 2 predicted), and a loss on CLIP (8.74
against 8.17) and stat_gap (0.67 against 0.37). The diagonal heads and self-conditioning help the coarse metric and
not the colour statistics, and the cause is not separated yet (`NL=4 SELF=0` would split them).

**At 120 min** BCE fell to 0.0274 / 0.0729 / 0.3226 and DINO FD stood still (23.44, draw noise 0.25), while CLIP FD
fell 8.74 to 7.77 (under the baseline's 8.17), struct_auc to 0.791 and stat_gap to 0.487. The B1 rule's BCE clause
(a fall of 0.002) holds, so training continues, but DINO FD has paused. Density tracking rose only 0.351 to 0.367
(dense windows 0.42 to 0.50 of their regions), under the 0.40-0.45 that training alone would have given, so the plan
and the missing colour count look like the limit. A 180-min eval with BCE under 0.002 and DINO flat ends B1.

## The colour count as an input to A (owner decision, 2026-11-19)

"Palette after structure" is a sequencing preference (owner, 2026-11-07), supported by one measurement: a real map
with a borrowed palette is near parity (DINO 0.597), so choosing the palette after the map is not the gap. It never
showed that knowing the palette hurts, and the "palette first" variant is in the same design notes. It is not a
rule that forbids a count. The owner asked for the colour count as a scalar input to A.

- **Build (`links_mdm3.py`, `CNT=1`).** A learned embedding of the window's colour count (1-64; 0 = unknown, set for
  15% of training windows) is added to the trunk as a global token, zero at the start, so the fork from links5b's
  150-min weights (`INIT_FULL`, fresh optimiser, clock at 0) begins identical (max abs diff 0.0). Output:
  `scratchpad/links2c`, queue135, chained by `scratchpad/chain_cnt.sh` after links5b's 150-min stop.
- **Test.** At +30 and +60 min from the fork, against links5b's trend (BCE at 50% hidden falling about 0.003 an
  hour, density tracking +0.367, dense windows at 0.50 of their regions). The eval also prints the BCE with the
  count dropped, so the gain from the count is read directly.
- **Prediction.** Tracking 0.45 or more at +60 min (60%), a small gain under 0.40 (25%), nothing (15%). BCE at 50%
  hidden 0.068 or lower with the count, back to about 0.072 with it dropped.
- **Deploy gap.** The eval gives A the real window's count. At deploy the count must come from somewhere: the plan
  predicts it poorly (held-out R2 0.24, mean error 8 colours against 9.7 for the mean), so it needs the caption or
  the palette sampler, which picks the palette before the drawing anyway. If the arm wins, the count prior is next.

### Result of the count arm (links6, then links7 resumed)

| arm | DINO FD | CLIP FD | struct | stat_gap | lone1 | tracking |
|---|---|---|---|---|---|---|
| links5b +150 min (no count) | 23.53 | 7.89 | 0.804 | 0.454 | 0.042 | 0.367 (at 120) |
| links6 +30 min | 24.99 | 7.62 | 0.784 | 0.417 | 0.043 | 0.425 |
| links6 +60 min | 23.15 | 7.17 | 0.782 | 0.359 | 0.052 | 0.474 |
| links6 +120 min | 21.90 | 6.92 | 0.762 | 0.312 | 0.052 | 0.550 |

The count beat the prediction (tracking 0.45 or more at +60 min: 0.474; 0.550 at +120). Dense windows are drawn at
0.68 of their real region count (0.42 to 0.50 before). Flat windows still have 2.6 to 2.7 times too many regions and
skill is unchanged, so the count does not fix them. The count-dropped BCE is lower than the BCE with the count by a
fixed 0.0013 to 0.0016 that comes from the different mask seeds, so it cannot show use. A dip at +30 min (a fresh
optimiser) recovered. The count is the real one, an upper bound.

**Deploy count (`links_count_prior.py`, 96 windows, 64 steps, CPU).** Tracking with the count from: real 0.478, plan
ridge 0.355, mean 0.203, dropped 0.222. The plan keeps about half of the gain over the mean (standard error about
0.09). The next test is the caption or the palette sampler as the count source, on the same harness.

Links7 is the same run resumed to 6 train-hours. The stall line is under 1.0 DINO FD and under 0.02 tracking two
evals in a row.

## What holds the gap open

1. **The oracle leaks the segmentation.** The oracle's 9.1 has the exact outlines, so the gap to A+B is the
   generation problem, not a consistency one. A+B (150 min) matches the plain MDM (600 min), so the split made
   learning about 4x cheaper without removing the hard part.
2. **A cannot place outlines the plan does not hold.** The plan has one DINO code per 4x4 block, so pixel-level
   outline positions are invented. Test 1 below shows A regresses to the mean detail level.
3. **Train and deploy differ.** B is trained on real links and fed drawn ones, and every arm uses the real plan and
   palette. The deploy numbers (plan prior, palette sampler) will be worse than any table here.
4. **Capacity and time.** A had 3 h with warm start, and BCE is still falling.

## Test 1: does A's error pile up in detail-dense windows? (CPU, `probes/palette/links_by_density.py`)

On the 256 bench windows of links5's 60-min dump, windows binned by the real links' regions per inside pixel (the
detail density). "Skill" is 1 minus A's link disagreement over the disagreement of an independent draw at the same
link shares, so 0 means no better than placing links by chance.

| density quintile | regions/px (real) | drawn regions/px | drawn / real regions | skill | share bias |
|---|---|---|---|---|---|
| 1 (flat) | 0.012 | 0.027 | 2.42 | +0.176 | -0.049 |
| 2 | 0.025 | 0.044 | 1.81 | +0.160 | -0.033 |
| 3 | 0.042 | 0.046 | 1.15 | +0.136 | +0.009 |
| 4 | 0.070 | 0.054 | 0.79 | +0.119 | +0.027 |
| 5 (dense) | 0.160 | 0.062 | 0.42 | +0.083 | +0.132 |

- **A regresses to the mean.** Drawn density correlates with the real density at only +0.35. The flattest windows
  get 2.4x the regions they have and the densest 0.42x, so dense windows are drawn too smooth (14% too many joins)
  and flat ones too busy.
- **Skill halves with density** (0.18 to 0.08). The 30-min dump reads the same (density correlation +0.63 with
  disagreement, regions ratio 2.59 to 0.47), so the hour of training did not change the pattern.
- **What it shows and does not.** The plan is not telling A how much detail the window has, and detail-dense windows
  are where A is worst. That is consistent with the plan's resolution being a limit, but also with A's capacity or
  training time, and with the plan's k-means codes dropping texture. It does not prove the plan is the cause.
- **The control that would.** A real per-window density hint (or the real 2x2 contour channel) given to A: if the
  tracking correlation and the dense-window skill rise, the plan's resolution is the limit. The no-plan arm's tracking
  would show how much the plan adds today.

## The joint net: the owner's question and the assessment

One net could take the pixel state and the link state, both part hidden, and output colour and link logits each step.

| drawback | verdict |
|---|---|
| Loses the real-link oracle for diagnosis | Fixed: draw the link hide rate from 0 to 1, so rate 0 is the oracle. |
| Loss balance, two coupled schedules | Workable tuning, one weight sweep. |
| Starts from scratch | Mostly fixed: init the trunk from stageB_30, add link channels and head (the same remap as links5). |
| Capacity | Workable by scaling the trunk. |
| Constrained sampler needs fixed links | Workable with effort: committed links only accumulate, so an incremental union-find stays valid. New sampler code. |
| No gain | Not fixable by engineering. |

**Is the split the bottleneck? Probably not.** The plain MDM already ties A+B at equal quality. The oracle's 9.1 is
leaked information the joint net would have to generate too, so the joint net gains consistency and error correction
only. It is close to the no-links MDM plus an auxiliary link loss, and that model stalled near 25. A+B's gain over
plain B was 28.5 to 26.6, the mismatch part, which is modest. Rough odds (guesses): 25% for a 3+ DINO FD gain, 50%
for under 1.5. So the joint net ranks after the cheap mismatch test (train B on A's own hard and soft draws, a few
card-hours): a gain of 3 or more there moves the joint net up.

## The plan's resolution: the owner's point and the options

Pixel art is not drawn at one scale: for some motifs a 4x4 block holds every detail, in others one pixel decides
what is shown. Averaging pixels blends colours and loses the palette, so the usual downsampling is not available.

Options that never blend colours:

1. **Mode pooling** per block (the commonest existing colour), plus a **contour channel** per block (minority-pixel
   count and edge density), because mode pooling alone drops 1-px lines and dither. This is B3.
2. **Several plan scales at once** (2x2, 4x4 and 8x8 codes, added per block), so the net attends to whichever fits.
3. **A per-image scale token** from `detect_scale` / `pixel_scale`, if scenes of mixed native scale are common.
4. **Region-based plans**: pool the plan over link regions, so resolution follows the art. Circular, since links are
   what A makes, so it needs a coarse-to-fine hierarchy of links. The largest redesign.
5. **Finer features are not free.** The plan is DINO patch codes, so a finer plan needs DINO on a larger upscale,
   which is slower and may add little. A contour channel computed from the indices has no such limit.

The raster chain tried a finer plan and saw modest gains (a real 2x2 DINO code: 10.2 to 9.0,
[learnings](../../../learnings.md)
rule 28), but that was a different model, so it does not settle this one.

## Weaknesses still in the model

- Plan resolution and detail tracking (test 1). A regresses to the mean detail level.
- CLIP FD and stat_gap are worse than baseline with the v2 changes; the cause (diagonals or self-conditioning) is not
  split.
- A's regions run too large (0.62 of the area in regions of 256+ px against 0.50 real) and 1.4% of drawn 2x2
  neighbourhoods are impossible loops (a v2 target: under 0.5%).
- B meets drawn links it was not trained on, and obeys 93% of the joins it is given.
- The deploy gaps: real plan and real palette in every arm.
- Speckle against over-smoothing. lone1 0.036 sits under the real 0.055, so the draws are a little too clean, and
  the struct probe reads clean draws easily.
- Probes still saturate (clip 0.99, dino 1.00): FD is the metric that moves, the probes only confirm.
- Calibration by link-logit bias compounds and is dropped. 512 steps and confidence order did not help in the earlier
  MDM, and the earlier sampler results need re-reading with links.

## Options, ranked, and what would change the order

1. **B1, continue A (`links5b`, running).** Rule: continue while the hourly eval gains 1.0 DINO FD or BCE falls 0.002;
   stop after two evals below that.
2. **Density tests on the CPU** (test 1 done). Next: the same table on each later dump (does A track density with
   more training?), and a no-plan arm to measure what the plan adds.
3. **Mismatch test**: stage B on A's own hard and soft draws (the mixed-links build), a few card-hours.
4. **B3, a contour or edge-density channel** (and multi-scale plan, option 2), tested first with real channels as an
   oracle ladder to find the ceiling, then with a prior at deploy. Moves up if test 1's control confirms the plan.
5. **B2, a larger A**, if BCE flattens with the density tracking unchanged.
6. **`NL=4 SELF=0`**, to split the diagonals from self-conditioning, if CLIP stays worse.
7. **Joint net (B4)**, after 3 and 4, or earlier if 3 recovers 3+ FD.
8. **B5 deploy arm** (plan prior, palette sampler), for the honest number. The ramp 0.8 to 1 sampler as an eval
   setting beside T 1 (22.1 against 29.3 FD on the plain MDM).
9. **Held back** (owner): colour-rank masking, subject mask and recolour segments, two-ended heads, contradiction
   repair, a statistics loss on the lone share, ReMDM, the plain `RP=2` run as an equal-time baseline.

**Part of every eval from now on.** `scratchpad/eval_extras.sh <out>` runs the density probe on each new link dump
(CPU, seconds): tracking, regions drawn/real in flat and dense windows, skill, share bias. At the next relaunch of stage
A, add to `evaluate` the link BCE per density quintile and per link kind (axis against diagonal), which cost nothing.

**Predictions on record.** links5b at 120 min: 21-23 DINO FD, CLIP 8.3-8.8, BCE 50% about 0.074. Density tracking
rises from 0.35 to 0.4-0.45 if training alone improves it, and stays under 0.4 if the plan is the limit.
