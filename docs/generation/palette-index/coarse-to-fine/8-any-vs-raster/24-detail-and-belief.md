# Detail, belief and the prior's share

previous: [Width, then revision in place](23-width-and-revision.md) · [index](../8-any-vs-raster.md)

Two of the ways to the image tells after hold1 (part 23): give A the real detail level (det1), and gate A's commits at
draw time (todo/207, hedge1). The deploy A is hold1 best throughout.

## A's other inputs carry a third of the detail (detail_predict)

`probes/palette/detail_predict.py` fits a ridge from A's inputs to the window's log lone-pixel share (nets.detail before
binning) on 8000 train windows and reads it on the 943 held scenes:

| inputs | R2 | r | bin within 1 |
|---|---|---|---|
| colour count | 0.17 | 0.50 | 0.47 |
| count + window size | 0.27 | 0.54 | 0.54 |
| + plan busyness | 0.27 | 0.54 | 0.54 |
| + plan code mean and spread | 0.36 | 0.61 | 0.54 |

The linear read reaches r 0.61, and A's drawn specks track the real ones at r 0.62 (speck_track). So A already uses
what its inputs say about detail, and the remaining two thirds of the variance is not in them: the detail token adds
information. At deploy a predicted mean would bring back the same shrinkage. The token's deploy source has to be a draw
from the scene prior, jointly with its palette and plan, so windows keep the real spread of detail even where the
prior cannot know the real window's.

## The real detail level as an input ties (det1)

det1 forks hold1 best.pt with `Arch.det`: a token of the window's lone-pixel share in 16 bins (0 = unknown, dropped in
training), read from the real window at eval, so this is the oracle upper bound. 75 train-min at 1e-4. Four seeds:

| A | DINO (seeds) | mean | CLIP | struct | stat gap | lone1 (links) |
|---|---|---|---|---|---|---|
| hold1 best | 5.28 / 5.99 / 6.40 / 6.04 | 5.93 | 2.58 | 0.628 | 0.186 | 0.0626 |
| det1 best (60 min) | 5.70 / 6.08 / 5.71 / 6.23 | 5.93 | 2.58 | 0.611 | 0.217 | 0.0590 |
| det1 last (75 min) | 5.89 / 6.05 / 6.31 / 6.07 | 6.08 | 2.62 | 0.659 | 0.171 | 0.0568 |

`speck_track` on the same draws (1 px regions a window, by the real window's count):

| A | log-log r | slope | real 0-10 | 10-50 | 50-200 | 200+ |
|---|---|---|---|---|---|---|
| real | | | 4 | 28 | 108 | 440 |
| hold1 best | 0.63 | 0.47 | 60 | 77 | 135 | 387 |
| det1 best | 0.85 | 0.68 | 22 | 51 | 132 | 399 |

- **A follows the token.** Speck tracking goes from r 0.63 to 0.85, and simple windows lose two thirds of their excess
  specks.
- **The judges do not care.** DINO and CLIP tie to the hundredth, and struct and stat gap trade between checkpoints.
  With the real detail level known, the image tell is not how many specks a window has but where they sit and how the
  regions are shaped. Not kept: the deploy A stays hold1 best, and the token is not worth a deploy source.

busy_split on the same draws (four seeds) asks whether the simple windows, where the specks fell most, read better:

| A | 1 px regions (simple / mid / busy; real 25 / 81 / 335) | DINO AUC by third | stroke AUC by third |
|---|---|---|---|
| hold1 best | 64 / 112 / 321 | 0.82 / 0.95 / 0.93 | 0.69 / 0.64 / 0.62 |
| det1 best | 41 / 107 / 321 | 0.84 / 0.94 / 0.95 | 0.65 / 0.65 / 0.62 |

Simple windows lost a third of their specks, and only the stroke critic noticed (0.69 to 0.65); DINO did not, even
there.

## Draw-time gates for a committed A (hedge1)

todo/207's two cheapest arms on the deploy A (hold1 best, coolb1 B, revise 0.3, seeds 0 and 100), with no training:
`a.map=noise:tau` feeds A a sampled map (one logistic noise value a link, kept for the whole draw) in place of the
average, and `a.belief=w` revises on an EMA of a committed link's probability (weight w on the past), not one step's.

| arm | DINO | CLIP | struct | stroke | stat gap | pixel AUC | link share / lone |
|---|---|---|---|---|---|---|---|
| plain | 5.86 | 2.70 | 0.633 | 0.621 | 0.173 | 0.612 | 0.730 / 0.061 |
| noise tau 1 | 18.03 | 5.07 | 0.728 | 0.758 | 0.746 | 0.896 | 0.639 / 0.092 |
| noise tau 0.5 | 17.58 | 5.02 | 0.757 | 0.769 | 0.864 | 0.915 | 0.625 / 0.096 |
| belief 0.5 | 5.79 | 2.61 | 0.633 | 0.613 | 0.177 | 0.645 | 0.730 / 0.060 |
| belief 0.8 | 5.66 | 2.43 | 0.706 | 0.726 | 0.324 | 0.738 | 0.761 / 0.054 |

- **A cannot read a sampled map it was not trained on.** It cuts a tenth more links and the draws turn to confetti;
  the arm needs the trained fork, not a draw-time switch.
- **A remembered belief trades, it does not win.** At 0.8 lasting doubt is rarer than one step's, so fewer joined
  links are revised: link share 0.761 against the real 0.722. The sheet shows larger flat regions (the clock becomes a
  flat oval), which CLIP and DINO like a little, and the struct, stroke, pixel and stat critics read the over-joining.
  At 0.5 it ties. The DINO lead (0.20 on two seeds) is below the 0.3 needed for a four-seed read, and the stat gap
  doubles: not kept.

Arm 3, area revision (area1, 2026-11-24, `a.area`): once, at a share of the steps, each 5x5 patch holding at least k
committed links A doubts (own value below 0.5) is hidden and redrawn jointly over 32 steps, same seeds:

| arm | DINO (seeds 0 / 100) | CLIP | struct | stat gap |
|---|---|---|---|---|
| plain | 5.86 (5.74 / 5.99) | 2.70 | 0.633 | 0.173 |
| at 0.5, k 4 | 6.20 (5.99 / 6.40) | 2.73 | 0.619 | 0.206 |
| at 0.5, k 2 | 5.96 (5.49 / 6.43) | 2.65 | 0.619 | 0.189 |
| at 0.75, k 4 | 6.01 (6.01 / 6.01) | 2.70 | 0.633 | 0.181 |

- **Redrawing the patches A doubts does not fix layouts.** No arm leads; DINO and the stat gap are a little worse
  and struct a little better at 0.5. A's doubts are not where its layouts go wrong, or A redraws a patch into the same
  layout: either way the arm is closed at two seeds.

Arm 1's fork (samp1, 2026-11-24): cool1 best trained 75 min at LR 1e-4 with `a.map=noise:1`, so A learns the sampled
map it is fed. Its bench read went 8.74, 8.70, 8.92 at 30/60/75 min; the 60-min best on seeds 0 / 100 reads DINO 8.52
/ 8.71 (hold1 5.74 / 5.99), CLIP 2.97 / 3.33, struct 0.681 / 0.643, stat gap 0.20 / 0.15, link share 0.72.

- **A trained on a sampled map stays 2.7 DINO behind the averaged one.** The sheet shows confetti and striped colour
  fields where hold1 draws flat regions: one noise draw a link commits A to a guess it then cannot undo, and the
  average was carrying information, not hedging. Arm 1 is closed.

## B colours A's regions better than the real image would (rgo1)

`probes/palette/a_region_oracle.py` colours each region of hedge1's plain draws (hold1, seeds 0 / 100) with the real
window's most common token inside it, an oracle B that knows the image. It reads DINO 6.82 / 6.94, CLIP 2.77 / 2.81,
struct 0.80, stat gap 1.0, against coolb1's own 5.74 / 5.99, 2.73 / 2.67, 0.64 / 0.63, 0.17.

- **B is not what loses on A's layouts, so a B-on-A fine-tune has little to gain.** Where A joins across a real
  edge, the majority colour erases the minority and the colours collapse (stat gap 1.0); B colours the same regions
  the way a real image would look. The chain's gap is the layout itself.

## The scene prior's share of the gap (e2e1)

`probes/palette/e2e_read.py` runs the deploy A and B (hold1 best, coolb1 best, revise 0.3) on the bench with the scene
prior's inputs piece by piece, drawn with the deploy cold sampler (cells 0.8:0.3, palette T 1, 32 steps). The real
inputs are hold1's own read. Seeds 0 / 100:

| inputs from the prior | DINO | CLIP | struct | stat gap | colour AUC |
|---|---|---|---|---|---|
| none (real) | 5.28 / 5.99 | 2.43 / 2.67 | 0.630 / 0.627 | 0.160 / 0.173 | 0.668 / 0.638 |
| plan | 6.92 / 7.00 | 2.86 / 3.11 | 0.644 / 0.691 | 0.233 / 0.185 | 0.641 / 0.667 |
| palette and count | 6.58 / 6.16 | 3.33 / 3.23 | 0.708 / 0.657 | 0.308 / 0.312 | 0.742 / 0.748 |
| both (the deploy chain) | 6.97 / 6.98 | 3.51 / 3.26 | 0.687 / 0.641 | 0.266 / 0.316 | 0.739 / 0.740 |

- **The plan costs DINO, the palette costs CLIP and statistics.** The prior's plan alone adds 1.3 DINO, as much as
  both together; its palette alone adds 0.7 CLIP, doubles the stat gap and lifts the colour critic from 0.65 to 0.74.
- **A's gains since rp3c never reached the chain.** The deploy chain reads 6.97 / 6.98; rp3c on the prior's plans read
  6.99 / 7.04 (part 22's best-of-k table), while A on real plans went from about 7.0 to 5.6 on these seeds. With
  drawn inputs the prior is now the gap, and the sheet shows where: plan-cell blocks and garish palettes on windows
  whose layout A otherwise draws well.

## The prior's plan against no plan (e2e2)

The same read with the plan dropped (every cell pk + 1, the token A and B learned on plan_drop 0.1), seeds 0 / 100:

| inputs | DINO | CLIP | struct | stat gap | colour AUC |
|---|---|---|---|---|---|
| real plan, real palette | 5.28 / 5.99 | 2.43 / 2.67 | 0.630 / 0.627 | 0.160 / 0.173 | 0.668 / 0.638 |
| prior's plan, real palette | 6.92 / 7.00 | 2.86 / 3.11 | 0.644 / 0.691 | 0.233 / 0.185 | 0.641 / 0.667 |
| no plan, real palette | 16.21 / 17.23 | 7.02 / 6.74 | 0.740 / 0.774 | 0.128 / 0.194 | 0.668 / 0.725 |
| no plan, prior's palette | 16.42 / 16.51 | 7.48 / 7.57 | 0.734 / 0.734 | 0.308 / 0.311 | 0.748 / 0.771 |

- **The prior's plan already carries most of the layout.** Without a plan A+B lose 10-11 DINO; the prior's plan
  takes back 9.5 of the 11, and a real plan the last 1.5. A plan is not optional at deploy, and the remaining DINO gap
  is the plan's quality.
- **The palette's tell does not depend on the plan.** The prior's palette lifts the stat gap to 0.31 and the colour
  critic to 0.75 with or without a plan: it is the palette itself.

## The prior's cooldown, and fit against sampling (spcool1, prior_diag)

spcool1 decayed the prior's LR linearly to 0 over 60 train-min from its 240-min checkpoint. Held loss fell from 3.061
to 3.008, and the chain got worse (seeds 0 / 100):

| prior | plan arm DINO | both arm DINO | both arm CLIP |
|---|---|---|---|
| cap (constant LR) | 6.92 / 7.00 | 6.97 / 6.98 | 3.51 / 3.26 |
| cool1 (cooled) | 7.19 / 7.75 | 7.54 / 7.45 | 3.63 / 3.34 |

`probes/palette/prior_diag.py` asks why. It reads the prior's masked-diffusion bound (nats a token) on 512 windows:

| windows | palette | cells | distinct codes |
|---|---|---|---|
| train | 1.044 | 1.252 | |
| held | 1.147 | 1.385 | 31.0 |
| prior's draws of held, 32 steps | 1.265 | 1.671 | 36.9 |
| prior's draws of held, 256 steps | 1.278 | 1.620 | 35.8 |

- **The prior fits well enough; it draws badly.** The train-to-held gap is 0.13 nats a cell. Its own draws score
  0.29 nats a cell worse than real windows under the same model, and 8x the steps close only a fifth of that. So the
  sampler leaves the model's distribution, and the cause is not parallel commits. A better fit drawn the same way
  does not help, which is why the cooldown lost: it was not adopted, and spa1 trains on cap.
- **A larger prior is not the first lever.** The next is the draw itself: commit order by confidence (MaskGIT) and
  revising low-confidence commits, which gained A 0.3-0.5 DINO in part 22. `probes/palette/prior_order.py` reads
  the bound, distinct codes and a plan c2st for each order on CPU before any chain read.

## Commit order and revision on the prior's draws (prior_order)

`probes/palette/prior_order.py`, 512 held windows, 32 steps. Real: distinct codes 31.0, equal neighbours 0.500,
bound 1.385 nats a cell, 20.5 colours. The plan c2st reads draws against real plans (0.5 = indistinguishable).
Gibbs k: k rounds that each hide a random 30% of the drawn cells and redraw them at T 1 given the rest.

| draw | distinct | equal nbrs | bound cells | plan c2st | colours |
|---|---|---|---|---|---|
| random T1 | 36.9 | 0.468 | 1.671 | 0.648 | 19.4 |
| random T1 + Gibbs 2 | 36.8 | 0.471 | 1.652 | 0.646 | 19.4 |
| random T1 + Gibbs 6 | 36.5 | 0.476 | 1.608 | 0.631 | 19.4 |
| cold (deploy) | 29.6 | 0.551 | 1.227 | 0.669 | 18.5 |
| cold + Gibbs 2 | 30.2 | 0.546 | 1.254 | 0.666 | 18.5 |
| cold + Gibbs 6 | 30.8 | 0.542 | 1.262 | 0.642 | 18.5 |

- **Confidence order collapses the palette.** "Unused" is the likeliest palette token, so MaskGIT order commits it
  first and the draws keep 5-7 colours. It is ruled out at every Gumbel scale tried (0, 1, 3).
- **Revision walks a draw back toward the model only slowly.** Six rounds redraw each cell about 1.8 times. They
  close a fifth of random T1's bound gap; the c2st moves 0.02-0.03, inside its draw-to-draw noise (below).
- **Busy against smooth is not the tell.** Random T1 is busier than real and the cold sampler is smoother, yet both
  read 0.63-0.67 c2st. A temperature between them would not reach 0.5. So no cheap sampler change fixes the
  prior's plans. The fix needs a signal from outside the prior's own likelihood: a downstream reward (stage 3 of the
  chain fine-tune) or a plan critic.

`probes/palette/prior_tell.py` splits the plan c2st by feature group: which codes a plan uses (the mean and spread of
their shape embeddings) against how it arranges them (distinct codes, equal neighbours, singletons, largest count).

| draw | distinct | all | code mean | code spread | counts |
|---|---|---|---|---|---|
| random T1 | 36.9 | 0.648 | 0.543 | 0.520 | 0.747 |
| cold 0.8:0.3 (deploy) | 29.6 | 0.669 | 0.588 | 0.634 | 0.621 |
| cold 0.8:0.15 | 31.5 | 0.648 | 0.577 | 0.601 | 0.660 |
| cold 0.9:0.3 | 32.7 | 0.628 | 0.559 | 0.563 | 0.669 |
| cold 0.9:0.15 | 33.8 | 0.638 | 0.556 | 0.551 | 0.696 |
| cold 0.95:0.5 | 33.9 | 0.615 | 0.538 | 0.535 | 0.692 |

- **The prior picks the right shapes and arranges them wrong.** At T 1 its codes read near chance (0.52-0.54), and
  the counts carry the tell (0.75). Cooling trades one for the other: fewer, likelier codes narrow the shapes.
- **No temperature fixes the arrangement.** The setting whose mean distinct count matches real (31.5 against 31.0)
  still reads 0.66 on the counts. The tell is how codes are laid out, not how many. This is why stage 3 trains the
  prior against a critic (`probes/palette/prior_adv.py`).

## Chain fine-tune stage 1: A on the prior's plans (spa1)

A from hold1 at lr 1e-4, 2 train-hours. Half the windows have a U(0.1, 0.9) share of their plan cells redrawn by the
cap prior, and the target is still the real window. Evals use the prior's deploy draw of the bench plans (seed 0, real
palette), so step 0 is hold1 on drawn plans:

| train-min | DINO | CLIP | struct AUC | stat gap | lone1 | pixel AUC | held bce50 |
|---|---|---|---|---|---|---|---|
| 0 | 7.267 | 3.163 | 0.654 | 0.172 | 0.052 | 0.660 | 0.0566 |
| 30 | 7.421 | 3.114 | 0.655 | 0.318 | 0.066 | 0.730 | 0.0567 |
| 60 | 7.446 | 3.303 | 0.647 | 0.216 | 0.060 | 0.680 | 0.0566 |
| 120 | 7.578 | 3.392 | 0.674 | 0.165 | 0.046 | 0.708 | 0.0566 |

- **Training A on drawn plans against real targets made it worse on drawn plans.** DINO rose at every eval, and
  real-plan BCE stayed flat. By 120 min the sheet's drawn-plan column paints larger flat blocks. A learned to trust
  the plan less, and that cost detail. In a redrawn cell the real target contradicts the plan, so the loss teaches A
  to discount plans, not to fix a wrong one. No ground truth exists for "the right image under a wrong plan".
- **So the plan is the place to fix it.** Stage 3 (`probes/palette/prior_adv.py`, padv1) trains the prior against a
  critic of its draws. A trained adversarially is the fallback if the plans cannot be made real.

`probes/palette/prior_regions.py` asks whether a two-stage prior (regions on the 16 x 16 grid, then a code a region)
would help. It gives the current prior the real plan's regions (4-connected cells of one code, 48.9 a window) and
fills one code a region, never a committed neighbour's code. All arms use the real palette:

| fill | distinct | equal nbrs | c2st all | codes | counts |
|---|---|---|---|---|---|
| plain draw, cold | 29.5 | 0.554 | 0.685 | 0.665 | 0.632 |
| real regions, cold | 29.3 | 0.501 | 0.695 | 0.687 | 0.593 |
| plain draw, T 1 | 37.1 | 0.470 | 0.684 | 0.583 | 0.757 |
| real regions, T 1 | 30.9 | 0.501 | 0.705 | 0.697 | 0.610 |

- **Perfect regions leave the plans as detectable as before.** The counts tell falls only 0.63 to 0.59, and the code
  choice stays off. Most of the gap is which codes fill the regions and how codes repeat across regions that do not
  touch, not the regions' layout.
- **At T 1, real regions fix much of the arrangement but spoil the codes.** Counts fall 0.76 to 0.61 and distinct
  codes match real, yet the code c2st rises 0.58 to 0.70: the prior was never trained to fill a whole region, and the
  mean log-prob over a region's cells picks generic codes. Even a trained filler that matched the plain draw's codes
  would land near 0.6, not 0.5. A two-stage prior stays a second fallback behind stage 3, not the next build.

**The plan c2st's noise.** The deploy sampler reseeded (seeds 1-5, `prior_tell.py SEEDS=`) reads 0.669, 0.642, 0.659,
0.636, 0.699 on all features: mean 0.661, sd 0.025. The counts alone read 0.621-0.640 (sd 0.008), the codes 0.58-0.64.
A single-draw difference under 0.05 on all features is noise: the Gibbs rounds, the cold settings other than 0.95:0.5
(0.615, two sd under the mean) and the cold region fill are all inside it. The conclusions above rest on the larger
moves (counts 0.75 against codes 0.53 at T 1; counts 0.76 to 0.61 with real regions), which are not.

## Stage 3: the prior against a critic of its plans (padv1)

`probes/palette/prior_adv.py` fine-tunes the cap prior with a 4.1M transformer critic (real window against the deploy
sampler's draw of it, BCE), GRPO-style: 8 draws a window, the critic's logit standardised within the 8 as advantage,
on the draw's MDM bound at one random rate (beta 0.5, lr 3e-5, critic lr 1e-4), plus the prior's own real-data loss.
Stopped at 60 of 120 train-min:

| train-min | c2st all | codes | counts | critic AUC | held NLL | drawn colours (real 20.5) |
|---|---|---|---|---|---|---|
| 0 | 0.698 | 0.678 | 0.622 | 0.50 | 3.068 | 18.7 |
| 30 | 0.657 | 0.633 | 0.619 | 0.61 | 3.063 | 19.2 |
| 60 | 0.647 | 0.621 | 0.625 | 0.68 | 3.060 | 19.1 |

Five reseeds on CPU read 0.63-0.65 on all features (cap: mean 0.661, sd 0.025) and 0.63-0.64 on counts (cap
0.621-0.640).
The chain read (A hold1, B coolb1) on the 60-min prior, seeds 0 / 100:

| prior | plan arm DINO | both arm DINO | both arm CLIP |
|---|---|---|---|
| cap | 6.92 / 7.00 | 6.97 / 6.98 | 3.51 / 3.26 |
| padv1, 60 min | 7.87 / 7.05 | 7.18 / 7.32 | 3.64 / 3.32 |

- **The critic moved the code choice, not the arrangement, and the images got worse.** Its plans pass the linear plan
  c2st about as often as cap's, within the noise, and A paints worse images from them. Like the cooldown (cool1), a
  prior that moved away from cap lost chain DINO while its own measures held or improved.
- **So a plan's own statistics do not predict what A makes of it.** Neither held NLL (cool1) nor a plan critic (padv1)
  tracks chain DINO. A prior objective has to see the image, or A has to make wrong plans good. The e2enoise job reads
  the plan arm on four more seeds for cap and padv1, to size the chain read's own noise before this is a rule.

next: [An autoregressive scene prior, two stages, and the chain read's noise](25-an-autoregressive-prior.md)
