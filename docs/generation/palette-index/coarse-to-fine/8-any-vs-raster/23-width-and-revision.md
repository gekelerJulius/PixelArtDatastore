# Width, then revision in place

previous: [A drifts on its own draws](22-a-drifts-on-its-own-draws.md) · [index](../8-any-vs-raster.md)

## Twice the width ties (wide1)

`nets.widen` doubles A's width (d 384 to 768, 59.5M params) as the same function: each channel is copied, and each
weight that reads a copied pair is split a / 1 - a with one random share per pair, so the copies' gradients differ
from the first step (exact to 2e-7 in float64 on the deploy checkpoint). It trained with activation checkpointing
(`--grad-ckpt`, 7.5 GB) at 2.5x the time a step, and draws 2.35x slower. At 73 train-min, against step 0:

| | held BCE 90% | DINO FD | CLIP FD | struct | stroke | link share / lone |
|---|---|---|---|---|---|---|
| step 0 | 0.2962 | 7.06 | 3.07 | 0.668 | 0.699 | 0.737 / 0.051 |
| 30 min | 0.2990 | 7.03 | 3.28 | 0.644 | 0.698 | 0.722 / 0.057 |
| 73 min | 0.2997 | 7.10 | 3.11 | 0.634 | 0.707 | 0.723 / 0.061 |

The held loss did not fall (parent 0.2956), nor did the 100-step train loss (0.159-0.162 against the parent's plateau
0.155), and the sheet matches the parent's. A's gap is not capacity.

## Revision in place (rev1)

A committed link was final. Now `ADraw.revise` re-reads every pixel each step and flips a committed link whose own
value A gives below `revise`; the draw costs 210 s against 207 s for the 256 windows. `a_loss(flip=)` teaches it:
up to `flip` of the known links are shown flipped (a U * flip share a window) and the BCE also covers known links, as
many as hidden ones, so A learns to tell a wrong committed link (GIDD's uniform noise beside the mask, for two values).
`--spec a.revise=0.2` makes the trainer's evals draw that way.

The sweep (`scratchpad/queue_revsweep*.sh`: `pad.gen.edgecol.eval` on linksrp3 best.pt and breg best.pt, `--set
a.revise=R`, seeds 0 / 100) is the deploy A, untrained for flips, drawing with revision:

| revise | DINO FD (0 / 100) | mean | CLIP FD | struct | pixel AUC | link share / lone |
|---|---|---|---|---|---|---|
| 0 | 6.39 / 6.95 | 6.67 | 2.99 | 0.643 | 0.754 | 0.736 / 0.054 |
| 0.1 | 6.29 / 6.35 | 6.32 | 2.86 | 0.640 | 0.714 | 0.746 / 0.050 |
| 0.2 | 6.33 / 6.12 | 6.22 | 2.94 | 0.633 | 0.699 | 0.745 / 0.050 |
| 0.3 | 5.99 / 6.22 | 6.10 | 2.90 | 0.631 | 0.717 | 0.746 / 0.050 |
| 0.4 | 5.97 / 6.29 | 6.13 | 2.83 | 0.665 | 0.704 | 0.746 / 0.050 |
| 0.5 | 5.85 / 6.41 | 6.13 | 2.95 | 0.689 | 0.621 | 0.746 / 0.051 |

Real: link share 0.722, lone px 0.055. Revising in place gains 0.57 DINO at 0.3 (both seeds, 9%), with CLIP, struct and
pixel AUC no worse, at no draw cost. Unlike part 22's rewind, whose lone pixels rose to 0.07, flipping in place keeps
each link's neighbourhood. DINO flattens above 0.3 while struct rises (0.69 at 0.5: following A's argmax everywhere
reads as drawn). Link share rises 0.01 at every threshold: revision mostly joins, so the over-joining stays. The deploy
draw takes revise 0.3; rev2 trains the flip loss with its evals drawn at 0.3 (rev1, at 0.2, was replaced after 6
train-min). An earlier note compared rev1's step 0 (6.34) with wide1's 7.06, an older B on another card run: the paired
baseline is the row above.

### rev2: training on random flips teaches smoothing

rev2 forked linksrp3 best.pt with `flip = 0.2`, evals drawn at revise 0.3 (`scratchpad/queue_rev2.sh`), and was stopped
at its 30-min eval (seed 0; step 0 is the same weights):

| eval | held BCE 10 / 50 / 90 % | DINO FD | struct | pixel AUC | link share / lone |
|---|---|---|---|---|---|
| step 0 | 0.0216 / 0.058 / 0.296 | 6.29 | 0.645 | 0.66 | 0.747 / 0.047 |
| 30 min | 0.0273 / 0.069 / 0.304 | 6.52 | 0.676 | 0.77 | 0.753 / 0.040 |

The held loss rose 18% at 50% while the train loss fell (0.154 to 0.143); wide1's fork from the same file moved it
0.0581 to 0.0587. Every judge got worse, and both link counts moved away from real. A random flip mostly breaks a stroke
or leaves a lone pixel, so undoing random flips teaches A to smooth: it strengthens the join bias revision already has.
A revision loss needs A's own errors as its noise, not uniform flips. The step-0 DINO (6.29 against the sweep's 5.99
on seed 0) differs because `breg/best.pt` moved between the two: a draw sweep now copies B first.

The stop was premature, on two counts. It took one seed and one eval, while the gate planned 60 min on two seeds. It
also compared two different tasks. The held BCE scores the plain task (clean context, hidden links only). The train
loss scores the flip task (flipped context, known links scored too). On the same held windows and masks
(`probes/palette/flip_held_read.py`, CPU), the result is:

| A | Plain, 10 / 50 / 90 % | Flip 0.2, 10 / 50 / 90 % |
|---|---|---|
| parent (linksrp3 best) | 0.0204 / 0.0569 / 0.2989 | 2.114 / 1.306 / 0.535 |
| rev2 at 30 min | 0.0268 / 0.0663 / 0.3048 | 0.068 / 0.124 / 0.270 |

On its own task, rev2's held loss fell tenfold, so it was not overfitting. The plain rise is the cost of trusting known
links less. Neither task is the deploy context (A's own draws), so the judges decide (`scratchpad/queue_rev2read.sh`,
the frozen B, revise 0.3, DINO FD at seeds 0 / 100 / 200 / 300):

| A | DINO FD | mean | CLIP FD | struct | stroke | stat gap | pixel AUC | link share / lone |
|---|---|---|---|---|---|---|---|---|
| parent (linksrp3 best) | 6.12 / 6.22 / 6.57 / 6.32 | 6.30 | 2.92 | 0.646 | 0.686 | 0.192 | 0.680 | 0.742 / 0.051 |
| rev2 at 30 min | 6.97 / 7.01 / 6.42 / 6.94 | 6.83 | 2.82 | 0.665 | 0.695 | 0.378 | 0.762 | 0.748 / 0.053 |

Uniform flips lose on three of four seeds, and the stat gap doubles. Three things in the loss worked against it. A
random flip is an obvious break, unlike A's own errors. Half the BCE went to known links, nine in ten of them shown
unflipped, so the plain task got half the gradient. And the fork ran at the full LR, whose noise is the join bias.
`a_loss(self_flip=w)` keeps the idea and changes all three: the flip share is re-drawn from A's own gradient-free
guess with those links hidden, only the re-drawn links are scored, at weight w, and rev3 forks the cooled A at 1e-4,
paired with hold1 (the same fork without it).

### rev3: A's own errors as the flip noise loses too

rev3 (`scratchpad/queue_rev3.sh`, `flip = 0.5`, `self_flip = 0.2`) was stopped at its first eval, 30 train-min (seed 0,
revise 0.3, coolb1 B):

| A | DINO FD | CLIP FD | struct | stroke | pixel AUC | stat gap | lone (real 0.055) | held BCE 50% |
|---|---|---|---|---|---|---|---|---|
| fork start (cool1 best) | 5.87 | 2.75 | 0.659 | 0.600 | 0.673 | 0.268 | 0.059 | 0.0571 |
| hold1 at 30 min | 5.35 | 2.57 | 0.618 | 0.599 | 0.657 | 0.167 | 0.056 | 0.0566 |
| rev3 at 30 min | 7.50 | 2.94 | 0.823 | 0.785 | 0.819 | 0.308 | 0.107 | 0.0666 |

1.6 DINO worse than its own start is three times the same-seed redraw noise, and struct AUC, lone pixels and the plain
held BCE agree, so one seed decided. A trained to doubt its known links draws twice the real lone pixels. The doubt
splits regions, where uniform flips (rev2) had smoothed them. Both teach the plain task less: held BCE rose by 0.010
here and by 0.009 in rev2. A revision loss of either kind costs more than it fixes. Revision stays a draw-time rule,
and the ways to commit without hedging are [todo/207](../../../../../todo/207-commit-without-hedging.md).

### Split thresholds do not move the join bias (revsweep3)

`ADraw.revise_cut` splits the thresholds: `revise` joins, `revise_cut` cuts (`scratchpad/queue_revsweep3.sh`, the deploy
A, a frozen copy of B, seeds 0 / 100):

| join / cut | DINO FD (0 / 100) | mean | CLIP FD | struct | pixel AUC | link share / lone |
|---|---|---|---|---|---|---|
| 0.3 / 0.3 | 6.38 / 6.22 | 6.30 | 2.89 | 0.637 | 0.712 | 0.746 / 0.050 |
| 0.3 / 0.5 | 6.01 / 6.42 | 6.22 | 2.98 | 0.675 | 0.731 | 0.746 / 0.052 |
| 0.2 / 0.4 | 5.88 / 6.15 | 6.01 | 2.89 | 0.657 | 0.665 | 0.745 / 0.051 |
| 0.1 / 0.4 | 6.28 / 6.08 | 6.18 | 3.00 | 0.657 | 0.674 | 0.745 / 0.051 |
| 0.0 / 0.3 | 6.00 / 6.28 | 6.14 | 2.84 | 0.651 | 0.739 | 0.742 / 0.051 |
| 0.0 / 0.5 | 6.16 / 6.47 | 6.32 | 3.03 | 0.686 | 0.697 | 0.742 / 0.053 |

Every arm is within the seed spread (about 0.3 DINO, 5%) of the baseline, and link share stays at 0.742 to 0.747
against the real 0.722 even when revision may only cut. The excess joins are not links A doubts at the end: A is sure
of them. Revision stays at 0.3 / 0.3. Today's B reads 6.30 here against the earlier sweep's 6.10 with an older B, so
draw sweeps keep a frozen B.

Next: the LR cooldown part 22 planned (`scratchpad/queue_cool1.sh`, `train.cool`): forked from w540.pt (held BCE flat
since 240 train-min), the LR decays linearly to 0 over 24000 steps, evals at revise 0.3 with the frozen B.

## The LR cooldown takes A to the real link share (cool1)

`train.cool` decays the LR linearly to 0 over that many steps from a fork's step 0. cool1 forked w540.pt (RP3 at 540
train-min, held BCE flat since 240) with `cool = 24000` (95 train-min), evals at revise 0.3 with the frozen B, seed 0:

| eval | LR | held BCE 50 / 90 % | DINO FD | CLIP FD | struct | stroke | link share / lone |
|---|---|---|---|---|---|---|---|
| step 0 (w540) | 3e-4 | 0.0577 / 0.2944 | 5.97 | 3.00 | 0.686 | 0.679 | 0.736 / 0.049 |
| 30 min | 2.0e-4 | 0.0574 / 0.2934 | 6.06 | 2.76 | 0.660 | 0.631 | 0.736 / 0.054 |
| 60 min (best.pt) | 1.1e-4 | 0.0571 / 0.2921 | 5.51 | 2.79 | 0.659 | 0.608 | 0.722 / 0.060 |
| 105 min (end) | 0 | 0.0566 / 0.2905 | 6.11 | 2.82 | 0.682 | 0.582 | 0.716 / 0.061 |

Four seeds settle it (`scratchpad/queue_coolread*.sh`, frozen B, revise 0.3; DINO FD at seeds 0 / 100 / 200 / 300):

| A | DINO FD | mean | CLIP FD | struct | stroke | link share / lone |
|---|---|---|---|---|---|---|
| w540.pt | 6.32 / 6.51 / 6.89 / 7.05 | 6.69 | 2.90 | 0.666 | 0.665 | 0.733 / 0.051 |
| cool1 best.pt (60 min) | 5.76 / 6.04 / 6.44 / 6.42 | **6.17** | 2.73 | 0.658 | 0.643 | 0.719 / 0.062 |
| cool1 end (seeds 0 / 100) | 6.19 / 6.86 | 6.53 | 2.87 | 0.663 | 0.586 | 0.716 / 0.061 |

- **The cooldown does what width, revision, thresholds and the flip loss could not**: link share falls to the real
  0.722. The join bias that built up along A's own draws was the noise of a constant LR, not a missing input.
- **A partial cooldown draws best.** best.pt (LR at a third) beats its parent on all four seeds by 0.52 DINO (8%). The
  end keeps lowering the held loss but over-splits (link share 0.716, hatching in busy windows on the sheet), so past
  some point the lower held loss buys a worse drawer. Lone pixels now run over real (0.062 against 0.055).
- **A re-draw of one checkpoint on one seed moves DINO by up to 0.4** (w540 at seed 0: 5.97 in cool1's step 0, 6.32
  here), so an A decision below about 0.5 DINO needs four seeds.

cool1's best.pt (`scratchpad/cool1/best.pt`, step 15302) is the deploy A, drawn at revise 0.3. coolb1 gives region B
the same cooldown, a fork of `breg/last.pt` at 840+ train-min.

## B's cooldown ties in the chain (coolb1)

coolb1 forked `breg/last.pt` with `cool = 27040` (B's evals colour the bench's real links, seed 0):

| eval | ce50 | DINO FD | CLIP FD | struct |
|---|---|---|---|---|
| step 0 | 1.366 | 2.45 | 0.859 | 0.534 |
| 30 min (best.pt) | 1.357 | 2.37 | 0.792 | 0.537 |
| 60 min | 1.340 | 2.66 | 0.823 | 0.541 |
| end (step 27040) | 1.329 | 2.59 | 0.820 | 0.563 |

As with A, the held loss keeps falling while the judges peak early. In the chain (`scratchpad/queue_coolab.sh`, the
deploy A, revise 0.3, DINO FD at seeds 0 / 100 / 200 / 300):

| B | DINO FD | mean | CLIP FD | struct | stroke | stat gap |
|---|---|---|---|---|---|---|
| frozen B (`revsweep3/b_frozen.pt`) | 5.59 / 6.04 / 6.52 / 6.42 | 6.14 | 2.68 | 0.652 | 0.646 | 0.218 |
| coolb1 best.pt | 5.72 / 6.13 / 6.38 / 6.38 | 6.15 | 2.66 | 0.656 | 0.645 | 0.217 |
| coolb1 end | 5.98 / 6.14 / 6.38 / 6.48 | 6.24 | 2.70 | 0.657 | 0.645 | 0.240 |

All three tie (the seed spread is 0.8). B on real links reads 2.4 against 6.1 for the chain, so A's links are the
gap, and B's cooldown only shows where B colours real links. coolb1 best.pt is the deploy B: a chain tie, and better
on real links. The next lever is A's.

## A constant 1e-4 holds the cooled A's level (hold1)

hold1 (`scratchpad/queue_hold1.sh`) trains cool1's best.pt on at a constant 1e-4, the LR it had there, with no flip,
for 75 min. It is rev3's paired control and asks whether the cooled point is an operating point or a passing dip.
Four seeds, coolb1 B, revise 0.3 (DINO FD at seeds 0 / 100 / 200 / 300):

| A | DINO FD | mean | CLIP FD | struct | stat gap | lone (real 0.055) |
|---|---|---|---|---|---|---|
| cool1 best (coolab) | | 6.15 | 2.66 | 0.656 | 0.217 | 0.062 |
| hold1 best.pt (30 min) | 5.28 / 5.99 / 6.40 / 6.04 | **5.93** | 2.58 | 0.628 | 0.186 | 0.062 |
| hold1 last.pt (75 min) | | 6.14 | 2.62 | 0.644 | 0.192 | 0.053 |

A low constant LR is an operating point: hold1 best gains 0.22 DINO with CLIP, struct and stat gap all better, and its
end ties the start. hold1's best.pt is the deploy A, and forks of it (det1) train at 1e-4.

## Where the gap lives: simple and busy windows (busy_split)

Do the judges catch busy windows only? They average all 256 bench windows. (The sheet's columns are real, real
regions, drawn regions and draw; the two region maps are in random colours and look like confetti on busy windows.)
`probes/palette/busy_split.py` splits the windows into thirds by the real window's same-colour region
count (medians 75 / 165 / 441) and reads the held-out critic (folds by scene) per third. The chain is the coolab draws
with coolb1 best.pt (four seeds), and B is coolb1 best.pt on real links (one seed, so about ±0.05 a third):

| draws | regions a window (simple / mid / busy) | DINO AUC | struct AUC | stroke AUC |
|---|---|---|---|---|
| real | 75 / 165 / 441 | | | |
| chain | 122 / 191 / 432 | 0.87 / 0.95 / 0.95 | 0.64 / 0.67 / 0.69 | 0.71 / 0.66 / 0.60 |
| B on real links | 75 / 163 / 438 | 0.59 / 0.71 / 0.81 | 0.53 / 0.59 / 0.66 | 0.50 / 0.51 / 0.51 |

- **Every third is caught in the chain.** DINO AUC is 0.87 even on simple windows, where A cuts 60% more regions
  than the real window has.
- **On busy windows B is half the gap.** Colouring the real links, B reads 0.81 on busy windows against 0.59 on
  simple ones. A perfect A would still leave busy scenes caught, so busy windows need a better B as well as a better A.

Regions by size, the mean count a window of 1, 2-4, 5-16 and 17+ pixel regions (simple / mid / busy third):

| draws | simple | mid | busy |
|---|---|---|---|
| real | 25, 19, 13, 14 | 81, 49, 27, 18 | 335, 139, 58, 24 |
| chain | 74, 34, 18, 14 | 122, 56, 28, 19 | 295, 115, 52, 26 |
| B on real links | 25, 18, 13, 14 | 80, 48, 27, 18 | 332, 138, 58, 24 |

- **A's extra regions are specks, at one rate everywhere.** Simple windows get three times the real single pixels (74
  against 25), and busy ones 12% too few (295 against 335); regions of 17+ pixels match. The overall lone share (lone1
  0.06 against 0.055) averages the two errors away. A does not set its speck rate from the window's context.

next: [Detail, belief and the prior's share](24-detail-and-belief.md)
