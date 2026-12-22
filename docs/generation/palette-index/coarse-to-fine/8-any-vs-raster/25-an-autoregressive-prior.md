# An autoregressive scene prior, two stages, and the chain read's noise

previous: [Detail, belief and the prior's share](24-detail-and-belief.md) · [index](../8-any-vs-raster.md)

The cap prior draws off-model (part 24): its own draws score 1.67 nats a cell under it against 1.385 for held windows.
TODO 208 ranks the fixes (owner, 2026-11-23): an autoregressive prior first, two stages (links, then codes) second,
retrieval only as an oracle. Every chain read here uses A hold1 best and B coolb1 best, revise 0.3, and DINO means
dino_fd32 unless named.

## The chain read's noise, and paired reads (e2enoise)

e2enoise read cap's plan arm on seeds 200-500 beside e2e1's 0 and 100: 6.92, 7.00, 7.79, 7.45, 7.32, 7.20 (mean 7.28,
sd 0.32). A seed fixes the eval windows and every draw, so two configurations on the same seeds are compared seed by
seed: `probes/palette/chain_paired.py` prints the per-seed differences and a t interval on their mean.

- **padv1 ties cap.** On the same six seeds it reads 7.39 against 7.28, difference +0.12 (95% CI -0.54 to +0.77).
  Part 24's "the images got worse" was two seeds of noise; the critic fine-tune bought nothing either way.
- **Decide a prior on six paired seeds.** Single reads of one configuration span 1 DINO; paired differences span
  about 1.1 and their mean has a standard error near 0.17.

## The autoregressive prior (arp1)

`probes/palette/prior_ar.py`: same width, depth, data, caption condition and colour codes as cap (6.2M parameters).
The condition slot, then the 256 plan cells in raster order, then the 64 palette slots, causal attention; outside cells
are flagged and forced. 120 train-min on the card:

| train-min | held NLL a token | c2st all | counts | codes | distinct codes (real 31.0) |
|---|---|---|---|---|---|
| 30 | 2.369 | 0.616 | 0.668 | 0.556 | 33.5 |
| 60 | 2.310 | 0.585 | 0.641 | 0.550 | 33.7 |
| 120 | 2.303 | 0.612 | 0.669 | 0.571 | 33.7 |

On the plan c2st it sits at cap's best reseeds (cap 0.64-0.70 all). The chain on its plans, cells cooled, the palette
at T 1 (as part 18), plan arm:

| sampler (seeds) | DINO | against cap, paired | CLIP FD | stat_gap |
|---|---|---|---|---|
| T 1 (0, 100) | 8.02 | +1.05 | 3.39 | 0.21 |
| first 30% of cells at 0.8, as cap (0, 100) | 7.21 | +0.25 | 3.01 | 0.20 |
| all cells at 0.9 (six) | 6.82 | -0.46 (-0.93 to +0.01) | 3.18 | 0.20 |
| all cells at 0.8 (six) | **6.69** | **-0.59 (-1.04 to -0.14)**, lower on 6 of 6 | 2.99 | 0.23 |

At 0.8 CLIP FD ties (+0.00, CI -0.21 to +0.21), struct AUC ties (-0.004, CI -0.03 to +0.02), and stat_gap rises 0.04
(CI -0.03 to +0.11).

- **A causal prior gains 0.6 DINO in the chain, once cooled.** Uncooled it is 1 DINO worse than cap: an AR draw at T 1
  takes the tail on every one of 256 cells. Cooling only the first 30% of cells, cap's setting, cools the top rows of
  an AR draw instead of a spread of cells across the window, and gains less.
- **Its plan statistics did not foretell this.** Held NLL and the plan c2st moved little between 60 and 120 min, and
  cap's c2st overlaps arp1's. The chain is the read.

The deploy chain, where the prior draws plan and palette (both arm), all cells at 0.8, against cap's deploy sampler on
the same six seeds (capboth): DINO 6.86 against 7.15, **-0.29 (CI -0.60 to +0.02)**, lower on 5 of 6; CLIP FD -0.03
and struct AUC +0.006, both ties. But stat_gap rises 0.25 to 0.36 (+0.11, CI +0.04 to +0.19, worse on all six), and its
worst stat is now log_colours where cap's is Lrange: the AR deploy draws hold fewer colours (median 14-15 an image,
cap 15.5-16, the AR plan with real palettes 17). The palette slots come last at T 1, after a cooled plan, and a
cooled plan uses fewer codes; the palette's mean size on held windows is close (19.6 against 20.5).

- **Half the plan arm's gain survives the AR palette, and the palette costs a pixel statistic.** The next AR run
  puts the palette before the plan, so cooling the cells cannot shrink it.

## Longer: arp2

arp1 resumed to 240 train-min. Held NLL rose (2.309 at 180, 2.319 at 240, against 2.303) while the plan c2st fell to
0.580, so `best.pt` stayed at 120 min and the 240-min weights were read apart (arp2r). Against arp1 on the same six
seeds at T 0.8: plan arm DINO 6.54 against 6.69, -0.15 (CI -0.70 to +0.41), lower on 3 of 6; deploy arm 6.84 against
6.86, -0.02 (CI -0.25 to +0.22); CLIP FD -0.13 (CI -0.31 to +0.04) and stat_gap +0.00, ties. Against cap the 240-min
weights read -0.74 (CI -1.19 to -0.29) on the plan arm and -0.30 (CI -0.64 to +0.03) deployed, both lower on 6 of 6.

- **Twice the training buys nothing the chain can see.** The AR prior is not short of steps at 120 min, so a longer
  or bigger run needs a reason beyond held NLL; the palette's order is the open lever.

## Palette first: arp3

`ORDER=pal` puts the 64 palette slots after the condition and before the plan cells, so the palette is drawn at T 1
before any cooled cell; otherwise as arp1, 120 train-min. Plan statistics as arp1's: held NLL 2.310, c2st all 0.614,
distinct codes 34.2, colours a palette 20.4 (real 20.5). On the same six seeds at T 0.8:

| arp3 against | arm | DINO | CLIP FD | stat_gap | struct AUC |
|---|---|---|---|---|---|
| arp1 | plan | +0.10 (-0.65 to +0.85) | +0.04 | -0.04 (-0.10 to +0.02) | -0.005 |
| arp1 | deploy | -0.03 (-0.56 to +0.50) | -0.02 | **-0.15 (-0.18 to -0.12)**, 6 of 6 | -0.014 |
| cap | plan | -0.49 (-1.32 to +0.34) | +0.04 | -0.00 | -0.009 |
| cap | deploy | **-0.32 (-0.71 to +0.08)**, 5 of 6 | -0.04 | -0.04 (-0.08 to +0.01) | -0.009 |

Deployed it reads DINO 6.83, CLIP FD 3.33, stat_gap 0.21 (arp1 6.86 / 3.35 / 0.36, cap 7.15 / 3.37 / 0.25).

- **Drawing the palette first gives back its colours and costs the images nothing.** The deploy stat_gap falls 0.15
  on every seed, below cap's, and DINO ties arp1. arp3 is the deploy prior: no metric is worse than cap's and DINO
  leads by 0.3, so the AR prior's plan gain now reaches the deploy chain whole.

Its cell temperature, bracketed on the deploy arm, paired against 0.8 on the same six seeds:

| cells at | DINO | stat_gap | CLIP FD |
|---|---|---|---|
| 0.7 | +0.28 (-0.22 to +0.78), lower on 1 of 6 | **+0.067 (+0.019 to +0.115)**, worse on 6 of 6 | +0.06 |
| 0.9 | **+0.79 (+0.41 to +1.17)**, worse on 6 of 6 | +0.01 (-0.03 to +0.05) | +0.17 (-0.01 to +0.35) |

- **0.8 is the cell temperature.** Cooler loses colours again even with the palette drawn first, warmer loses the
  images.

## Cooled: arp3c

Learning 50 cooled A for 0.52 DINO; arp3 ran at constant LR. `probes/palette/prior_ar_cool.py` resumes a prior_ar run
and decays its LR linearly to 0 over 35k steps (30 train-min, from arp3's 120). The MDM prior's cooldown had lost
(spcool1, part 24), but that was blamed on its sampler leaving the model, which an AR draw does not. At 150 train-min
cell NLL fell 0.002 and palette NLL rose 0.057 (1.153 to 1.210: the palette slots overfit as the LR falls), held NLL
2.365 against 2.310; plan c2st all 0.581 against 0.614. The final weights in the deploy chain at T 0.8, paired against
arp3 on the same six seeds: DINO **+0.13 (-0.35 to +0.61)**, lower on 3 of 6; CLIP FD -0.04, stat_gap +0.00, struct
AUC +0.015 (-0.004 to +0.033), all ties.

- **Cooling the prior buys the chain nothing, AR or MDM.** The plan c2st improved and the images did not (learning
  53 again). Learning 50 is A's, not a rule for every model in the chain; arp3 stays the deploy prior and the T 0.9
  follow-up (arp3c9) did not run.

## Two stages: the real links, filled by a trained plan B (planb1)

`probes/palette/plan_b.py`: cap plus a zero-start link embedding (does a cell's code differ from its right and lower
neighbour), trained 60 min to fill every code given the real links, the caption and geo. At T 1 its fill is the
closest to real plans of any drawn source: codes c2st 0.538, all 0.589, distinct codes 33.8, link agreement 0.964. But
counts stay at 0.679, since regions that do not touch choose their codes independently.

The chain on the real links with its codes (pbchain, T 1): **9.05 / 9.03**, against the real plan's 5.28 / 5.99 and
cap's 6.92 / 7.00.

Cooled to 0.8 (pbchain2): 7.70 / 7.04. Better than at T 1, still worse than cap (6.92 / 7.00) and well behind the AR
prior at 0.8 on the same seeds (6.60 / 6.23).

- **The real layout does not carry the plan's gain, and the best-scoring codes made the worst images.** The plan c2st
  ranks planb1 first and the chain ranks it last. Given the real links, the stage-2 fill alone loses to a one-stage
  prior, so a stage 1 that draws links can only lose more: two stages are closed.

## Retrieval as an oracle (e2enoise's nnplan and swap arms)

| plan source, seeds 0 / 100 | DINO |
|---|---|
| the window's own real plan | 5.28 / 5.99 |
| cap's draw | 6.92 / 7.00 |
| the nearest train window's real plan by caption (nnplan) | 8.03 / 7.94 |
| another held window's real plan (swap) | 12.42 / 11.45 |

- **A plan has to fit its window, not only look real.** Real plans retrieved by caption read 1 DINO worse than the
  prior's draws. The 1.3 left between cap and the own plan is fit to this window, which no statistic of plans alone
  can see, and which is why the plan c2st and held NLL fail as yardsticks.

## A reads the prior's cell states (pfa1, todo/209 arm 1)

A fork of hold1 adds arp3's per-cell hidden states (the AR net's state at the slot that predicts each plan cell) to
A's plan embedding through a zero-start linear layer, teacher-forced on the real plan and its random-part caption, 75
train-min at LR 1e-4. Its seed-0 bench read moved 5.72, 6.34, 5.90, 5.70 at 0/30/60/75 min, CLIP 2.59 to 2.71, link
share 0.731 to 0.74 (real 0.722). The chain on the 75-min weights, arp3 drawing at T 0.8, paired against hold1 on the
same six seeds:

| arm | DINO | CLIP FD | struct AUC | stat_gap |
|---|---|---|---|---|
| deploy | +0.42 (-0.14 to +0.99), worse on 5 of 6 | -0.10 (-0.28 to +0.07) | **+0.020 (+0.008 to +0.032)**, 6 of 6 | +0.02 |
| plan | +0.14 (-0.45 to +0.74) | -0.00 | **+0.015 (+0.002 to +0.028)** | **+0.033 (+0.008 to +0.057)** |

- **What the prior knows beyond its codes does not help A draw.** The states made every structure read worse and
  DINO no better, and A joined more regions with them. A reads the committed plan, and the split between the prior
  and A stands; a jointly trained model (arm 2) has no synergy here to build on.

next: [Where A's gap is: not B, not the step count](26-where-a-s-gap-is.md)
