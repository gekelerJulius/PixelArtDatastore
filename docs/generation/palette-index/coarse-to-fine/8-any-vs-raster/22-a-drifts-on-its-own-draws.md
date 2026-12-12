# A drifts on its own draws

previous: [A's carried soft map](21-a-s-carried-soft-map.md) · [index](../8-any-vs-raster.md)

## The pipeline on RP=3's best.pt (coldrp3)

The full chain (scene prior, cooled prior plan, A, B) with RP=3's best.pt (180 train-min), two seeds each:

| A sampling | DINO FD | CLIP FD | struct AUC | dino_probe | link share | lone px |
|---|---|---|---|---|---|---|
| cooled 0.9:0.3 (rp3c) | 6.99 / 7.04 | 3.51 / 3.26 | 0.709 / 0.717 | 0.958 / 0.968 | 0.774 / 0.789 | 0.050 / 0.043 |
| T 1 (rp3A1) | 7.23 / 7.24 | 3.69 / 3.60 | 0.662 / 0.684 | 0.967 / 0.976 | 0.749 / 0.766 | 0.053 / 0.047 |
| pipeline baseline, 3 seeds | 6.81 | 3.05 | 0.650 | | | |

Cooling wins DINO and CLIP on both seeds and loses struct on both; rp3c stays the pipeline reference (best-of-k's k =
1).
RP=3 does not beat the baseline end to end. The real link share is 0.683, and A joins too much on its own draws: 0.736
(180 min) and 0.723 (540 min) with real plans, 0.75 to 0.79 in the pipeline. Fed real context, A is calibrated (ECE
0.0008 at 50% hidden), so the excess joins build up along the draw, on A's own context: the chain's drift, not a
single step's bias (raw link inconsistency is 0.2 to 0.4%, too little for closure to explain it).

## A's loss has nearly stopped moving (`loss_split_read.py` on w540.pt)

Held BCE on the bench, 180 train-min (best.pt) against 540 (w540.pt): 0.4500 to 0.4487 at 99% hidden, 0.2879 to 0.2856
at 90%, 0.0505 to 0.0500 at 50%, under 1% each, with the class split unchanged. Six more hours at constant LR bought
almost nothing on any link class, while the drawn link share moved 0.736 to 0.723. The early uncertainty is near what
A can learn at this width and LR; the drift along its own draws is the part a corrector can still reach.

## Best-of-k scene plans do not help (`best_of_k.py`, queue_bok1.sh)

The scorer picks the best of k prior plans per caption, on the rp3c arm (k 1 is the coldrp3 row), seeds 0 / 100:

| k | DINO FD | CLIP FD | struct AUC | link share | lone px |
|---|---|---|---|---|---|
| 1 (rp3c) | 6.99 / 7.04 | 3.51 / 3.26 | 0.709 / 0.717 | 0.774 / 0.789 | 0.050 / 0.043 |
| 4 | 7.15 / 7.98 | 3.36 / 3.50 | 0.729 / 0.704 | 0.779 / 0.777 | 0.043 / 0.049 |
| 8 | 7.15 / 7.76 | 3.30 / 3.43 | 0.728 / 0.707 | 0.783 / 0.779 | 0.040 / 0.048 |

DINO FD is worse on both seeds at both k; CLIP and struct split by seed. The CPU gate said the scorer buys caption fit,
not plan realism, and the images agree: picking plans the scorer likes narrows them away from the real spread. Best-of-k
and its distillation into the prior are dropped; A's link share is unchanged, so the excess joins are not the plan's.

## Revising committed links trades DINO for structure (`revise_read.py`, queue_revise1.sh)

The draw rewinds once the committed share reaches `at`, re-hides `share` of the committed links (uniformly, or the
least confident of their own value) and redraws them among the rest. Real plans, linksrp3 best.pt, seeds 0 / 100:

| arm | DINO FD | CLIP FD | struct AUC | link share | lone px |
|---|---|---|---|---|---|
| deploy | 7.09 / 6.85 | 3.18 / 3.02 | 0.640 / 0.676 | 0.736 / 0.739 | 0.051 / 0.056 |
| rand 0.3:0.5 | 6.69 / 6.76 | 3.16 / 3.11 | 0.664 / 0.650 | 0.735 / 0.738 | 0.052 / 0.056 |
| conf 0.3:0.5 | 6.37 / 6.90 | 2.98 / 3.31 | 0.718 / 0.728 | 0.745 / 0.744 | 0.057 / 0.065 |
| conf 0.6:0.3 | 6.28 / 6.65 | 3.18 / 3.09 | 0.715 / 0.721 | 0.727 / 0.730 | 0.068 / 0.074 |
| conf 0.95:0.2 | 6.41 / 6.83 | 3.16 / 3.30 | 0.742 / 0.730 | 0.727 / 0.730 | 0.069 / 0.074 |
| conf, all three | 7.21 / 7.42 | 3.31 / 3.49 | 0.718 / 0.749 | 0.740 / 0.742 | 0.065 / 0.067 |

Real: link share 0.683, lone px 0.055. Rewinding helps DINO on both seeds, but less on seed 100 (deploy differs 0.24
between seeds). Uniform revision is the only arm that is free: DINO 0.24 better on the mean, struct unchanged.
Confidence revision gains 0.3 to 0.5 more DINO and costs 0.06 to 0.08 struct AUC. Its lone pixels rise to 0.068-0.074
against real 0.055, so the struct critic sees the redrawn links as scattered single-pixel islands. A lone re-hidden
link is pinned by its kept neighbours, so the least-confident links come back as noise, not as a different shape.
Link share barely moves (0.73 against 0.683): a rewind does not undo the over-joining. Stacking three rounds is worse
than none. Not adopted at deploy; the patch redraw (CRIT_DIL, critic1) is the test of whether a whole neighbourhood
redrawn together turns the DINO gain into a struct gain.

## A drawn-or-real critic cannot find A's errors (`link_critic.py`, queue_critic1.sh)

A Token-Critic corrector: A fills real windows from a random hide share r (U(0.1, 0.95) per batch), and a critic warm
from A (it reads links, valid, insides, plan and count) learns which links are A's draws. Then the deploy draw
re-hides links the critic flags (points, or radius-2 patches) in two rounds, 0.2 then 0.1, against the same share
picked at random. A RP=3 best.pt, real plans, today's B.

- **The critic reads the window, not the link.** Held AUC 0.677 at 60 min, but within one r band it is 0.50 to 0.52:
  it estimates how much of the window was drawn, which a flat grey sheet per window shows. Its other AUCs share the
  confound. About 6% of drawn links differ from real, so most drawn links carry no error to find.
- **Context alone holds no tell**: conv critics on links, valid and insides only (no plan, no count), receptive field
  3 to 63 px, 3000 steps each on the CPU, all read AUC 0.499 to 0.502 and train BCE 0.694 (chance 0.693).

| arm | DINO FD | CLIP FD | struct AUC | link share | lone px |
|---|---|---|---|---|---|
| deploy (none) | 6.44 / 7.10 | 3.00 / 3.14 | 0.664 / 0.664 | 0.739 / 0.737 | 0.050 / 0.057 |
| critic, points | 6.85 / 6.85 | 3.16 / 2.94 | 0.680 / 0.666 | 0.742 / 0.743 | 0.046 / 0.053 |
| random, points | 6.90 / 6.90 | 3.26 / 3.01 | 0.675 / 0.659 | 0.737 / 0.738 | 0.051 / 0.057 |
| critic, patches | 6.34 / 7.01 | 3.10 / 2.88 | 0.663 / 0.637 | 0.744 / 0.746 | 0.049 / 0.054 |
| random, patches | 6.77 / 7.02 | 3.25 / 3.00 | 0.683 / 0.659 | 0.735 / 0.737 | 0.052 / 0.057 |

Seeds 0 / 100; real link share 0.683, lone px 0.055. The critic's patch arm led random by 0.43 DINO on seed 0 and
0.01 on seed 100. Against deploy it is 0.10 better on both seeds, but random redraws on the same seeds move -0.20 to
+0.47 from deploy, so a paired effect below about 0.4 DINO (6% of the FD) is not ruled out and not shown. No arm moves
link share. Critic-guided redraw is dropped, and so is option 3 (training A against this critic): it has nothing
local to teach.

**What this leaves.** A's over-joining is not a few bad links a picker can find; it is spread through the layout.
Part 7's lesson rules out the drawn-context trainer as built (`links_mdm7.py`): real targets behind A's own context
disagree with it, and the old pixel model learned to distrust its context and doubled its lone pixels. The next steps
are the LR cooldown from w540.pt, then, if link share stays above about 0.72, a drawn-context version whose targets
agree with its input: A learns the real value of every link, its own drawn ones included, and revises them at deploy.

next: [Width, then revision in place](23-width-and-revision.md)
