# What the pixel head sees (2026-11-18)

previous: [Not the data, not the plan: exposure bias](07-exposure-bias.md) · [index](../8-any-vs-raster.md)

## queue100-102: professor forcing finds nothing to correct

A critic on the trunk's last states told the EMA's own free-running draws (T 1, real plan, a 128-window cache
redrawn every 900 train-s) from the same windows teacher forced, and the trunk got a fool loss at weight 0.1
(Lamb 2016, [1610.09038](https://arxiv.org/abs/1610.09038)).
- Per position (queue100) and per window (queue101), the critic sat at chance (0.48-0.53), and fool/rest gradient
  norm was 0.003-0.05 with cosine about -0.01. It cost 5% a step and 10.7 GB.
- queue102's readouts showed the cache was not broken: 59% of own pixels differ from the real window's. Own states sat
  31-34 from their real twin, against 68-93 between two scenes.
- **On training windows, own draws are hardly flatter**: 0.196 colour changes a row step against the reals' 0.201.
  On held-out windows (the prefix pickles at 61,900), whole draws read 0.225 against 0.260, 13% flatter.
- queue101's mini (CE 0.4831, dino_fd32 11.03, struct 0.686, probes 0.941/0.982) sits in the baseline's band.
- So the drift is concentrated in busy scenes, and the trunk's summary is not where the critic can find it.

## A: the head reads the whole drawn blocks around it (queue103)

The head drew each block against a one-pixel border (`nbrs`: 4 above, 4 left, the corner). The rest came only through
the trunk, which packs a block's 16 pixels into one vector. It could not see where an edge heads, and the up-right
block, drawn a whole row before, never reached it raw. Held-out edge-pixel CE by place in the block (queue99, EMA):
top-left 1.098, centre 1.043, bottom-right 1.189, bottom/right edge 1.137. The trunk gives all 16 pixels the same
state, so the spread is the head's view, and real art does not know where the 4x4 grid falls. MEGABYTE saw the
same climb inside a patch and added cross-patch attention ([2305.07185](https://arxiv.org/abs/2305.07185)), and
Image Transformer reads a memory block reaching up, left and right ([1802.05751](https://arxiv.org/pdf/1802.05751)).

**Built** (`WIDE=1`): `nbrw` hands the head the up-left, up, up-right and left blocks whole, 64 pixels. Each head
layer is followed by a cross-attention to them (position embeddings, 4 heads). The output projections start at zero,
so the resumed net draws as before, and there is its own optimiser. That adds 808k parameters. The CPU check passes:
argmax draws equal teacher forcing at cfg 1 and 3 with the projections non-zero.

**queue103** resumes from queue102's last save, kept as `s64r9W/start.pt` so a baseline arm can branch from the
same point. Professor forcing is off. At 64 x 2 it ran out of the card's memory twice, the second time with each head
layer checkpointed with its cross-attention, so it runs 32 x 4 with 1024 head blocks a micro-batch. That is the same
step, and held-out CE still reads 2048 blocks (`HEAD_NE`). It uses 9.6 GB and 6.2 train-min per 200 steps, against
5.3 before. From step 67,500 (queue104b) the head runs in 4 chunks on detached inputs, each backwarded at once, and
the trunk gets their input gradients through a surrogate term (`HSPLIT`): the same gradient, no head recompute, 64 x 2
again at 10.6 GB and about 5.2 train-min per 200 steps. Two chunks ran out of memory.
- **Expect:** the bottom-right edge CE falls toward the top-left one at the first full eval (2 h). Then the held-out
  draws keep more colour changes down the raster (0.87 of the reals' now) without lone1 rising, and dino_fd32,
  struct_auc and the probes fall.
- **If the CE spread closes and the draws stay flat:** context was not the cause. Next is the fine-plan oracle below.
- **If neither moves:** the head does not use the view. Check its attention weights before anything else.
- **If draws gain changes and lone1 rises:** it copies its own speckle (rule 22). Corrupt the wide pixels too.
- **If the draws get flatter while CE falls:** it copies flat neighbours. See
  [the copy bind](#the-copy-bind-and-its-exits-owner-2026-11-18).

**Result: dropped at step ~70,000, 2 train-h after the start.** The held-out edge CE spread did not close (top-left
1.087, bottom-right 1.188: 0.101 against queue102's 0.091), so the spread is not the head's view. Held-out CE moved
0.4831 to 0.4810. The three minis (n 128) drifted the way a head copying flat neighbours would:

| mini | lone1 (reals 0.0535) | struct_auc | dino_fd32 | clip_fd32 | probes clip / dino | stat_gap |
|---|---|---|---|---|---|---|
| queue102 | 0.0385 | 0.686 | 11.03 | 4.67 | 0.941 / 0.982 | 0.406 |
| A, +25 min | 0.0393 | 0.667 | 11.52 | 4.68 | 0.969 / 0.976 | |
| A, +1 h | 0.0337 | 0.707 | 12.45 | 5.08 | 0.957 / 0.988 | 0.446 |
| A, +1.5 h | 0.0318 | 0.736 | 11.49 | 4.77 | 0.970 / 0.986 | 0.670 |

The whole draws' colour changes along rows (32 windows) read 0.82-0.85 of the reals' against queue102's 0.86 and
1.01, inside the 32-window noise. The FDs are inside the minis' noise, lone1 and struct moved every time. Stopped
before the full eval: the low-noise test had answered, and the drift ran against the aim. queue105 resumes
`start.pt` without it.

## Other drawing orders

Owner, 2026-11-18: is raster the principled order? The evidence says it ties or wins on quality.
- ANY lost on FD32 and struct at every T
  ([03](03-t-0-9-closes-the-curve-and-l4-conditions-on-the-crop-s-nouns-20-30.md)).
- RandAR ([2503.10568](https://arxiv.org/pdf/2503.10568)) ties raster. RAR
  ([2411.00776](https://arxiv.org/abs/2411.00776))
  trains on permutations but keeps raster to draw.
- NAR ([2503.10696](https://arxiv.org/abs/2503.10696)) and PAR ([2412.15119](https://arxiv.org/html/2412.15119v1)) buy
  speed at about equal quality.
- A checkerboard's first half is drawn without its neighbours, which costs about 4% likelihood in compression
  ([2103.15306](https://arxiv.org/pdf/2103.15306)), and is speckle for 1 px lines (rule 11).

The plan is drawn first, so raster plus plan is already layout first, then local detail. Kept for later: regions in
[07](07-exposure-bias.md#ideas-kept-for-later-ranked-2026-11-17).

## Kept for later: a finer plan (owner, 2026-11-18)

The plan is one DINO code per 4x4 block, and the trunk already reads all of it through PLANX, undrawn blocks too. Real
plans at this scale do not stop the drift, and they led drawn ones by only about 0.02 struct_auc. A plan never
drifts, so a finer one could anchor detail the pixels lose.
1. **The oracle first.** A real 32x32 plan (one code per 2x2, DINO at 2x input or cached codes) through a zero-init
   input, about 2 h of card from A's save, drawn with real fine plans. **Kill gate:** if real fine plans do not bring
   back the colour changes and drop the probes, stop, and build no fine prior.
2. **Then a fine prior** that draws the 32x32 codes given the 16x16 plan. It must pass its own oracle gap. The risk:
   at 2x2 a code is close to the image, so the hard part moves into the prior, and our 4 -> 16 -> 64 px chain lost
   variety at every stage.
3. **The cheap combination:** the head itself reads its own block's four fine codes (beside `nbrw`), not only through
   the trunk.

Order: after A's first full eval. If A shrinks the drift, the oracle says whether a future anchor adds more.

**Built** (`FPLAN=1`, queue106 from `start.pt`). Each block's four 2x2 cells get the plan
codebook's nearest code to DINO's features at 2x input (512 px, 1024 patches), as D/4 embeddings concatenated in TL
TR BL BR order and a zero-init map into the trunk's input beside the coarse code. Dropped (PK) for 20% of windows,
so the prior's arm, which has no fine plan, draws in a trained state. The oracle and prefix arms draw with the reals'
fine plans, and held-out CE reads none. Full evals every 100 train-min, no minis. The CPU check passes: zero-init
leaves the logits equal, and with the map non-zero they change and argmax draws equal teacher forcing.
- **Expect:** at the 2 h eval the oracle arm's dino_probe falls well under queue107's CHB 0 entry, struct with it,
  and the whole draws' bottom half keeps 0.95-1.0 of the reals' row changes against queue102's 0.77.
- **If so:** build the fine prior (step 2), or first try the head reading the fine codes (step 3) if the trunk
  route leaves a gap. **If not:** a plan does not anchor detail at any scale; next is the per-pixel critic (exit 2).

**Result: failed the kill gate at the 100-min eval (step 70,400).** Against queue98's oracle arm (coarse real plan
only), the fine real plan moved dino_fd32 10.16 to 9.00, clip_fd32 3.81 to 3.39 and struct 0.699 to 0.671, all
inside the band T and seeds move them (rule 14), while the probes stayed saturated (clip 0.959 to 0.934, dino 0.981
to 0.977). On the same bench, `start.pt`'s oracle arm without a fine plan (queue107's CHB 0) read 9.07, 3.31,
struct 0.622 and probes 0.930 / 0.973: the fine plan bought nothing at all. The 20% dropped arm (prior plan, no fine
plan) read 10.32, 4.22, 0.685, 0.969 / 0.988, which is the
baseline band. Colour changes did not come back: below the real top half, the draws kept 0.90, 0.85, 0.85 and 0.70
of the reals' changes by 8-row band, against queue102's 0.96, 0.96, 0.95 and 0.76. The whole draws kept 0.69-0.89.
lone1 was 0.0465 (reals 0.0550). A code for every 2x2 cell tells the head where regions change, and it still draws
flat, so the flatness is the head's own choice of each pixel, not a missing layout. The caveat: the zero-init map
had trained for 100 min. No fine prior gets built, and exit 2, the per-pixel critic, is next after the CHB grid.

## The copy bind and its exits (owner, 2026-11-18)

A's quick evals (CE 0.4810, lone1 0.0337, dino_fd32 12.4, struct 0.707, against 0.4831, 0.0385, 11.0, 0.686) hint
that a wider view lets the head copy flat neighbours. Teacher forced, they are real and copying is right as often as
in real art. Drawn, they are its own, and "carry on the flat beside me" compounds into flat draws. The more it sees,
the surer it is on real context, so the gap grows with the view. Not yet shown: the full eval's colour changes down
the raster decide it. The exits, in the order they go into training:
1. **A finer plan** (above, next). Where things change is committed by a prior that never reads drawn pixels, so the
   head may copy freely and stop where the plan says. The only exit that removes the bind rather than trading inside
   it. Starts after A's full eval, whatever it reads.
2. **A per-pixel critic on its verdicts, not its gradient.** Pixels are sampled indices, so no gradient reaches the
   logits except through a biased straight-through or a noisy REINFORCE over 4096 draws. A critic's input gradient
   points at the nearest crossing, not the data (rule 16), and between near-disjoint supports it saturates (Arjovsky
   and Bottou 2017, [1701.04862](https://arxiv.org/abs/1701.04862)). Instead train a critic on drawn prefixes that
   scores each candidate next pixel, draw from p'(x | prefix) ~ p(x | prefix) exp(r), exact when r is the log ratio
   (FUDGE, [2104.05218](https://arxiv.org/abs/2104.05218)), then distil it into the head (KL-regularised RL with r as
   reward). Best-of-16, a verdict, is our one critic win (rule 17). Untried on this model: rules 16-19 were on the
   flow student, and professor forcing judged trunk states. Starts if the fine-plan oracle fails its kill gate, or
   if a fine prior cannot close the oracle gap. Risk: draw time per candidate, and r must be good where p is unsure.
3. **Revisable commits**: after the raster pass, redraw edge pixels one at a time given all neighbours, below and
   right too. Costs draw time; one at a time, never in parallel (rule 11). After 2, if the draws still drift.

Cheap draw-only test, before 1: a penalty on the left pixel's colour (CHB) was swept at T 1 in queue99
([07](07-exposure-bias.md#queue98-99-the-flatness-is-a-loop-and-pushing-on-it-adds-noise)). 0.25 already overshot
the reals' row changes by 23-64% and doubled lone1, and no setting moved an FD, because the missing changes are
shapes' edges and the push was everywhere. Untried: below 0.25, and only where the plan says regions meet (`CHBG`,
CHB only in blocks whose code differs from the left or upper one's). queue107 runs `DRAW_GRID`
1:0, 1:0.1, 1:0.25:g, 1:0.5:g, 1:1:g on `start.pt`, one full eval each, no training, after the oracle's gate eval
(queue105 skipped it: its out dir held an old run's `last.pt`). **Expect:** gated keeps lone1
near the reals' while the whole rows reach 0.95-1.05 of theirs. It may not select: half the reals' neighbouring cells
already differ in code (0.493 same). **If** an FD and struct fall, keep it in the recipe and still run 1; **if** lone1
climbs first again, drop draw-time pushes for good.

**Result (queue107): every push lost.** On the oracle arm, lone1 rose from 0.0442 to 0.0636 at 0.1 and 0.0828 at
gated 0.25, and to 0.27 at gated 1 (reals 0.0550). dino_fd32 rose with it, 9.07, 9.38, 9.87, 11.65 and 15.03, and
struct read 0.622, 0.649, 0.646, 0.798 and 0.941. The prior arm followed. Gating on the plan did not keep the
changes at edges. Draw-time pushes are dropped for good.

## The flatness is the whole probe gap (`probes/palette/flat_probe.py`)

The draws' own probes and their row changes agree, so: is the flatness alone enough to explain the probes? A share
of the real held-out windows' row colour changes was deleted, each one by carrying the left run on to the next real
change, and the probes compared those windows with the untouched reals. They are the 128 windows of queue107's CHB 0,
with folds split by scene.

| windows | row changes of the reals' | clip_probe | dino_probe |
|---|---|---|---|
| own whole draws | 0.843 | 0.908 | 0.966 |
| reals, 2% deleted | 0.974 | 0.594 | 0.690 |
| reals, 5% deleted | 0.934 | 0.731 | 0.844 |
| reals, 15% deleted | 0.804 | 0.912 | 0.972 |
| reals, 30% deleted | 0.635 | 0.987 | 0.997 |

Reals flattened as much as the draws are read just as the draws are, and the probes still split them at a 2.6%
shortfall. So the flatness is enough to explain the probe gap: to pass, the draws need the reals' row changes to
within about 2%, with lone1 kept. The row deletions draw streaks, not the model's own flat fills, so this bounds how
sensitive the probes are rather than proving the flatness is all they read.

Not an exit: corrupting what the head reads. Uniform read noise (`PIXN`, [05](05-pixel-model-fixes.md)) teaches it
not to carry odd pixels on, which flattens (0.06 gave flat fills, and it is 0 since the 64 px stage). Its own
guesses with real targets (rule 26) teach it that its context lies. Both cure speckle, not flatness, so they come
back only if lone1 climbs past the reals' 0.0535.

## The head is calibrated; its own context is not (queues 108-110, `CALIB`)

Under teacher forcing the head expects as many colour changes as the reals have: expected over real changes read
0.999 on held-out windows and 1.001 on train windows, with every 8-row band between 0.99 and 1.02. Its own whole
draws on the real plan have 0.843 of the reals' row changes on held-out windows and 0.853 on train windows, flat
from the first band (0.870), and the head read on its own draws expects 0.991 of the changes they have, so the
sampler draws what the head says. It is neither memorisation nor drift down the raster. It is exposure: each
pixel's choice is right for its context, but its context is its own, and the shortfall compounds within rows.

## Exit 2: a pixel critic (`probes/palette/pixel_critic.py`, queues 111-112)

A critic D(x before i, k) scores candidate colour k for pixel i, seeing only pixels drawn earlier in the head's
block order. It is trained to tell real windows' pixels from own whole draws' pixels (queue111 dumps 4096 train
and 416 held-out pairs on the real plan). Its logit is log p_data / p_model of the prefix with k, and the prefix's
share cancels across k, so drawing from p(k) exp(D(k)) normalised is the data's conditional at the optimum (FUDGE,
arXiv 2104.05218). A critic 128 wide and 6 deep reaches a held-out per-pixel BCE of 0.6911 (chance 0.6931) and a
window AUC of 0.598, where the window's change rate alone reads 0.563: a weak signal, but on held-out windows.

**Kill gate (queue112): it cures the flatness.** With the critic at CRITW 1, own whole draws on the real plan have
1.012 of the reals' row changes on held-out windows and 1.032 on train windows, level down the window; at CRITW 2
they overshoot to 1.288, rising to 1.56 in the last band.

**Full eval (queue113), against queue107's CHB 0.** Oracle arm, as stat_gap, named_auc, dino_fd32, clip_fd32,
struct_auc, clip_probe, dino_probe and lone1 (reals 0.0550):

| arm | stat_gap | named | dino_fd32 | clip_fd32 | struct | clip_probe | dino_probe | lone1 |
|---|---|---|---|---|---|---|---|---|
| no critic | 0.312 | 0.633 | 9.07 | 3.31 | 0.622 | 0.930 | 0.973 | 0.0442 |
| CRITW 1 | 0.230 | 0.601 | 9.31 | 3.27 | 0.570 | 0.928 | 0.981 | 0.0666 |
| CRITW 0.75 | 0.230 | 0.601 | 8.88 | 3.16 | 0.572 | 0.914 | 0.975 | 0.0620 |

The prior arm at 0.75 read 0.319, 0.629, 10.41, 3.92, 0.628, 0.960, 0.982 and 0.0508 (no critic 0.389, 0.676, 10.03,
4.12, 0.676, 0.973, 0.989, 0.0405). It is the first change to move the statistics and struct together without
breaking speckle, but the feature probes hardly move: the change rate now matches, and they still split the draws
at 0.91-0.98. So the flat-probe bound above was a bound, not the whole story. What is left is where the changes
fall, which a critic at a window AUC of 0.60 does not see. Round 2 (queue114) draws with the 0.75 tilt and trains a
second critic on those draws, whose logit adds to the first.

**Round 2 and what the probes read (`dump_probe.py`, `pixel_disc.py`).** The round-2 critic, trained on draws tilted
at 0.75, stays at chance (held-out BCE 0.6928, window AUC 0.53), so queue115 was stopped. On 2048 train pairs the
probes barely move with the tilt: clip_probe 0.958 and dino_probe 0.984 untilted, 0.952 and 0.981 tilted, with row
changes 0.852 and 0.968 of the reals'. Shuffling tiles the same way in a real and its draw leaves most of the tell:

| tiles shuffled | clip_probe | dino_probe |
|---|---|---|
| none | 0.952 | 0.981 |
| 16 px | 0.886 | 0.946 |
| 8 px | 0.811 | 0.897 |
| 4 px | 0.673 | 0.806 |

So the tell is local, within 8-16 px, where the pixel critic can see it but cannot learn it from 4096 pairs. No
single window statistic splits the tilted draws (each AUC at most 0.55); the largest gaps are dark pixels (0.87 of
the reals'), the lightness step at a colour change (0.93) and the main colour's share (1.06): outlines are weak.
A whole-window CNN trained from scratch is at chance even untilted (0.53), a failed instrument.

**A net outside the judges sees it too (`convnext_probe.py`, `select_probe.py`).** ImageNet ConvNeXt-T stage 1-3
features (pooled mean and std) split the draws at 0.833 untilted and 0.808 tilted, so most of the tell is generic
texture. Picking by it transfers weakly: splitting the tilted draws at the median of a cross-fitted ConvNeXt fake
score, the realer half reads clip_probe 0.929 and dino_probe 0.969, the faker half 0.967 and 0.989. Best-of-two
buys about 0.03 of a 0.45 gap, part of it scene difficulty, so a non-judge reranker is not the lever.

**Exit 3, one Gibbs sweep of an infill net (`infill.py`, queue117).** A dilated CNN (46 px view, 2.7 MB) learns
p(pixel | every other pixel) on the 16k real windows of s64r9D4 with 15% hidden: held-out CE 0.353, accuracy 0.881
after 30 min, still falling. One sweep at T 1 over each window's edge pixels, one pixel at a time, changes 11% of a
draw's pixels and 10% of a real's, in 36 min for 2048 windows. It makes things worse: on 1024 pairs the draws go
from clip_probe 0.946 / dino_probe 0.978 to 0.968 / 0.988, and the swept reals become separable from their
originals at 0.766 / 0.841. At edges the net's conditionals are its own, not the data's, and a sweep moves every
window toward them. The control (swept reals against reals) is the yardstick: a sweep is usable only if it stays
near 0.5 there. queue118 tries T 0.25 and 0.5 on 512 pairs, where only confident changes happen.
