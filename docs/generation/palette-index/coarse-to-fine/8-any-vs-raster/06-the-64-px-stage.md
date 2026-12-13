# The 64 px stage (2026-11-16, night)

previous: [The pixel model's fixes](05-pixel-model-fixes.md) · [index](../8-any-vs-raster.md)

## Why: a verdict took a day

At 256 px windows a recipe verdict cost about a day of the card, and the recipe is still unsettled: speckle,
guidance and the plan's weak hold on the pixels are all open. The owner's call is to settle the recipe on whole native
scenes of at most 64 px first. The architecture stays the same, with the image size as a setting, and the size goes
up only through gates: critic parity at 64 px, then a confirmation at 128 px, then 256 px windows of big scenes. Sprites
were ruled out because they have no layout, so a pass on them says little about scenes.

queue73 (PIXN 0, four guidance arms on one checkpoint) was stopped at step 100,150 before its first comparison. The
same comparison now runs at 64 px, where it is cheaper.

## What changed

- **Data.** `scratchpad/s64_data.py` takes live, gated, lossless scenes (`scene_p >= 0.5`) whose native size is 16-64
  px a side. Each is cut to a multiple of 4 px about its centre. 94,840 rows: 94,328 train (1% held out), a bench of 256
  (`scratchpad/scene64`) and a floor of 256 other reals for the critics, all in the l4d2 format.
- **Size settings**, defaulting to the 256 px run: `WIN` (g10e_flow's window), `CROP` (the critics' crop and L2's
  cells), `BENCH` (the bench directory, with the floor beside it). A scene smaller than the crop stays whole.
- **The plan stays 16 x 16.** DINO reads the window NEAREST-upscaled to 256, so each plan code covers one 4 px block
  at 64 px and 4 x 4 blocks at 256 px. The codebook is refit on the small scenes (`plan_k1024_s64.npy`, all 1024 codes
  used).
- **queue74**: queue73's recipe from scratch, batch 128 with activation checkpointing. Without checkpointing it ran
  out of memory even at batch 64. It runs at 1.3 s a step, about 100 scenes/s, one pass over the set in 16 min, with
  the card at 86-100%. A mini eval every 30 min of train time draws 64 per arm (cfg:pcfg 1:1, 3:1, 1:2, 3:2); a full
  eval at cfg 1 runs every hour.

## Expectations

- Within 2 h, CE falls below 0.5 and the drawn plans reach at least 15 codes an image. If they don't, the plan or the
  size plumbing is broken, which I would check on the reals' plans before anything else.
- The pixel-guided arms (cfg 3) win on caption hit and struct_auc. The plan-guided arms (pcfg 2) lose on codes per
  image but gain caption cos.
- At 64 px the critics are given a whole scene. If struct_auc stays at or above 0.95 after a day while CE has
  flattened, the recipe falls short at any size, and the next steps are the condition's weak hold (the plan explains
  0.2% of the CE) and exposure bias, not more steps.

## The first two hours (queue74)

| eval (drawn plans, EMA) | train min | held-out CE | plan share | stat_gap | dino_fd32 | struct_auc | named_auc | clip_fd32 | noun_f1 (shuffled) |
|---|---|---|---|---|---|---|---|---|---|
| full, cfg 1 | 70 | 0.749 | | 5.75 | 51.2 | 0.995 | 0.998 | 24.5 | 0.063 (0.058) |
| full, cfg 1 | 131 | 0.573 | 2.3% | **1.84** | **27.2** | **0.931** | **0.876** | **11.4** | **0.189** (0.133) |

- CE (raw 0.563) has not reached 0.5 yet but falls steadily. Drawn plans use 27 codes an image (real 31), so the
  plan plumbing works.
- **Guidance.** At 101 train-min, cfg 3 beat cfg 1 on every critic (mini stat_gap 3.33 against 3.77, clip_fd32 17.3
  against 19.8, cap_r1 0.047 against 0.031). Plan guidance 2 raised the share of plan cells equal to the real plan
  (6.6% against 5.5%) but overshot the plans' coherence (25 codes against 28, real 31; neighbours with the same code
  0.60 against 0.57, real 0.49), and did nothing for the pixels.
- **The pixel model barely reads its plan.** The plan explains 2.2-2.4% of the held-out CE, the caption 0.06-0.09%
  directly. At 131 min the oracle arm (the bench reals' own plans) scores as the drawn one (clip_fd32 11.5 against
  11.4). On a 4x sheet, colour and the broad layout follow the scene (sky bands, a pink canopy over trunks, a figure
  on a cyan sky), objects are not formed yet, and the real plan helps only now and then (the bird's colour regions,
  the witch's red figure). Speckle grew: lone1 0.19 (real 0.055), tolerated until the closing pass.
- **The prior is not the bottleneck.** Its caption and nouns explain 4.0% of its CE (2.6% at 101 min), and its code
  distribution is at 0.14 bits from the reals' (0.29 at 101 min; real against real 0.056).

## queue75: the whole plan in every layer (2026-11-17)

Through the positions alone a raster block sees only the plan codes up to its own, because attention is causal, so the
top rows are drawn blind to what the plan puts below. `PLANX=1` adds a cross-attention to all 256 plan tokens after
every trunk layer (7.2M parameters, their own optimiser). Its output projection starts at zero, and a CPU check on
queue74's checkpoint gave bit-identical loss and guided draws with the path present, so the resume loses nothing.

queue75 resumes queue74 with it, the full eval every 2 h at cfg 3 (evals under 10% of the card), and minis over cfg
1, 3, 5, 8 and 3 with plan guidance 1.5. Batch 128 ran out of memory with the new path, so it trains 2 x 64
accumulated (HEAD_N halved, the same 4096 head blocks a step): 1.32 s a step against 1.25, 8.6 GB.

Expected, at the 4 h full eval: if the path works, the plan's share of CE climbs to 3-5% (about 2.8% on the old
trend) and the oracle arm pulls ahead of the drawn one by a point of clip_fd32 or more. Then the prior is the limit
(more prior training, plan guidance). If the share stays on the old trend, the plan is not blocked by what a block can
see; the next step is to read the layout on draws rather than on the loss. Overall scores improve either way and are
not credited to the change.

## A possible caption bottleneck (noted 2026-11-17, not acted on)

The pixel model reads its caption directly, not only through the plan: the pooled SigLIP2 vector and the nouns as a
per-sample bias, and one SigLIP2 vector per caption part (title, description, ...) in every layer's cross-attention.
No word-level tokens reach it, so a caption like "a clock above an hourglass between two pillars" arrives as about five
pooled vectors. At 163 train-min the draws get scene type and palette but rarely the named subject. If caption
following stalls while the plan route works, word-level text tokens in the cross-attention are the lever to try.
Before that, read the caption's share of CE with the plan dropped too (the logged share keeps the real plan, so it
counts only what the caption adds beyond it): clearly above 0.09% means the path works and the subject has to come
through the plan; near zero means the caption path itself is weak.

## queue75's minis: the guidance optimum falls with training

64 draws an arm, EMA, drawn plan. AUCs carry about ±0.05 at this n.

| train-min | cfg:pcfg | stat_gap | struct_auc | named_auc | clip_fd32 | dino_fd32 |
|---|---|---|---|---|---|---|
| 163 | 1:1 | 0.233 | 0.719 | 0.753 | 7.16 | 18.4 |
| 163 | 3:1 | 0.379 | 0.698 | 0.734 | 7.30 | 18.5 |
| 163 | 3:1.5 | 0.325 | 0.665 | 0.696 | 7.50 | 21.1 |
| 193 | 1:1 | 0.263 | 0.643 | 0.717 | 7.08 | 16.1 |
| 193 | 3:1 | 0.474 | 0.715 | 0.754 | 7.43 | 19.0 |
| 193 | 5:1 | 0.792 | 0.768 | 0.799 | 7.68 | 20.8 |
| 193 | 8:1 | 1.404 | 0.824 | 0.853 | 9.11 | 23.5 |
| 193 | 3:1.5 | 0.633 | 0.746 | 0.751 | 7.19 | 18.5 |

cfg 3 won at 101 min, tied at 163 and lost to cfg 1 on every critic at 193; 5 and 8 lose further. pcfg 1.5's
lead at 163 min was noise. The plan's share of held-out CE moved 2.52% to 2.59%, on the old trend so far (the EMA
lags PLANX by about 44 train-min). queue76 resumes after the 4 h full eval with a grid of 1:1, 1.5:1, 2:1 and 1:1.5,
the full eval at cfg 1, and the caption's share with the plan dropped too.

Qualitatively (163 min against the 2 h sheet), the speckle that covered whole tiles became flat regions with clean
outlines, without a PIXN pass. Layouts and palettes match the reals: a white figure on a blue mound for the
penguin, a pink canopy on dark trunks for the cherry tree, a moon over a horizon band. The captioned subject is
still rarely formed (no clock, bird, round pink character or astronaut).

## The 4 h full eval: PLANX did not make the plan the lever

All 256 bench scenes at cfg 3, EMA, step 11700 (252.6 train-min). The 2 h column drew at cfg 1, so guidance
confounds part of the gain; the minis above say cfg 3 costs stat_gap and struct_auc at this stage, not wins them.

| | 2 h drawn | 4 h drawn | 4 h oracle plan |
|---|---|---|---|
| stat_gap | 1.84 | 0.395 | 0.672 |
| struct_auc | 0.931 | 0.674 | 0.689 |
| named_auc | 0.876 | 0.716 | 0.713 |
| dino_fd32 | 27.2 | 14.2 | 16.2 |
| clip_fd32 | 11.44 | 5.23 | 5.20 |
| noun_f1 (shuffled) | 0.189 (0.133) | 0.294 (0.175) | 0.229 (0.177) |
| lone1 (real 0.055) | 0.189 | 0.084 | 0.094 |

The plan's share of held-out CE reached 2.74% EMA and 2.94% raw, a little above the old trend and short of the 3-5%
expected if PLANX mattered. Drawn plans still score as well as the real ones, so the prior is not the limit, even
though its plans stay too simple (26.4 codes against 31.4) and too blocky (0.603 equal neighbours against 0.493)
and did not improve since 2 h. The pixel model is the bottleneck, and it is still improving fast: every critic
roughly halved its distance in two hours, and caption following (noun_f1 above shuffled) rose from +0.06 to +0.12.
Next: keep training (queue76), and look for what the pixel model lacks only when the critics stop falling.

The caption check's first reading (queue76, 282 train-min, EMA): with the plan dropped too, a shuffled caption costs
0.45% of held-out CE, against 0.11% with the real plan in. The caption path works, and the plan carries most of
what the caption says, so word-level caption tokens are not indicated yet.

queue76's first mini (282 train-min, 64 draws an arm, AUCs ±0.05):

| cfg:pcfg | stat_gap | struct_auc | named_auc | clip_fd32 | dino_fd32 |
|---|---|---|---|---|---|
| 1:1 | 0.233 | 0.689 | 0.658 | 6.10 | 14.4 |
| 1.5:1 | 0.331 | 0.666 | 0.638 | 6.16 | 15.3 |
| 2:1 | 0.241 | 0.707 | 0.661 | 6.06 | 16.5 |
| 1:1.5 | 0.302 | 0.581 | 0.600 | 6.53 | 17.2 |

Mild pixel guidance ties no guidance. Plan guidance alone gives the lowest critic AUCs, by about twice the noise on
struct_auc, at a cost in both feature distances; whether that holds is the next minis' question.

At 312 train-min all four arms tie within noise (struct_auc 0.65-0.71, named_auc 0.63-0.65, stat_gap 0.20-0.25);
pcfg 1.5's lead at 282 min did not hold, as at 163. Guidance buys nothing measurable at this stage, so the run draws
at cfg 1 pcfg 1. The critics' AUCs have sat at 0.64-0.71 struct and 0.65-0.72 named across four minis (193-312 min)
while the feature distances kept falling; the 6 h full eval (256 draws) decides whether structure has stalled.

At 342 train-min unguided draws match the reals' speckle (lone1 0.050 against 0.051, lone4 0.086 against 0.089) with
no PIXN pass, so the closing read-noise pass is not needed at 64 px. Mild pixel guidance edges ahead on structure:
cfg 2 drew struct_auc 0.584 and dino_fd32 12.7 against cfg 1's 0.698 and 14.7, and cfg 1.5 drew 0.621, while pcfg
1.5 (0.647) did not. cfg 2 also led struct_auc at 312 min (0.654 against 0.708), so the optimum may be climbing
back above 1 as the pixels clean up; the full eval needs a cfg 2 arm to settle it at n=256.

## The 6 h full eval: still improving, speckle at parity

All 256 bench scenes, EMA, 375 train-min, cfg 1 (the 4 h column drew at cfg 3).

| | 4 h drawn | 6 h drawn | 6 h oracle plan |
|---|---|---|---|
| stat_gap | 0.395 | 0.224 | 0.200 |
| struct_auc | 0.674 | 0.635 | 0.630 |
| named_auc | 0.716 | 0.638 | 0.628 |
| dino_fd32 | 14.2 | 11.3 | 11.5 |
| clip_fd32 | 5.23 | 4.53 | 4.05 |
| cap_r1 | 0.039 | 0.043 | 0.082 |
| noun_f1 (shuffled) | 0.294 (0.175) | 0.289 (0.171) | 0.193 (0.163) |
| lone1 (real 0.055) | 0.084 | 0.045 | 0.053 |

Structure did not stall: struct_auc fell 0.674 to 0.635 and named_auc 0.716 to 0.638 at n=256. The plan explains
3.29% of held-out CE (EMA), the caption 0.16% with the plan and 0.51% without it. The oracle plan now buys something
on the caption side (clip_fd32 4.05 against 4.53, cap_r1 0.082 against 0.043), the first gap between oracle and
drawn, while the prior's plans have not improved since 2 h (27.2 codes against 31.4). If that gap grows, the prior
is next. queue77 resumes with cfg 1 and 2 at 128 draws each.

queue77's first mini (405 train-min, 128 draws an arm, AUCs ±0.035): cfg 1 drew struct_auc 0.667, named_auc 0.660,
stat_gap 0.304, clip_fd32 5.19; cfg 2 drew 0.704, 0.665, 0.256, 5.22. cfg 2's structure lead at 312 and 342 min did
not hold. Guidance has tied no guidance in three of the last four minis, so the run stays at cfg 1 pcfg 1, and
guidance is re-swept only on a much stronger checkpoint or at the 128 px gate.

At 465 train-min (cfg 1, 128 draws) the feature distances reached their best yet (dino_fd32 11.24, clip_fd32 4.44)
while struct_auc (0.685) and named_auc (0.670) held their band. On the first 32 bench scenes against their reals,
scene type, palette and horizon match in most: the penguin on a blue mound under a purple sky, the cherry tree, the
bluebird on a branch, the longship on blue water and the floating island are recognisable. Characters and small
objects are not (no astronaut, clock, potion, snake on a couch, round pink character), and a few full-frame scenes
dissolve into horizontal streaks of the right palette (the house on stilts, the crescent moon) or into blocky mush
(the cartoon pair on grass): raster drift that the critics' structure AUC plausibly keys on.

## The 8 h eval and the prior's sampler

The full eval at 497 train-min (256 scenes, cfg 1, AUCs about ±0.025) found the prior's draws flat since 375 min while
the oracle's kept improving, so the gap opened on the plan side:

| arm | struct_auc | named_auc | stat_gap | dino_fd32 | clip_fd32 |
|---|---|---|---|---|---|
| prior's plans, 375 min | 0.635 | 0.638 | 0.224 | 11.27 | 4.53 |
| prior's plans, 497 min | 0.651 | 0.628 | 0.196 | 11.57 | 4.54 |
| real plans, 375 min | 0.630 | 0.628 | 0.200 | 11.48 | 4.05 |
| real plans, 497 min | 0.628 | 0.602 | 0.168 | 10.96 | 3.88 |

The prior's held-out loss kept falling (1.42 at 130 min, 1.13 at 470) while its plans' statistics stood still from
about 150 min (neighbours with the same code 0.60 against the reals' 0.49, 27 codes an image against 31), which points
at the sampler, not the training. A sweep of 16 samplers on the 497-min prior (512 held-out plans, 15 s an arm on
the card; `scratchpad/psweep.py`, hooked into a copy of `l4_ar.py` after its setup) read each against the held-out
reals: code JS (real-vs-real floor 0.131), neighbours (real 0.503), codes an image (real 31.0), each draw's histogram
overlap with its own scene's real plan ("own", a shuffled real 0.028), and a small CNN critic's 5-fold
AUC (real vs real 0.504; below about 0.53 it cannot rank arms).

| sampler (12 steps unless named) | JS | neighbours | codes | own | critic AUC |
|---|---|---|---|---|---|
| MaskGIT confidence, Gumbel 4.5, cosine (as run) | 0.159 | 0.623 | 24.2 | 0.302 | 0.556 |
| confidence, no Gumbel | 0.293 | 0.765 | 16.1 | 0.242 | 0.853 |
| confidence, Gumbel 9 | 0.143 | 0.569 | 27.9 | 0.300 | 0.520 |
| confidence, temperature 1.15 | 0.153 | 0.576 | 27.9 | 0.296 | 0.533 |
| confidence, linear schedule | 0.135 | 0.554 | 29.3 | 0.332 | 0.514 |
| random first 25% of steps, then confidence | 0.148 | 0.595 | 26.3 | 0.287 | 0.539 |
| random first 50% of steps, then confidence | 0.139 | 0.543 | 30.7 | 0.288 | 0.476 |
| random order, 12 / 48 steps | 0.129 / 0.139 | 0.451 / 0.485 | 37.6 / 35.1 | 0.293 / 0.271 | 0.470 / 0.455 |
| Halton order, 12 / 48 steps | 0.118 / 0.118 | 0.460 / 0.483 | 37.0 / 35.3 | 0.308 / 0.290 | 0.488 / 0.498 |
| entropy order, Gumbel 4.5 / none | 0.127 / 0.148 | 0.460 / 0.481 | 36.9 / 34.8 | 0.292 / 0.273 | 0.486 / 0.563 |
| margin order, Gumbel 4.5 | 0.127 | 0.457 | 37.3 | 0.292 | 0.508 |
| as run, then 4 rounds re-masking 20% | 0.158 | 0.605 | 25.5 | 0.304 | 0.537 |
| Halton, then 4 rounds re-masking 20% | 0.122 | 0.474 | 36.3 | 0.309 | 0.492 |

Confidence order makes plans too smooth and every order blind to the drawn token's probability makes them slightly
too rough, so the reals lie between. The linear schedule commits more cells while the Gumbel noise is still high and
lands closest with the best fidelity; refinement rounds keep the bias of the sampler they refine with. Whether a
plan nearer the reals buys pixels is queue79's question: its mini eval draws with the run's sampler, linear at Gumbel
4.5 and linear at 8.

It does not. Two mini evals (528 and 558 train-min, 128 draws each, averaged; AUC noise about ±0.025):

| Prior sampler | struct_auc | named_auc | stat_gap | dino_fd32 | clip_fd32 |
|---|---|---|---|---|---|
| confidence, cosine, Gumbel 4.5 (as run) | 0.693 | 0.675 | 0.307 | 12.1 | 4.81 |
| confidence, linear, Gumbel 4.5 | 0.680 | 0.658 | 0.241 | 13.4 | 5.02 |
| confidence, linear, Gumbel 8 | 0.695 | 0.658 | 0.229 | 12.9 | 4.68 |

Every AUC ties. The linear arms buy a lower stat_gap and the cosine one a lower dino_fd32, both in each eval. With
the full eval's oracle arm (real plans) only about 0.02 struct_auc ahead of the prior's, the plan is not the lever:
the pixel model is, and between the 6 h and 8 h evals its struct_auc stood still (0.630, 0.628) while stat_gap and
the feature distances kept falling. queue80 draws plans at linear 4.5, the sampler closest to the real plan
statistics, with a one-arm mini eval; the next step is to find what the structure critic still sees in oracle draws.

## What the critics see

The eval's critics understated the gap. 512 recent draws (eval sheets from 17150 steps on) against 512 reals, folds
split by scene so that no draw's scene sits in the training folds:

| Critic | AUC, all draws | AUC, real-plan draws | Real vs real |
|---|---|---|---|
| linear probe on DINOv3 CLS + mean patch | 0.988 | 0.984 | 0.529 |
| linear probe on CLIP B/32 image features | 0.969 | 0.962 | 0.526 |
| structure stats (the eval's struct_auc) | 0.646 | 0.572 | |
| small pixel CNN, 32 px crops | 0.498 | 0.487 | |

The pixel CNN scored 0.78 with random folds and 0.50 split by scene: it had learned which scenes were drawn, not a
pixel tell, so at this data size it is no critic. The structure critic's most fake draws are speckled, fragmented
textures (more 2-3 px shapes, fewer colour edges and outlines than the reals), and its most real ones are one simple
sky-and-animal scene. Its best-scored reals are as often flagged as draws: it reads busyness, not drawing.

The DINO probe's view matches the eye. Under each real, its own draw from the real plan keeps the palette and layout
and loses the objects: the bird, penguin, astronaut and sunflower melt into blobs, outlines break, fine texture (a
forest path, a fence) turns to mush, and some draws smear along rows. The draws it scores most real are simple
scenes (a hill under sky, a few shapes in space), and it separates every size and busyness tercile at 0.97 or more.

Per eval sheet (32 draws against the 512 reals, scene-grouped), the DINO probe fell from 1.000 at 500-4900 steps to
about 0.97 by 11700 and has stood there since (0.94-0.98 at 17150-25400; real-plan sheets 0.94). The pixel model
stopped learning objects about 6 h ago, while struct_auc and the FDs kept improving. From queue80 every eval prints
`clip_probe` and `dino_probe` (5-fold probes against the 256 bench reals, about 10 s); these, not the FDs, are the
yardstick for the next pixel-side change.
