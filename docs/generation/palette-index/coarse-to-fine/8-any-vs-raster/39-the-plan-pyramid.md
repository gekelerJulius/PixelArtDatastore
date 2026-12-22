# The plan pyramid: one3_pyr, its draws and its speed (2026-12-11)

previous: [one3's draws](38-one3-draws-and-its-start.md) · [index](../8-any-vs-raster.md)

one3_plan (part 38's next step) gave one3 a 16 x 16 plan of DINO codes. Before it ran, the owner asked for the plan as
a coarse-to-fine pyramid inside the same model, drawn before any pixel. That design replaced one3_plan, which never
ran: the earlier plan work (A's scene prior) had already shown that a plan helps.

## The design

- **Levels.** Codes at 1, 2, 4 and 8 cells a side over the 16 x 16 plan (`pad/gen/recipes/one3_pyr.toml`). A coarse
  cell's code is the level centre nearest the mean of its blocks' plan centres (`one3.pyramid`). It is CLEAR where
  no block has a code and OUT where every block is OUT. No DINO pass is needed, and the levels agree with the fine
  codes by construction. Checked on the card (`probes/palette/v3_pyramid.py --check`, at K 32-512): the derived code
  equals the code of the real pooled DINO features 67-77% of the time (cosine 0.79-0.86), and the stored fine codes
  match a fresh DINO pass 99.9%.
- **1024 codes at every level.** A token is one coherent choice however rich it is, and a rich parent leaves its
  children less to disagree on. Fit on all 10.6M rows:

| level | code | CLEAR | OUT | perplexity |
|---|---|---|---|---|
| 1 x 1 | 0.991 | 0.009 | 0.000 | 889 |
| 2 x 2 | 0.837 | 0.111 | 0.051 | 926 |
| 4 x 4 | 0.704 | 0.222 | 0.075 | 945 |
| 8 x 8 | 0.607 | 0.287 | 0.106 | 915 |
| 16 x 16 | 0.548 | 0.332 | 0.120 | 865 |

- **Phases (owner: no pixel before its plan).** A `phase_a` share of rows (0.4) hides every pixel and draws the plan
  levels on windows of a uniform clock, coarsest first. The rest are phase B: the pixels as in one3_s, with the plan
  and palette whole. A window's width sets its level's share of training; the draw gives each level its own steps.
- **The palette's two paths.** Palette first: the palette commits in phase A alongside the 4 x 4 to 16 x 16 levels.
  Joint: it stays hidden through phase A and is drawn with the pixels at t^pe, as one3_s does. Both are trained and
  the draw picks (`Draw.pjoint`).

## What the data says before training (CPU)

**Each level beyond its parent** (`v3_pyramid.py --info`, 300k rows, Miller-Madow corrected): bits a code, then given
its parent cell's code, then a whole image.

| level | H(code) | H(code \| parent) | bits an image |
|---|---|---|---|
| 1 x 1 | 9.82 | 9.82 | 10 |
| 2 x 2 | 9.06 | 4.29 | 17 |
| 4 x 4 | 8.08 | 3.48 | 56 |
| 8 x 8 | 7.28 | 2.56 | 164 |
| 16 x 16 | 6.72 | 1.70 | 434 |

A parent halves its children's uncertainty or more. The 16 x 16 plan holds 64% of the pyramid's bits.

**The palette from the plan** (`probes/palette/v3_pal_from_plan.py`, 2000 held queries against 200k references, 10
nearest). Each query's palette distance (symmetric chamfer, RGB / 255) is read against random references (0.292):

| neighbours by | distance | share closed |
|---|---|---|
| plan to 1 x 1 | 0.273 | 6.3% |
| plan to 2 x 2 | 0.266 | 8.9% |
| plan to 16 x 16 | 0.258 | 11.7% |
| image vector | 0.209 | 28.4% |

DINO codes are close to colour-blind. The palette's information is in the condition, not the plan. The owner's
reading: many palettes fit one plan and caption, so distance to the real palette understates how well a sampled
palette fits. The draws decide between the two paths.

**The coarse codes from the image vector** (`v3_pyramid.py --knn`, 2000 held rows, 50 neighbours): 1 x 1 reads 5.69
nats against a unigram of 6.82; 2 x 2 reads 5.26 against 6.26. The 1 x 1 code is learnable from the condition. This
is a loose bound: the add-0.5 smoothing over K + 2 classes puts about 513 pseudo-counts against the 50 neighbours, so
even 50 agreeing neighbours read about 2.4 nats. A fitted classifier reads far lower (below, "How well the condition
names the 1 x 1 code").

## The training signal

A simulation of `hide()` showed that 40% of the pixel loss came from phase A rows. There, every pixel is hidden under
a partial plan, a state the draw never predicts pixels from. `hide()` now returns, for pixels, palette and plan, the
rows whose loss counts: pixels in phase B only, no palette on phase A's joint path, the plan in phase A only.

With the plan this colour-blind, the joint path adds only the pixels' segmentation. Palette first also beat a tied
palette in one3_s (lone1 0.074 against 0.356, part 38) and in part 25's AR prior. So the joint path trains on 25% of
rows (`pal_joint` 0.25), and palette first gets 45% of the pixel rows. The 1 x 1 code is hidden in 3% of rows.

## The runs

one3_pyr ran from 14:50. The owner then stopped the 6 h schedule: a run goes open-ended at full LR, and the decay is
kept for the finish, once nothing improves. At 135 train-min it was forked as one3_pyr2 (`--init`), with more rows for
the coarse levels and the token-by-token sampler (below).

| train-min | run | DINO | CLIP | colour AUC | lone1 | cap DINO | plan_agree 1 / 2 / 4 / 8 | one3_s re-read DINO / CLIP |
|---|---|---|---|---|---|---|---|---|
| 30 | pyr | 69.8 | 31.7 | 0.88 | 0.031 | 70.0 | .01 / .03 / .05 / .07 | (old draw: 74.9 / 35.6) |
| 60 | pyr | 51.9 | 23.0 | 0.82 | 0.007 | 53.1 | .13 / .15 / .29 / .40 | 58.5 / 24.9 |
| 120 | pyr | 42.1 | 17.3 | 0.79 | 0.007 | 45.8 | .21 / .27 / .42 / .56 | 50.2 / 17.9 |
| 135 | pyr2 | 40.3 | 16.8 | 0.72 | 0.010 | 44.0 | .26 / .27 / .44 / .58 | |
| 180 | pyr2 | 38.0 | 15.4 | 0.69 | 0.009 | 38.7 | .26 / .31 / .49 / .60 | 51.7 / 17.6 |
| 240 | pyr2 | 37.9 | 14.7 | 0.74 | 0.010 | 37.1 | .28 / .33 / .49 / .61 | 56.7 / 16.4 |
| 300 | pyr2 | 33.8 | 13.6 | 0.73 | 0.011 | 35.5 | .21 / .31 / .49 / .62 | |
| 300 | pyr3 (fork eval, same weights) | 35.0 | 13.3 | | 0.010 | | | |
| 360 | pyr3 | 33.3 | 13.6 | 0.71 | 0.011 | 35.9 | .28 / .36 / .53 / .63 | |
| 420 | pyr3 | 35.8 | 12.8 | 0.70 | 0.012 | 38.0 | .22 / .35 / .52 / .63 | |
| 431 | pyr4 (fork eval, same weights) | 34.5 | 13.3 | 0.69 | 0.011 | 34.5 | .21 / .35 / .52 / .62 | |
| 480 | pyr4 | 34.7 | 13.2 | 0.71 | 0.011 | 33.0 | .30 / .40 / .57 / .65 | |
| 540 | pyr4 | 33.1 | 12.2 | 0.68 | 0.013 | 33.9 | .32 / .35 / .54 / .65 | |
| 600 | pyr4 | 36.7 | 13.6 | 0.70 | 0.012 | 36.4 | .31 / .40 / .55 / .65 | |
| 660 | pyr5 | 29.5 | 12.4 | 0.72 | 0.012 | 29.9 | .30 / .38 / .62 / .72 | |
| 720 | pyr5 | 31.3 | 12.1 | 0.70 | 0.013 | 32.8 | .24 / .36 / .59 / .70 | |
| 780 | pyr5 | 30.6 | 11.6 | 0.67 | 0.012 | 32.3 | .26 / .36 / .56 / .67 | |
| 840 | pyr5 | 32.0 | 11.7 | 0.70 | 0.012 | 34.9 | .23 / .33 / .56 / .67 | |
| 900 | pyr5 | 34.0 | 11.9 | 0.68 | 0.016 | 35.1 | .21 / .31 / .54 / .66 | |

The sheets (`scratchpad/one3_pyr*/sheet_*.png`, set beside one3_s's re-reads):

- **30 min.** Coherent masses of colour with clean transparent space, where one3_s at 30 min drew speckle.
- **120 min.** Outlines and inner strokes inside the masses, and a small figure on a sprite sheet. Some full-frame
  reals are drawn almost empty: the castle, the red dragons.
- **180 min.** Bolder shapes, and the dragons fill their frame.
- **240 min.** More detail inside the masses. The pink-haired girl comes out in her own pinks, and a small sprite sits
  in its corner.
- **300 min.** Bolder backgrounds that follow the scene's colour layout (a sky field, a cream field, a dark block for
  the castle), clearly ahead of one3_s at 300. Still no object, and near-empty draws remain.

- **360 and 420 min (pyr3).** Mostly the fork's compositions (same seeds), a little fuller and more coherent at 360;
  busier and more saturated at 420, some draws fuller and some emptier. Still no object.

The two reads of the same weights at 300 differ by 1.2 DINO: the hourly read's noise. The held CE's rows differ
between runs too: the same 300-min weights read the 1 x 1 code at 5.93 in pyr2's eval and 5.21 in pyr3's, so held
CE compares within a run only.
Every loss is still falling at full LR.

**The 1 x 1 code and Adam.** The raw training log read the 1 x 1 code at chance (6.93 nats at step 3000), while the
EMA weights' held CE read 6.43 at the same time. About 2 rows a batch hide that code, and Adam takes a step of
roughly the LR whatever the gradient's size, so the raw head chases each batch. A loss weight cannot fix that (rule
84); only more rows can.

## Where a draw goes empty

`probes/palette/one3_pyr_clear.py` (128 bench rows, `best.pt` at 120 min) reads CLEAR shares in the drawn plan and
pixels against the real's. On average they match: pixels 0.46 against 0.48, and every plan level within 0.04. But
about 10% of full-frame reals are drawn almost empty (drawn CLEAR above 0.85, real below 0.5), and their plan is
empty already at 2 x 2: 40-60% of its cells CLEAR against none in the real. The plan draws the emptiness, and the
pixels follow it.

| plan sampler | near-empty | their 2 x 2 CLEAR |
|---|---|---|
| `EVAL_DRAW` (16 plan tokens a step) | 13 | 0.42 |
| plan token by token (`atok=1`) | 9 | 0.61 |
| `asteps=16` / `asteps=32` (coarse levels token by token) | 9 / 9 | 0.64 / 0.58 |
| plan at T 0.7 | 20 | 0.49 |
| token by token, T 0.7 | 21 | 0.64 |

- **Cooling the plan doubles the empty draws.** CLEAR is the plan's single biggest class, and the codes are spread
  over 1024, so a lower temperature pushes an unsure cell to CLEAR (rule 83).
- **`Draw.asteps`** (owner): each level takes min(cells, asteps) steps. At 16 the 1 x 1, 2 x 2 and 4 x 4 levels go
  token by token, 8 x 8 four tokens a step and 16 x 16 sixteen. one3_pyr2's evals draw with it.
- **The rest is the model's 2 x 2 conditional.** Drawn in sequence, it still declares a full image's quadrants empty.
  So the fork gives the coarse levels more training rows: phase A windows of 25/20/15/20/20 (1 x 1 to 16 x 16) where
  one3_pyr had 15/15/15/20/35 (`one3_pyr2.toml`).

## Speed and the eval tiers

`probes/palette/one3_speed.py` times the real step (batch 32, RTX 4070, utilisation 97-99% throughout):

| config | s a step | peak VRAM |
|---|---|---|
| all 12 blocks checkpointed (one3_pyr) | 0.528 | 5.0 GiB |
| no checkpointing | out of memory | |
| + fused AdamW | 0.507 | 5.0 GiB |
| + `torch.compile` | 0.417 | 4.9 GiB |
| compile, first 4 blocks checkpointed | 0.385 | 9.2 GiB |
| compile, first 8 checkpointed (one3_pyr2; the judges take the rest) | 0.42 | 10.3 GiB with them |

Batch 48 and 64 gain nothing, and data loading is 0.04 s of a step. A draw batch takes 7.8 s on `EVAL_DRAW` (6.1 s
compiled) and 12.0 s with `asteps=16`.

A full eval took 8.2 min (cProfile). The draws took a quarter of it. `pixel_auc` took about half: it trains a
ConvNeXt five times a set, read 0.99+ on every one3 eval, and checked the hub online for its weights at each load. The
eval now runs in tiers (rule 85):

- **Cheap, every 10 train-min:** each group's held CE (`one3.held`, seconds), and from the next start each level at
  its frontier on all 256 rows.
- **Hourly:** the draws from the image vector and from the caption, the judges without `pixel_auc`, the store's
  heads, `plan_agree` and the sheet. About 4 min, and 4.7% of one3_pyr2's time.
- **On a stall:** `--pixel`, `--hi`, multiple seeds and sampler variants, as re-reads of saved checkpoints.

## Does the draw use the caption?

The draws barely answer their own caption: own caption in the top 5 of the bench's 256 for 0.03-0.05 of draws in
every one3 run, against chance 0.02 and the reals' 0.28 (part 18's scene prior followed at 0.30 of the reals' gap).
`probes/palette/one3_cap_use.py` reads one3_pyr2's 270-min EMA weights on the 128 bench rows with a caption, each
plan level at its draw-time frontier (CE, nats):

| level | image vector | own caption | shuffled caption | none | own's share of none to vector |
|---|---|---|---|---|---|
| 1 x 1 | 6.18 | 6.38 | 6.69 | 6.70 | 0.61 |
| 2 x 2 | 3.21 | 3.28 | 3.39 | 3.31 | 0.34 |
| 4 x 4 | 2.13 | 2.17 | 2.21 | 2.19 | 0.36 |
| 8 x 8 | 1.48 | 1.50 | 1.51 | 1.50 | 0.42 |
| palette (mixed masks) | 1.19 | 1.23 | 1.29 | 1.28 | 0.57 |

The plan reads the caption: own beats shuffled at every level, and shuffled ties none. The weak link is the top of
the pyramid under any condition. Given the image vector, the 1 x 1 code reads 6.18 nats against the uniform 6.93,
and the code is learnable (below); the head has too few rows (about 5% of rows hide it). The first commit fixes the
layout (rule 70), so a near-random 1 x 1 draw loses the
caption before the pixels start.

**one3_pyr3** forks one3_pyr2 at 300 min with `front` 0.1: a tenth of the rows in the draw's first state, everything
hidden, so the 1 x 1 code trains on about three times the rows (rule 84). The phase B pixel rows fall from 60% to
54%. Its frontier read starts at 6.17, falls to 5.78 by 360 min, and then sits at 5.76-5.78 for 70 minutes while the
pixels and the 16 x 16 plan keep falling.

### How well the condition names the 1 x 1 code

`probes/palette/one3_cap_code.py` fits a classifier from the condition to the 1 x 1 code (300k training rows, 5k held
rows with a caption, 8 epochs; linear and a 2048-wide MLP), under the 1024 centres and the K = 32 ones already fitted
(`pyr_k32_s1`). Held CE in nats, the effective number of choices (exp CE), and top-5:

| input | K 1024: CE | choices | top-5 | K 32: CE | choices | top-5 |
|---|---|---|---|---|---|---|
| unigram | 6.80 | 900 | 0.02 | 3.30 | 27 | 0.34 |
| caption, linear | 6.13 | 458 | 0.12 | 2.67 | 14 | 0.62 |
| caption, MLP | 5.16 | 174 | 0.23 | 2.32 | 10 | 0.71 |
| image vector, linear | 4.72 | 112 | 0.37 | 1.88 | 7 | 0.85 |
| image vector, MLP | 3.42 | 31 | 0.52 | 1.47 | 4 | 0.91 |
| one3_pyr3's head, image vector (front1, 420 min) | 5.77 | 320 | | | | |

The model's head is 2.35 nats behind an MLP on the same input, and behind the caption-only MLP too. The owner's
reading: a caption should name a handful of coarse labels, and coarse errors compound down the pyramid. At K 32 that
holds (top-5 0.71 from the caption, about 10 live choices); at K 1024 a caption leaves about 174. The 1024 at every
level (above) was a design argument, never measured against a tapered codebook.

**one3_pyr4** forks one3_pyr3 at 431 min with `front` 0.25 and the coarse levels weighted up in the training loss
(`lvw` 4 / 2 / 1 / 1 / 1; the parts and held CE unweighted). The weight goes against rule 84's letter: Adam does
normalise the head's own gradient away, but the trunk's gradient is shared, and the classifier gap says the trunk's
state at the 1 x 1 token may be what limits. The two levers are confounded: the run asks whether the head can reach
the classifier, not which lever does it. The yardstick: front1 from 5.77 toward 3.42, plan_agree 1 up, held pixels
not slower.

**Trunk or head?** `probes/palette/one3_front_feat.py` runs one3_pyr3's last EMA weights (the fork point) in the
front state on 20k training and 2k held rows, keeps the feature the 1 x 1 head reads (the mean of the block tokens)
and fits heads on it, all on the same rows (30 epochs):

| on the held rows | CE | top-1 | top-5 |
|---|---|---|---|
| the model's own head | 5.70 | 0.10 | 0.25 |
| a linear head re-fitted on the frozen feature | 4.08 | 0.18 | 0.44 |
| a 2048-wide MLP on the frozen feature (overfits: 3M weights, 20k rows) | 6.33 | 0.17 | 0.40 |
| a 2048-wide MLP on the image vector | 4.20 | 0.15 | 0.39 |

A linear read of the frozen feature does as well as an MLP on the raw image vector at this row count. The trunk
carries the code; the shared sequence is not what limits. The 1.6 nats between the head and the re-fit are the head's
own: about 5 rows a step reach it, so its steps are noise. That is the lever one3_pyr4's `front` pulls (front1 5.72
to 5.17 in 90 minutes). A dedicated token per coarse cell is not needed on this evidence.

**one3_pyr4 and one3_pyr5.** Under pyr4's front and lvw, front1 fell from 5.72 to ~5.15 in 90 minutes, then sat
there; plan_agree 1 rose from .21 to ~.31, held pixels did not slow. one3_pyr5 forked it at 600 with the coarse heads
at 5x the LR (`head_lr`; `harness.load_opt` splits the parent's optimiser group with its moments): front1 stayed at
~5.15 for five hours, so the head's LR is not what holds it either. Its first hour drew the lineage's best (DINO 29.5,
cap DINO 29.9, plan_agree 8 .72), then the draws slid for four evals (cap DINO to 35.1, plan_agree to .21 / .66,
lone1 up) while every held CE kept falling (pixels 0.1769 to 0.1705, front16 0.927 to 0.901). Teacher-forced CE and
the drawn plan's self-agreement parted: the run was stopped at 900 on the draws, not the losses.

**one3_pyr6** re-tapers pyr5's 900 weights to 32 / 64 / 256 / 512 codes (`probes/palette/one3_retaper.py`: each new
code's embedding and head row from the old codes nearest it; the warm start reads front1 2.80 at K 32 before a step,
unigram 3.30, image-vector MLP 1.47). The question: does a coarse choice a caption can name make the drawn pyramid
agree with itself (plan_agree) and the captioned draws follow (cap DINO, cap_follow)?

## What follows

- **one3_pyr6 runs open-ended at full LR**, judged on the draws as much as the held CE (above). It stops when no
  metric, loss, critic or sheet improves any more, then anneals with a budget whose decay starts at once.
- **Both palette paths are drawn on the same weights at the end** (`pjoint` 0 and 1).
- **From A, at draw time:** caption guidance at 1.5-2 (rule 77), as a re-read of a saved checkpoint. Revising committed
  plan codes below a fixed 0.3 (rule 49, `previse`) emptied the draws on the CPU probe (`one3_pyr_clear.py`, 128
  bench rows, one3_pyr2 at 300 min): near-empty draws went from 3 to 61, CLEAR at 2 x 2 from 0.13 to 0.94. A code
  shares its mass with ~1000 others and rarely holds 0.3, while CLEAR does once its neighbours are CLEAR, so every
  redraw drifts to CLEAR. A cut relative to the top choice, or CLEAR exempt, would be needed.
- **Compiling the draw net** saves another 22% of an eval, if evals cost too much again.
