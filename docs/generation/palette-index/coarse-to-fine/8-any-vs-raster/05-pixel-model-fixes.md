# The pixel model's fixes, and a biased sampler (2026-11-16)

previous: [Review: L4 reads context but cannot plan objects](04-review-l4-cannot-plan-objects.md) ·
[index](../8-any-vs-raster.md)

## 12:30: queue63's first eval is worse, and the hard-block pick is why

queue63 (`scratchpad/queue63.sh`, out `scratchpad/l1q`) resumed queue62 with the four fixes from part 04's last
section. Its first eval (step 78,400, about 2 h after queue62's last) against queue62's 2 h eval:

| run | ema ce | dino FD32 | clip FD32 | struct | stat_gap | lone1 (real 0.067) | lone4 (real 0.062) |
|---|---|---|---|---|---|---|---|
| queue62, 2 h | 0.4092 | 36.67 | 24.36 | 0.933 | 1.03 | - | 0.049 |
| queue63, first | 0.3724 | 43.53 | 29.13 | 0.866 | 1.245 | 0.119 | 0.128 |

Held-out CE fell 9%, but the draws hold nearly twice the reals' lone pixels, and the sheet
(`scratchpad/l1q/draws_ema_78400.png`) is speckle over flat fields.

**Cause.** `HARDW` picked a block 4x more often when its *target* holds more than one colour, and the loss did not
weight the pick back. Picking on the outcome changes the conditional the head learns: given its context, the head saw
multi-colour answers about 4x their true rate, so it draws colour changes too often. The held-out CE uses the seed-0
uniform pick, so it did not show the bias; the draws did.

**Fix (queue64, out `scratchpad/l1r`, resumed from `l1q`).** Each picked block's pixel loss weighs 1 / its pick rate,
self-normalised. The head still sees 4x as many hard blocks (lower-variance gradients there), and the expected loss is
the uniform one again. All other flags are unchanged.

**Expect:** lone1 under 0.08 and dino FD32 under queue62's 36.7 at the first eval. **Gate** at the second eval: dino
FD32 under 32 (the old chain), or objects on the sheet. **Then:** the colour-free plan with real plans (owner
discussing), or a both-sides refiner for the pixels if lone1 still sits high.

## 13:00: the DINO plan codes carry almost no colour

The owner agreed to a colour-free plan at the layout level (raster kept for pixels). Check
(`probes/palette/plan_colour_leak.py`, CPU, the 128 bench scenes' centre windows, 21,740 inside patches,
`plan_k1024.npy`):

| test | result |
|---|---|
| a patch keeps its code under a 60 degree hue rotation | 0.832 |
| under a 180 degree rotation | 0.768 |
| under greying | 0.754 |
| chance two random patches share a code | 0.004 |
| held-out R^2 of the patch's mean L / a / b from its code | -0.01 / -0.06 / -0.20 |

A code survives a full hue flip three times in four, and predicts no colour, not even lightness, better than the
mean on held-out scenes. The plan says what is where, and the pixel model keeps every colour choice.

**Deploy.** A small plan prior draws the 16 x 16 code grid from the caption, nouns and vector, in random order with
refinement passes (MaskGIT), before the pixel model runs. Training uses real plans with 10% dropped; the pixel model
must then also see plans the prior drew (rule 13), by corrupting a share of real codes in training, and later by
fine-tuning on the prior's plans. The gate is draws from drawn plans; the oracle (real plans) only says whether a
plan can help (rule 4).

## 13:40: the plan and its prior train together (queue65)

Owner: train the prior as soon as possible, and ask whether it can train first or end to end. It needs only real
codes and captions, so it trains in the same job, on the codes each step already computes from its DINO pass
(`PRIOR=1` in `scratchpad/l4_ar.py`, 8.0M, 6 bidirectional layers at width 256 with cross-attention to the words). End
to end is
not possible as such: the codes are a frozen k-means of DINO, and a sampled code passes no gradient, so a joint loss
only shares the step. The coupling that matters is the reverse one, and `PCOR` 0.3 gives it: a share of the cells the
prior just predicted replaces the real codes the pixel model reads, so it learns to draw from the prior's mistakes.

queue64 ran about 25 min of train time (1,200 steps); it was stopped for this without an eval, so queue65's lone1 also
reads the HARDW fix.
queue65 (out `scratchpad/l1s`) resumes queue64 with `PLAN=1 PRIOR=1 PCOR=0.3 PCFG=2.0`. Evals every 4 h draw twice
(prior plans, the gate; real plans, the oracle), about 9% of the card. Expectation and gate are in the script.

The first two launches ran out of card memory by 0.1-0.2 GB. The 21.5M prior's weights and Adam state did not fit
beside the pixel model, so it shrank to 8.0M (width 256, 6 layers; `PD`, `PDEPTH`). Its loss now backpropagates on
its own graph straight away. A later line had also overwritten the total loss, so as first written the prior would
never have trained.

## 14:30: a cheap hourly eval (queue66)

Owner: a full eval every 4 h finds a bad trend late; run a cheaper, noisier one more often. queue66 (out
`scratchpad/l1t`) is queue65 restarted with `MINI_S=3600`. Every hour of train time it reads held-out CE, the
plan's and prior's share of it, and 32 draws on the prior's plans. Those give lone1, lone4 and a sheet,
`draws_mini_<step>.png`, at about 4 min. 32 draws are too few for an FD or a critic, so the full two-arm suite moves
to every 6 h (`EVAL_S=21600`, about 25 min). That totals about 13%, over the 10% budget until the mini's time is
measured; then one interval moves to fit. The mini eval is wrapped so a failure in it cannot stop the run.

## 15:45: the speckle is learned from teacher forcing, not from HARDW (queue67)

queue66's first hourly check: held-out CE 0.3428 (caption 0.16%, nouns 0.12%, plan -0.01%: the plan embedding grows,
0.23 to 0.70 in 2,500 steps, and the EMA trails it). The prior reads 2.93 held out against uniform 6.93, caption and
nouns explain 0.75%, and its plans use 294 codes against the reals' 354. The draws were worse than ever: lone1 0.253
against 0.044 on the same 32 reals, dense texture where queue62 drew flat fields.

lone1 scored on every saved sheet over the same 32 windows (`scratchpad/l1*/draws_*.png`):

| step | run | lone1 |
|---|---|---|
| 66350-68050 | token model + L2 | 0.020-0.035 |
| 69400 | queue62, pixel head | 0.028 |
| 72450 | queue62 | 0.068 |
| 78400 | queue63, HARDW unweighted | 0.136 |
| 83900 | queue66, HARDW weighted, plan + prior | 0.252 |

It doubles every 3-5k steps from the pixel head's start, before HARDW, while held-out CE falls. HARDW's weighted
pick is near neutral: with 54% of blocks hard, without-replacement picking includes them 3.4x as often, so after
the 1/4 weight they count 0.84x. The cause is the read context. The head is trained on real neighbours, previous
blocks and its block so far, and learns to continue what it reads. Drawing, it reads its own stray pixels and
continues them as texture, more so the better it fits.

queue67 (out `scratchpad/l1u`, from queue66's last save) adds `PIXN=0.15`: each training window has U(0, 0.15) of
its read pixels swapped for other pixels of the same window, with the targets clean. **Expect:** hourly lone1 falling,
under 0.15 by 2 h and near the reals' by 6 h, and held-out CE up a little. **If flat at 2 h:** the speckle is made at
sampling, so a both-sides refiner pass or a per-pixel confidence cut comes next.

## 16:45: corrupted context fixes the speckle, and overshoots (queue68)

queue67's first hour: lone1 0.252 to 0.0034 (reals 0.044), lone4 0.011 (reals 0.062). The sheet
(`scratchpad/l1u/draws_mini_87050.png`) is the best yet: clean regions, horizons, a few shapes and figures. It is too
flat, though: dither and texture now read as noise. Held-out CE rose 0.3428 to 0.3464, as expected. The prior fell
2.93 to 1.85 held out, its caption and nouns explain 3.2% (from 0.75%), and it uses 282 codes against the reals' 354.
The plan explains 0.05% of the pixel model's CE (from -0.01%).

queue68 (out `scratchpad/l1v`) takes `PIXN` 0.15 to 0.06, a mean of 3%, near the reals' own lone-pixel rate. Owner:
compare the drawn plans with real ones, so every eval also prints code-frequency JS, the neighbour-same-code rate and
codes per image, each beside a real-vs-real floor from two disjoint bench halves. On toy plans, blobs score 0.05 bits
and 0.79, and noise 0.84 bits and 0.00. **Expect:** lone1 0.02-0.05 within 2 h. **Then:** PIXN 0.03 if it stays
under 0.01, or 0.1 if it climbs back over 0.1.

## 18:00: queue68's first hour, and the first plan-against-plan read

PIXN 0.06 put lone1 at 0.023 (reals 0.044) and lone4 at 0.017 (reals 0.062), inside the expected band. Texture is
back on a few draws (`scratchpad/l1v/draws_mini_90100.png`), but about half are near-flat single fills. Held-out CE
is 0.3379, the best yet (queue66 0.3428), and the plan explains 0.13% of it (0.05% an hour before). The prior reads
1.66 held out (1.85 an hour before), and caption plus nouns explain 3.2% of it.

The new plan stats find the flat draws' likely source. Drawn plans against the bench reals:

| | drawn | real |
|---|---|---|
| code-frequency JS (bits), real-vs-real floor 0.341 | 0.430 | - |
| neighbours with the same code | 0.700 | 0.465 |
| codes per image | 17.2 | 29.0 |

The prior draws too few, too large regions. **Next:** if the gap holds at the next hour while its CE still falls,
lower the prior's `PCFG` from 2.0 (guidance and confidence-ordered unmasking both favour smooth layouts).

## 18:20: guidance off for both the prior and the pixel model (queue69)

Owner: do we need guidance at all? A conditional model at cfg 1 samples p(x | caption), which follows the caption
exactly as much as the data does. Guidance samples p(x | c) p(c | x)^(w-1): it pushes toward caption-typical, low-
variety images, away from the distribution the goal names. It earns its keep only when the model is too weak to
follow a condition alone, and here it bought little: L4 at cfg 3 gained 1.7 FD32 (inside the ~3 that T moves it) and
put lone4 over the reals' (5-l4-and-l2/01). queue68's prior, at PCFG 2, drew 17 codes an image against 29.

queue69 (out `scratchpad/l1w`, from `l1v/last.pt`) sets `CFG` 3.0 to 1.0 and `PCFG` 2.0 to 1.0, nothing else. The
condition drops stay in training, so guidance remains available. **Expect:** codes per image and the neighbour rate
move toward the reals, fewer flat fills, caption adherence a little lower. **Then:** if draws turn incoherent, try
1.5 for both.

## 19:20: without guidance the plans move toward the reals, and the pixels go flat

queue70 (out `scratchpad/l1x`, from `l1w/last.pt`) is queue69 with the cheap critics in the hourly check, on 64
draws. Its first hour (step 95,050), against queue68's at cfg 3 / PCFG 2:

| | queue68, guided | queue70, cfg 1 | real |
|---|---|---|---|
| code JS (bits) over the real-vs-real floor | 0.430 / 0.341 | 0.293 / 0.259 | - |
| neighbours with the same code | 0.700 (real 0.465) | 0.654 (real 0.490) | - |
| codes per image | 17.2 (real 29.0) | 20.5 (real 31.1) | - |
| lone1 | 0.023 (real 0.044) | 0.0059 (real 0.054) | - |
| lone4 | 0.017 (real 0.062) | 0.005 (real 0.057) | - |

The prior's plans moved toward the reals on all three stats, as expected, and its held-out CE fell to 1.54. The pixel
model went the other way: lone1 is a ninth of the reals', and most of the sheet (`l1x/draws_mini_95050.png`) is
single flat fills even where the plan has regions. Guidance had been adding the texture, which PIXN 0.06 now
suppresses: read noise teaches the head that a deviation in its context is noise, so it continues fills. The critics
at n 64 read struct_auc 0.980, named_auc 0.969, dino FD32 50.2, clip FD32 25.4, and stat_gap 9.1 with run lengths
worst. These are a baseline for the trend, not comparable to the full eval's 128.

**Cost.** Guidance off did not make a draw cheaper: 64 draws took 309 s (4.8 s each), against 160 s for 32 guided
(5.0 s). The guided pass was batched beside the conditional one, so it was nearly free. The critics add 5 s. An
hourly 64-draw check is 9.6% of the card on its own, so it goes back to 32.

**Next (queue71, out `scratchpad/l1y`).** PIXN 0.06 to 0.03, the follow-up named for lone1 under 0.01. **Expect:**
lone1 0.015-0.04 within 2 h and fewer flat fills. **Then:** PIXN 0 if it stays under 0.01, or 0.045 if it overshoots
past 0.08.

## 20:30: PIXN 0.03 changes nothing without guidance

queue71's first mini (step 98,150, an hour of train time on PIXN 0.03, 32 draws): lone1 0.0043 (reals 0.044), lone4
0.005 (reals 0.062), held-out ce 0.3270, plan explains 0.18%. The sheet (`l1y/draws_mini_98150.png`) is still mostly
single flat fills. Plan stats on its 32 windows: code JS 0.387 (floor 0.341), neighbours same code 0.666 (real 0.465),
20.7 codes an image (real 29.0), close to queue70's. stat_gap 13.1 (worst run_px), struct_auc 0.964, dino FD32 53.8,
clip FD32 25.8. The mini took 185 s, 5% of the hour.

An hour was enough for PIXN to act before: 0 to 0.15 took lone1 from 0.252 to 0.0034 in queue67's first hour.
Halving it here moved nothing (0.0059 to 0.0043, within the noise of 32 draws). So without guidance, read noise may
not be what flattens the draws. A weak condition is the other suspect: the plan explains 0.18% of the pixel CE, and
guidance, which multiplied that share, was the thing taken away.

**Next (queue72, out `scratchpad/l1z`).** PIXN 0, the follow-up named for lone1 under 0.01, run now rather than after
a second hour because the first hour showed no trend. **Expect:** if read noise is the lever, lone1 climbs toward
queue66's speckle (0.25) within an hour. **Then:** if it overshoots past 0.08, PIXN 0.015. If lone1 stays under 0.01,
read noise is ruled out and the fix is the condition's strength: either stronger plan conditioning in the pixel model,
or bringing back plan-only guidance, which is a change to the owner's guidance-off decision and goes to them first.

## 20:50: keep the speckle, compare guidance on one checkpoint (queue73)

Owner: guidance may be what makes the draws follow the caption and leave the average, so it may be needed for the
plan, the pixels or both; and speckle this early can be tolerated and handled at the end. The record backs the
second half partly. At PIXN 0, lone1 grew with training (0.020 to 0.252 over 66k-84k steps, the table above), so it
will not fade alone. But an hour of PIXN 0.15 cleared it in queue67, so a short read-noise pass at the end is a
measured fix. The guidance record so far is one comparison: guided plans were further from the reals (17.2 codes an
image against 20.5 unguided and the reals' 29-31), and guided pixels had more texture.

queue72 ran 15 min and was replaced by queue73 (out `scratchpad/l1z`, PIXN 0), whose mini draws 32 per guidance arm
on the same checkpoint: cfg:pcfg 1:1, 3:1, 1:2, 3:2, every 4 h of train time (5% of the card). **Expect:** the pixel
arms (3:x) beat 1:x on caption hit and struct_auc; the plan arms (x:2) lose on codes per image and code JS but gain
on caption hit and cap_cos. **Then:** each sampler keeps the guidance that wins on its own stats; lone1 is read as a
trend
only, to be fixed by a closing PIXN pass.
