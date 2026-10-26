# The student's training recipe, reviewed before the 48-hour corpus run (2026-10-24)

The corpus pretrain (`probes/student.py`, shape C, 94M, DATA=corpus, 1.12M images, TRAIN_S 172800) was about to
spend two days of the card. Before that, every part of the recipe was checked against three things: what the
medium needs (CLAUDE.md's "Pixel art is not a photo"), what we have measured, and the papers, each read from its
PDF (papers/README.md). Six things changed. The rest held, and the reason it held is written down here, so the next
review does not re-argue it.

## What the corpus is, measured

* **Size mix** (the 1,117,925 rows up to 512 px, longest side): 16-64 px is 5.7% of images, 64-128 is 44.6%, 128-256 is 22.0%
  and 256-512 is 27.6%. By pixels the 256-512 band is **75.5%**. The bucket draw is proportional to image count,
  so every image gets about equal compute, and about half the steps fall on images of 128 px and up. Scenes, which
  are the owner's priority (owner's 5s are p50 400 px), get the most tokens per step without any reweighting.
  Kept.
* **Where each band is decided.** For each size band, the native-grid band table gives the median logit-t at
  which each radial frequency band's SNR crosses 1, so each column is the point where the noise has erased that band:

  | side band | med side | DC | 1-2 | 2-4 | 4-8 | 8-16 | 16-32 | 32-64 | 64-128 |
  |---|---|---|---|---|---|---|---|---|---|
  | 16-32 | 24 | 2.09 | 0.93 | 0.02 | -0.71 | -1.17 | -1.36 | | |
  | 32-64 | 40 | 2.66 | 1.38 | 0.49 | -0.38 | -1.05 | -1.44 | -1.63 | |
  | 64-128 | 100 | 3.61 | 2.25 | 1.36 | 0.41 | -0.46 | -1.21 | -1.69 | -2.00 |
  | 128-256 | 157 | 4.09 | 2.41 | 1.61 | 0.77 | -0.11 | -0.88 | -1.58 | -1.97 |
  | 256-512 | 300 | 4.80 | 2.97 | 2.17 | 1.33 | 0.46 | -0.38 | -1.21 | -1.85 |

  The layout bands (DC to 4-8 cycles) climb about 0.7-0.9 in logit per e-fold of side. The pixel bands (32+ cycles)
  barely move, because a pixel is a pixel at any canvas size. The middle of the table rises about 0.3 per e-fold.
* **Captions naming left or right: 2.5%.** Horizontal flip is the medium's free augmentation (CLAUDE.md, "Augment
  inside the medium"), but on these rows it teaches the wrong side.
* **Caption truncation at N_TXT 128: under 0.24%** of corpus captions exceed it. A non-issue, so it was not changed.
* **Held-out leak: 15 of scene128's 128 scenes** had a `dupe_edges` row (a suspected copy, recolour or frame) to a
  corpus training row. The id filter in `rows()` cannot see these.

## What changed

1. **The noise level shifts with picture size.** The new `T_SIZE` is 0.5, against the reference side `T_REF` of 100.
   The fixed lognormal t was one schedule for a 24 px sprite and a 400 px scene, but the table shows a scene's layout
   is decided about 1.2 logit later than a sprite's. Every resolution-aware recipe shifts for this: SD3's
   resolution shift, Simple Diffusion's SNR shift, and LTX-Video (2501.00103), which shifts on the token count per
   sample, as our packed native sizes need. Our own scene LoRA agreed: T_MU 1 at side ~220 was better than 0, and
   0.5 x log(220/100) = +0.39 is in the same direction at a smaller step. 0.5 sits between the layout bands' slope
   (~0.8) and the pixel bands' slope (~0), because the loss has to keep both. Training draws
   `mu = T_MU + T_SIZE * log(side / T_REF)` per sample from the real (unpadded) area. `generate` uses the same shift
   through `schedule(steps, h, w)`, so training and sampling see one curve (`test_schedule_shifts_by_picture_size`).
2. **The model is an EMA.** There was none. EDM2 (2312.02696) uses power-function EMA, `beta = (1 - 1/t)^(gamma+1)`,
   and finds the best width at sigma_rel 0.075-0.145 for its models. Two copies are kept, gamma 16.97 and 6.94
   (sigma_rel 0.05 and 0.10). Evals, best.pt's choice, the samples and `generate` all read the 0.10 copy. The 0.05
   copy is in the checkpoint, so the other width can be scored after the run with no retraining. With EMA there is
   also no reason for an LR decay, which would have tied the schedule to a TRAIN_S fixed in advance.
3. **best.pt is chosen on scene loss** (`L_S`, the held-out scenes' x0 loss per t) when the eval has it, and on
   sprite loss only otherwise. Scenes are the priority, and a sprite-picked checkpoint could have been the one that
   gave up scene quality.
4. **Muon gets weight decay 0.1** (`WD`) on the matrices it owns. Moonlight (2502.16982) found that Muon without
   decay lets weight and update RMS grow until bf16 loses precision on long runs, and that 0.1 with matched update
   RMS (our `match_rms_adamw`) fixes it. 48 h is a long run by our standards. AdamW's own groups are unchanged.
5. **REPA can switch itself off.** It used to stay on for all 48 h. HASTE (2505.16792) shows the help peaks early.
   At low t the alignment gradient goes orthogonal and then opposes the diffusion gradient, because a recognition
   encoder discards exactly the detail the student is now learning, and HASTE ends REPA at that point. PixelREPA
   (2603.14366) found the same decay in pixel-space JiT at 256 px late in training. For pixel art, where the detail
   *is* the medium, that is the worst place for an aligner to be. Each eval now measures
   `rho = cos(grad L_diff, grad L_REPA)` over the blocks REPA trains (16 fixed batches, RNG forked so training's
   stream is untouched), logs it, and turns REPA off for good once rho < `REPA_RHO`. The default is 0, which ends it
   when the two losses stop agreeing. `repa_off` is saved with the step it happened at.
6. **No flip on captions that say left or right** (`LR_WORDS`). This is the 2.5% above, and flipping stays on for
   everything else.
7. **Training never draws a held-out scene's near-duplicate.** `near_hold` drops the dupe-edge neighbours of
   scene128 and of the eval rows from the buckets (180 rows), not from `rows()`, because the text cache is keyed by
   row position. `text_cache` now asserts that its offsets match the caption count, so a changed row list fails
   loudly instead of pairing every image with another image's caption.

## What was checked and kept

* **x-prediction with a v-loss and 1/t² weight, T_MIN 0.05.** This is JiT's argument: pixel space at patch 8 is
  high-dimensional, so predicting the clean image keeps the output on the data manifold. It is also what made our
  grid sharp at all (student-architecture.md).
* **REPA to DINOv3-B at block DEPTH//3, weight 0.5, the canvas in at 2x NEAREST.** These are REPA's (2410.06940)
  depth and weight. NEAREST enlargement is the medium's rule, and it lines the encoder's grid up with the tokens.
  Only the switch-off was missing.
* **TREAD 0.5, Muon, LR 2e-4 with 500 warm-up steps, CFG dropout 0.1, buckets of 32 px with a mask channel and
  axial RoPE.** None of these conflicts with a finding, and each was measured or argued in student-architecture.md.
* **Augmentation is flip only.** No colour jitter and no bilinear crop (CLAUDE.md). Right-angle rotation would make
  scenes stand on their side, which our data never shows, so it was left out.
* **The caption suffix is the style tag only.** `iris_caption.SIZE` is off in the corpus run, so no size line is
  written, which the first draft of this review got wrong. Iris's captions carry the same tag, so the student learns
  the conditioning the KD stage will hand it.

## Pictures past 512 px (added the same day)

The 16-512 px query left out **247,104** lossless, gated, captioned images: 132k up to 1024 px, 201k up to 2048.
They are what the generator is for. Of the owner's rated 5s, 251 of 1,387 are 512-1024 px and 213 are larger (34%),
and of the 4s, 230 and 157 of 1,811 (21%).

They now train as **one 512 crop each** (`corpus(big=True)`, `BIG=1`), at a uniform offset seeded by the image's id,
cut on the native grid and never resampled. That is a grid-aligned crop, which is inside the medium (CLAUDE.md). Stored
whole they would be 658 Gpx, about 2 TB on a disk with 961 GB free. One fixed crop each is about 190 GB, so online
random crops were not an option. Shrinking them is not an option either: NEAREST downscaling deletes pixels.

A crop's caption still describes the whole picture, and random crops in training are how SD 1.5 learned to cut off
heads. SDXL (2307.01952, Sec. 2.2) fixes it by conditioning on the original size and the crop's top-left corner,
then asking for crop (0, 0) at inference. Our only conditioning is text, so the same two facts go in the caption:
` A 512x512 crop at x 340, y 96 of a picture drawn at 1400x900 pixels.` A prompt with no such line asks for a whole
picture, which is the inference-time crop (0, 0). Crops are never flipped, because the line names the x offset.
The crop rows come after the <= 512 rows, so the text cache built without them is a prefix that `text_cache`
extends. That is about 11 minutes at the 380 captions/s the first build ran at.

What crops cannot do is teach the layout of a whole 1000 px scene, since the model never sees one. Generating at
that size is a second stage, a fine-tune with buckets past 512. At patch 8 a 1024² canvas is 16k tokens, twice
BATCH_TOKENS. The crops give that stage a start that has already seen the big scenes' textures, palettes and
dithering.

## What to watch in the run

* `rho` at each 30-minute eval, and the step at which `REPA off` prints. If it never prints in 48 h, REPA was
  helping the whole way. If it prints within the first hours, check that the following evals' `L_S` did not jump.
* `L_S` (EMA weights) should fall monotonically between evals. It is now the number that names best.pt.
* The rows print: `180 train rows dropped as near a held-out one`, or whatever count the current `dupe_edges` gives.

## The first bench, at the swap (2026-10-24)

`pre_review.pt` (step 32,340, 9,001 s of train time, raw weights since the EMA did not exist yet, `T_SIZE=0`) drew
scene128 through `probes/student_bench.py` and was scored by `probes/bench.py` on the same table as the Iris arms.
Iris's deploy arm (s128_ddo_cfg4.5) is the reference: pixel_ens 0.558, siglip 0.869, R@1 0.93.

| arm | pixel_ens | siglip | named | R@1 | R@5 | log colours (reals 3.54) | run_px (reals 5.3) |
|---|---|---|---|---|---|---|---|
| CFG 3 | 0.829 | 1.0 | 1.0 | 0.227 | 0.48 | 9.9 | 1.0 |
| CFG 4.5 | 0.853 | | | | | | |
| CFG 3, palette after the fact | 0.791 | 1.0 | 0.945 | | | 4.16 | 3.33 |

Two and a half hours in, the student is far from passing. `probes/student_snap.py` puts the finished samples on a
k-means palette with Iris's Potts. That fixes the colour statistics (log colours 9.9 -> 4.16) but moves pixel_ens
only 0.04, so most of the gap is structure, not colour noise. The palette step will still be needed: the raw x0 never
repeats a colour exactly. CFG 3 beats 4.5. Sprites and simple prompts follow their captions (a sunset, a knight, a
street). The big scenes are mush. The next bench reads `best.pt`'s EMA after about 9 h of train time.

A bug found on the relaunch: the first eval OOM'd in `repa_angle` because its `retain_graph` held both graphs, and
it ran before the 30-minute save, so the interval was lost. On a resume from a checkpoint without an EMA, the averages
started from the random init (eval loss 8.9). All three are fixed in fbbc819. The first eval after the fix gave L_S
0.00162 at t 0.1 and 0.147 at t 0.95, with rho 0.139.

## Throughput, checked in the run (2026-10-25)

The corpus run is the longest job on the card, so every step's cost was checked against what the card was doing.
Rates are real (unpadded) pixels per second, from `BENCH_N=400` steps resumed from the live `last.pt` on the same
draws (the last row is the relaunched run's own log), with `nvidia-smi` at 100% throughout.

| change | real Mpx/s | s/step |
|---|---|---|
| the run as launched: whole-net `torch.compile`, a `synchronize` per step, 32 px buckets | 1.18 | 0.234 |
| no per-step `synchronize` | 1.22 | 0.2245 |
| compile per block with symbolic shapes | 1.33 | 0.215 |
| 8 px training buckets | 1.50-1.56 | 0.217 |
| flash varlen attention and caption-length bins (live, step 83,685 on) | 1.66-1.70 | 0.220-0.226 |

* **The whole-net compile was running eager.** It specialised on every bucket x text length x batch shape and hit
  dynamo's `recompile_limit` of 8 within 40 s of the launch. Compiling each block with `dynamic=True` keeps every
  bucket compiled. The decoder's depthwise conv sits outside the compiled half, because it recompiled per size.
* **32 px buckets padded 18% of every canvas.** Useful compute (real over canvas pixels) was 0.819 at 32 px and is
  0.965 at 8 px. Evals and samples keep 32 px canvases, so `L_S` stays comparable across the change.
* **Attention runs through flash varlen** (5f4feec). The boolean key mask kept SDPA off flash: 13.2 against 7.5 ms
  forward and backward at 2 x 4160 tokens. The text is left-padded and the null token follows it, so each row is
  two contiguous runs. On `best.pt` it matches the masked path within the eff-vs-math kernel noise.
* **Text padding was 8.3% of tokens**, since a batch pads to its longest caption (p10 36, p90 86 tokens). Bucketing
  by caption-length octile as well cuts it to 1.0%, and sizing each batch by its bin's longest caption gives +6.1%
  real pixels per token on 20k simulated draws (`LEN_BINS`).
* **Evals and saves are about 1.5% of wall time**, and the next batch is built on a CPU thread while the current
  one trains. Neither is worth changing.

## The 8-hour bench, and REPA's switch-off reversed (2026-10-25)

REPA's rho rule fired at -0.008 (step 115,442, 28,802 s). `best.pt` at that step and `last.pt` 7,200 s later were
both drawn on scene128 at CFG 3 and scored by `probes/bench.py`:

| checkpoint | pixel_ens | siglip | R@1 | R@5 | recall | precision |
|---|---|---|---|---|---|---|
| 2.5 h, raw weights, pre-review | 0.829 | 1.0 | 0.227 | 0.48 | 0.058 | 0.242 |
| 8 h, REPA just off | 0.726 [0.665, 0.785] | 0.999 | 0.461 | 0.80 | 0.112 | 0.547 |
| 10 h, REPA off for 2 h | 0.734 [0.668, 0.794] | 0.999 | 0.406 | 0.73 | 0.098 | 0.641 |
| 15 h (54,004 s), REPA off for 5 h, then back on for 2 h | 0.798 [0.743, 0.850] | 0.998 | 0.453 | 0.73 | 0.110 | 0.633 |

With REPA, the 5.5 h before the switch-off took pixel_ens from 0.829 to 0.726 and doubled R@1. In the 2 h without it,
pixel_ens did not move (+0.008 [-0.022, +0.042] paired) and R@1 fell 0.055. L_S was flat for 4 h: low t
improved 8% and stopped, while high t (layout) got 1% worse. HASTE's gradient angle was the wrong stop signal
for this model, at least at 10 h. The run resumed from `last.pt` with `REPA_RHO=-inf`, which keeps REPA on.

The samples follow their prompts and compose (a warrior, a framed window, a tower in a canyon). They are still
smeared fills and not pixel clusters, with no dithering and colours off any palette. SigLIP separates them from the
reals at 0.999.

At 15 h, pixel_ens is *worse* than at 8 h: +0.073 [+0.048, +0.098] paired, while R@1 recovered to 0.453. All of
the critic's eight surest fakes are flat fills in a pure saturated colour: a figure on magenta, and whole skies
and walls in key yellow, red and violet. That is the unnamed key the corpus taught on 6% of rows, plus the key
specks on another 13% (student-data-review.md). Measured, it is a part and not the whole: pixels within 40 of a key
colour are 4.2% of scene128's reals, 6.6% of the 8 h draws, 6.4% at 10 h and 7.2% at 15 h. Images more than 20% key are
7.0%, then 10.9%, 10.9% and 12.5%. The fix (`student.composite`, `repair`) is on the corpus the trunk resumes on.
It does not explain the regression: the next section does.

## Why 15 h was worse than 8 h, and the recipe that fixes it (2026-10-25)

**What the draws changed** (`probes/regress_stats.py best_9h repa_54k last_36k`, paired over scene128's 128 jobs,
with 10 h as the control). The 15 h draws are flatter (3x3 fill share +0.053 [+0.038, +0.069]; control +0.016),
more saturated (+0.038 [+0.024, +0.054]), lower in high-frequency energy (-0.012 [-0.021, -0.003]; control
+0.015) and use fewer colours (log -0.092 [-0.141, -0.046]). The key share did not move (+0.004 [-0.014, +0.025]).
The jobs that regressed most are the ones that gained chroma (rho +0.40), saturation (+0.36) and soft edges (+0.29)
and lost hf (-0.26). They are also the ones whose real image is busy (rho -0.37 against the real's flat share). A
CNN trained to tell the 8 h draws from the 15 h ones scored 0.39-0.48: there is no new artefact, just smoother
and brighter versions of the same pictures. That is what a wider average does to drifting weights. So the first
suspect was the EMA.

**The EMA is not it.** EDM2's power average keeps a window that is a fixed share of all training, about 11% at
sigma_rel 0.10. At 15 h that is 1.7 h, and it reaches back across REPA's return at 46.8k s. At t 0.6 its
predictions' hf fell 0.0105 below the raw weights', against 0.0007 at 8 h (`probes/student_guidance.py`). Every
checkpoint was drawn by `probes/student_swap.py` under the same prompts and noise and benched paired:

| arm | pixel_ens | vs 8 h EMA | vs 15 h EMA |
|---|---|---|---|
| 8 h, sigma 0.10 (best_9h) | 0.726 | -- | -0.073 [-0.098, -0.048] |
| 8 h, raw weights | 0.777 | +0.075 [+0.022, +0.131] | +0.003 [-0.048, +0.058] |
| 15 h, sigma 0.10 (repa_54k) | 0.798 | +0.073 [+0.048, +0.098] | -- |
| 15 h, sigma 0.05 | 0.763 | +0.061 [+0.030, +0.095] | -0.012 [-0.037, +0.015] |
| 15 h, raw weights | 0.738 | +0.049 [-0.011, +0.111] | -0.023 [-0.079, +0.035] |
| **15 h + 5,400 s WSD decay, raw** (cool) | **0.665** | -0.030 [-0.084, +0.027] | **-0.102 [-0.155, -0.046]** |

The narrow average and the raw weights recover at most a third of the gap, and neither is significant. The raw
weights did not regress at all: 0.777 at 8 h, 0.738 at 15 h. What changed is that averaging helped at 8 h
(-0.075 against raw) and stopped helping by 15 h. A constant LR keeps the iterate on its noise floor, and how much an
average of it is worth depends on where the floor happens to wander. The 8 h EMA was a good draw, not a level the
run later lost. The decay is what EDM2 paired its average with and what MiniCPM's WSD exists for: 1.5 h of LR
falling to zero gave the best checkpoint the run has made, past the 8 h one, and from weights that were no better
than 8 h's.

**The recipe.** The trunk stays at constant LR, REPA on, so it can always be resumed. It is never sampled for a
release. Every 6 h of train time a 5,400 s WSD branch forks off it, and the branch is the release and the number
quoted (`scratchpad/chain_cycle.sh`). Costs: a branch is 1.5 h of card per 6 h of trunk (25%), and it is a dead end,
because training on from a decayed checkpoint means rewarming the LR and losing the gain. What it buys: a release
that is at least as good as anything the trunk has passed, plus a trend that can be read, because each release is
compared with the last. The trunk's EMA says little about the samples, but its eval loss shows when it stalls (next section). A fixed
half-life EMA (EMA_HL) was written and removed unused: sigma 0.05 bought -0.012 [-0.037, +0.015], and nothing
supports a knob for it.

**What a release is.** The branch's raw weights, not its average. The cooldown's sigma 0.10 EMA scored 0.759
against the raw weights' 0.665, because the average still holds the pre-decay weights. At 8 h the order was the
reverse (sigma 0.10 0.726, 0.05 0.734, raw 0.777). **With the pref mix** (half of each draw from rows the refit
taste head puts at >= 3.5, `chain_coolpref.sh`): +0.007 [-0.033, +0.047] on scene128 against the plain cooldown,
equivalent within a third of the regression, and -0.039 [-0.082, +0.003] on pref128's high-pref reals. On pref128 that
is -0.069 [-0.129, -0.010] against the 15 h trunk, where the plain cooldown was -0.030 [-0.080, +0.020]. The mix
costs nothing measurable and leans toward what the owner rates, so the releases use it (`scratchpad/release.env`).


## A metric during training, and a cheaper release (2026-10-25)

The recipe above spends 25% of the card on branches and leaves the trunk with no number. Two things change that.

**The trunk's held-out loss is a metric, and it said the trunk had stopped.** `evaluate()`'s L_S uses fixed images and
fixed noise, so it moves only when the weights do, and it costs nothing. The mean eval loss went 0.1517 at 21,600 s,
0.1444 at 36,000 s, and then 0.1439-0.1447 at every eval to 54,004 s. That is five hours flat, with t = 0.95 getting
worse (0.1467 to 0.1478-0.1490). The 5,400 s decay took it to 0.1408 (0.1407 with the pref mix). That drop is half of
what the trunk gained between 6 h and 10 h. So the eval loss was not uninformative. It was the first sign of the
regression, five hours before the samples showed it. The noise floor at LR 2e-4 had caught up with the progress, and
from about 10 h the constant-LR trunk was either standing still or moving by less than its own jitter. This is the
river-valley picture (Wen et al. 2024, 2410.05192). A high LR still advances along the valley floor while it bounces
across the valley. Only a decay shows whether it advanced. A flat trunk loss does not say which.

**The options, ranked.**

1. *Shorter, sqrt-shaped eval cooldowns* (Hägele et al. 2024, 2405.18392). Their decays recover most of the gain in
   10-20% of the run, and 1 - sqrt beats linear. If 1,800 s does what 5,400 s did, the overhead is 8% instead of
   25%, or a reading every 3 h for the same 25%. The long decay is kept for releases that ship. `COOL_SQRT=1` in
   `probes/student.py`.
2. *Answer whether the trunk still moves.* Run the same short decay off 8 h and 15 h. If they tie, the 2e-4 trunk
   has stalled. Then the fix is a lower plateau LR (a step down to 1e-4, or a bigger batch through accumulation,
   which has the same effect on the noise floor) and not more hours at 2e-4. A lower LR also brings the trunk's
   loss and samples back to meaning something between decays. The cost is slower absorption of corpus changes.
3. *WSD-S* (same paper): keep training from the decayed checkpoint instead of the pre-decay one. The decay then
   counts toward the trunk and nothing is a dead end. The paper's 0.1-1.2B runs match tuned cosine with it. The
   risk is the rewarm. Our warmup reads the step count, so a resume jumps straight back to 2e-4. Test it on one
   release before adopting it.
4. *Averaging instead of decay* (SWA, EMA, PMA 2505.12082). Ruled out here by measurement. Sigma 0.05 and 0.10
   recovered at most a third of the regression, and the cooldown's own EMA was worse than its raw weights (0.759
   against 0.665).

**The gate** (`scratchpad/chain_gate.sh`) runs 1,800 s 1-sqrt decays off `repa_54k` (15 h) and `last_36k` (8 h) on the
repaired corpus, then resumes the cycle. g15 is benched against `cool_r`, which ran before the corpus repair, so the
corpus is a known confound. g8 is benched against g15. The two arms cost 1 h of card.

## Restarts with a falling peak, and WSD-S adopted (2026-10-25)

The owner asked whether a step schedule with restarts fits: decay to a floor, jump back up to a peak lower than the
last one, and repeat, to get the low-LR gain and escape local minima. The shape is SGDR's warm restarts
(1608.03983) with a decaying peak. The literature keeps half of it.

* *Not the minima.* Gotmare et al. (1810.13243) looked for the escape and did not find it. The river-valley account
  (2410.05192) fits our trunk's numbers better: the high-LR time advances along the valley, and a decay only shows
  how far it got. A restart brings the bounce back and keeps the advance.
* *Not the slow decay.* Cyclic cosine loses to WSD-S by 4e-2 loss at 0.6B in the same paper, and the authors trace it
  to the hours spent at middling LR, not to the spikes. WSD-S decays for about 10% of the run and jumps straight back
  to the same peak. At 0.1B and 25k steps plain WSD won, so a smaller model is the case where WSD-S can lose.
* *Rewarming costs something.* Ibrahim et al. (2403.08763) see a loss jump and some forgetting even when the data does
  not change, and recovery takes a while. That is the risk to watch in the release-to-release bench.
* *The falling peak* is option 2 above, applied once per cycle. It is right only if the trunk has stalled at 2e-4,
  which the gate's g8-against-g15 bench decides.

**What fits here** is the WSD-S half. Each release becomes trunk time instead of a dead-end branch, so nothing is
spent on the metric, and a release every 3.5 h costs what one every 6.5 h did. `REWARM_S` in `probes/student.py`
ramps the LR back up after a resume. Our decay goes to 0 and the paper's stops at 0.1x, and the warmup reads the step
count, so without the ramp a resume jumped from 0 straight to 2e-4. `scratchpad/chain_wsds.sh` runs it: 3 h at the
peak, a 1,800 s sqrt release with the pref mix, the release copied back as the trunk, and each release benched
against the last one and against `cool_r`. `scratchpad/release.env` is re-read each cycle, so the cooldown length
and `TRUNK_EXTRA="LR=..."` (the falling peak) change without a restart. There is no constant-trunk control arm. If
the releases stop improving, the fallback is the old constant trunk with branches.

## Guidance scale and noise-split sampling are not a lever (2026-10-25)

Before the cooldown result, two sampling-side fixes for the 15 h regression were queued: a lower CFG, and splitting
the trajectory between checkpoints (one checkpoint above a noise level, the other below it, `s<hi>hi_<lo>lo_<t%>`).
All arms were drawn on `scene128` and scored by `probes/bench.py` on the CPU (`scratchpad/chain_bench.sh`).
Pixel_ens is the pixel discriminator's AUC, so lower is better, and the brackets are paired 95% bootstrap intervals.

| arm | pixel_ens | vs `repa_54k` (15 h, CFG 3) | vs `cool_r` (5,400 s cooldown) |
|---|---|---|---|
| CFG 1, 15 h | 0.818 | +0.036 [-0.038, +0.106] | +0.138 [+0.041, +0.228] |
| CFG 2, 15 h | 0.790 | -0.010 [-0.060, +0.038] | +0.092 [+0.011, +0.169] |
| CFG 2.5, 15 h | 0.781 | -0.007 [-0.040, +0.026] | |
| CFG 1, 8 h | 0.764 | -0.015 [-0.094, +0.058] | |
| CFG 2, 8 h | 0.706 | -0.073 [-0.126, -0.024] | +0.030 [-0.049, +0.108] |
| best split (8 h above t 0.85, 15 h below) | 0.773 | +0.004 [-0.027, +0.035] | |
| worst split (15 h above t 0.85, 8 h below) | 0.734 | -0.054 [-0.087, -0.018] | |

CFG 2 on the 8 h checkpoint ties `best_9h` at CFG 3 (-0.000 [-0.055, +0.050]), so guidance scale moves nothing
within ±0.05, which is half of what the cooldown bought. Lower guidance hurts the 15 h checkpoint. No split beats
the better of its two checkpoints alone. SigLIP stays at 0.998-1.000 on every arm. The regression was in the
weights, as the cooldown section found, and no sampler change gets it back. CFG 3 stays the default, and the
split sampler is not built.

## The 1 h gate: a 1,800 s release is enough, and the trunk has stalled at 2e-4 (2026-10-25)

`scratchpad/chain_gate.sh` cooled off 15 h and off 8 h with a 1,800 s 1-sqrt decay and the pref mix, then benched both
on `scene128`.

| release | pixel_ens | against |
|---|---|---|
| g15_r (1,800 s off 15 h) | 0.682, best yet | `cool_r` (5,400 s off 15 h) -0.014 [-0.057, +0.032]; `repa_54k` -0.116 [-0.171, -0.057] |
| g8_r (1,800 s off 8 h) | 0.691 | g15_r +0.009 [-0.032, +0.049]; `best_9h` -0.035 [-0.089, +0.020] |

The short sqrt decay costs 0.0025 of held-out loss (0.1433 against 0.1408) but nothing on the bench: its interval
excludes a loss worse than +0.032, a third of what the decay itself buys. It stays as the release, at a third of the
card. g8_r against g15_r has the interval [-0.032, +0.049], with loss 0.1432 against 0.1433. So the seven hours from
8 h to 15 h at 2e-4 bought nothing a cooldown can reveal. That is the stall the falling peak was gated on, and
`release.env` now carries `TRUNK_EXTRA="LR=1e-4"` from cycle 2. Cycle 1 read the file before the edit and runs at
2e-4, which makes it the same-peak WSD-S control for cycle 2's step-down.

## WSD-S cycle 1 at 2e-4: no gain on scenes, a gain on the owner's taste (2026-10-25)

Cycle 1 resumed from g15_r, ran 3 h at the 2e-4 peak, and released through the same 1,800 s sqrt pref-mix cooldown
(w1_r, held-out loss 0.1423).

| release | bench | pixel_ens | against |
|---|---|---|---|
| w1_r | `scene128` | 0.711 | g15_r +0.029 [-0.007, +0.063]; `cool_r` +0.015 [-0.029, +0.060] |
| p_w1_r | `pref128` | 0.657 | `p_cool_r` -0.050 [-0.094, -0.006] |

On scenes the cycle bought nothing: the interval allows a gain of at most 0.007 and leans towards a loss. On the
owner's 4-5 held-out set it beats `cool_r` by 0.050, which excludes zero. Two cooldowns through the pref mix (g15_r
then w1_r) seem to move the model towards what the pref set rewards, and away from the scenes. This is my reading, and
nothing tested it. SigLIP is 0.998-1.000 on both. So the same-peak control repeats the gate's finding that 2e-4 has
stalled, and cycle 2 at 1e-4 is the test of the step-down.

Cycle 2's trunk died at its first new bucket shape in Inductor's mix-order reduction (`CantSplit` on a symbolic
range), before it saved anything. `COMPILE=blocks` now turns that pass off, and the chain restarted at cycle 2 from
the w1_r weights (`I0=2 S=68400 prev=w1_r`).

## The deploy palette finish is now worth 0.15 of pixel_ens, and SigLIP is the whole gap (2026-10-25)

A correction first. `bench.py`'s table row prints the single-seed `pixel` AUC, not `pixel_ens`, and I had copied it
under the `pixel_ens` heading. The two tables above now carry the ensemble (g15_r 0.682 where I wrote 0.654). Every
paired delta was already read on the ensemble (`--diff` pairs `scores.npz`'s `pixel`, which is the ensemble's
scores), so no verdict moves.

When the student was an hour old, `probes/student_pal.py` (k-means in Oklab at the prompt's colour budget, nearest,
Potts 0.006/0.0015, chroma x0.8) bought nothing: 0.806 -> 0.811 (student-architecture.md). On g15_r, with the same
128 samples and on CPU:

| arm | pixel_ens | SigLIP | named | dither |
|---|---|---|---|---|
| g15_r raw | 0.682 [0.613, 0.748] | 0.997 | 1.000 | -0.322 |
| + palette, Potts, chroma x0.8 (g15_pal) | 0.529 [0.462, 0.604] | 0.996 | 0.797 | +0.445 |
| + palette, Potts, chroma x1 (g15_pal1) | 0.644 [0.574, 0.712] | 0.997 | 0.856 | +0.448 |

The finish is -0.153 [-0.256, -0.053] paired against raw, and chroma x0.8 is -0.115 [-0.220, -0.015] of it (paired
against x1). So the student oversaturates the way Iris at CFG 3 does (TODO 168), and the palette alone is worth
about 0.04. Finished, the pixel critic is within reach of its real-vs-real floor (0.43 [0.33, 0.53] at n = 64,
§ 14jx). SigLIP does not move: 0.996 means it still separates almost every image. Each release from here is scored
raw and finished. What SigLIP reads is in the samples themselves. They have the layout, palette and colour of
scenes, but their objects do not hold together: a dog in a raincoat is a yellow column, and a warrior is a scatter
of armour-coloured shards. Composition and object coherence are what is left, and no finish touches them.

## WSD-S cycle 2 at 1e-4: a tie again, so the trunk has stalled on the bench (2026-10-26)

Cycle 2 used a 1e-4 peak, half of cycle 1's. Held-out loss fell all through it: 0.1423 at w1 and 0.1371 at the
end of the trunk, then 0.1365 at the release. The bench did not follow:

| release | scene128 pixel_ens | SigLIP | pref128 pixel_ens |
|---|---|---|---|
| g15_r (gate) | 0.682 [0.613, 0.748] | 0.997 | - |
| w1_r (2e-4) | 0.711 [0.643, 0.776] | 0.998 | 0.657 |
| w2_r (1e-4) | 0.706 [0.639, 0.767] | 0.996 | 0.700 |

Paired, w2_r is -0.005 [-0.039, +0.030] against w1_r and +0.010 [-0.028, +0.048] against `cool_r`. Pref128 is
-0.006 [-0.054, +0.039] against `p_cool_r`. SigLIP moved -0.003 [-0.006, -0.001]: real, but measured from 0.999
down to 0.996. Three releases, 15 h of trunk between them, each tie at +-0.04. The flow loss still buys a lower
number and no longer buys a better sample on either critic. That is the stall cue this recipe named for the next
lever. Cycle 3 keeps the card busy while autoguidance is tested and the adversarial stage is written.

## Autoguidance on g15_r: no arm helps SigLIP, which is what it was for (2026-10-26)

Autoguidance (Karras et al. 2024) puts a weaker copy of the model in CFG's unconditional slot, so the guidance pushes
away from that copy's errors rather than from the unconditional image. The claim is better composition at the same
fidelity, which is SigLIP's gap. `GUIDE=CKPT[:W]` in `probes/student_swap.py`, the guide's EMA, 50 steps, scene128:

| arm | guide | CFG | pixel_ens | SigLIP |
|---|---|---|---|---|
| g15_r (plain CFG 3) | - | 3 | 0.682 [0.613, 0.748] | 0.997 |
| ag9_2 | best_9h (115k steps) | 2 | 0.604 [0.535, 0.676] | 1.000 |
| ag9_3 | best_9h | 3 | 0.755 [0.698, 0.815] | 1.000 |
| ag36_2 | last_36k (153k steps) | 2 | 0.627 [0.558, 0.698] | 1.000 |

Paired against g15_r, pixel is -0.078 [-0.174, +0.010] for ag9_2, +0.073 [+0.005, +0.144] for ag9_3 and -0.055
[-0.144, +0.033] for ag36_2. SigLIP moved +0.002 to +0.003, each interval just clear of zero, so every arm is
slightly worse on the critic it was meant to fix. At CFG 2 the pixel side may gain about as much as deploy's
palette finish gains, but the bound includes zero. The palette-finished arms did not run: the chain piped
`student_pal` into `tail -0`, which killed it with a broken pipe. Autoguidance is not the lever for object
coherence here. Our weak nets are earlier checkpoints of the same run, and those share the strong net's object
errors, so pushing away from them does not push toward coherent objects. The next lever is adversarial post-training.

## The palette finish's Potts weight, refitted to the student's speckle (2026-10-26)

Deploy's Potts weight of 0.006 was fitted to Iris. On w2_r it leaves 7.9% of pixels whose colour matches none of their
four neighbours. Scene128's reals have 4.7% (quartiles 0.007 / 0.017 / 0.032), and the student's finished samples
have quartiles 0.026 / 0.037 / 0.071. The extra is visible as a contour speckle over flat skies. The k-means and nearest
step alone leaves 17%. Raising the weight to 0.024 brings the mean to 4.7%, and 0.048 brings it to 2.8%. Against the
pixel critic (`POTTS=` in `probes/student_pal.py`, chroma x0.8 kept):

| finish on w2_r | pixel_ens | SigLIP |
|---|---|---|
| raw | 0.706 [0.639, 0.767] | 0.996 |
| Potts 0.006 (deploy) | 0.605 [0.538, 0.673] | 0.996 |
| Potts 0.024 | 0.591 [0.525, 0.661] | 0.997 |
| Potts 0.048 | 0.583 [0.514, 0.654] | 0.997 |

The finish is -0.101 [-0.193, -0.011] against raw. Paired against 0.006, 0.024 is -0.013 [-0.051, +0.025] and 0.048
is -0.022 [-0.064, +0.018]. Both ties are bounded at about half of what the finish itself is worth. The critic is
nearly blind to this speckle, so the choice falls to the statistic and the eye: 0.024 is the default.

## ADT-style adversarial post-training: two collapses, both from the critic's heads (2026-10-26)

`ADV=1` (`probes/student.py`, `scratchpad/chain_adv.sh`) samples a sub-batch along the 16-step deploy path at CFG 3.
Each sample starts image-to-image from a point drawn uniformly on that path, and the gradient reaches one step through
detached carries (ADT, 2504.11423). Frozen DINOv3-B is the critic, with a head on each of layers 3, 6, 9 and 12, a
hinge loss, and the flow loss kept. Both runs started from w2 and were benched at 16 steps against w2 at 16 steps:

| run | what changed | train | pixel_ens | SigLIP |
|---|---|---|---|---|
| w2_16 | - | - | 0.770 [0.708, 0.826] | 0.998 |
| adv1 | loss weight 0.1 | 1 h | 0.999 [0.998, 1.000] | 1.000 |
| adv2 | grad-norm ratio 0.1 | 30 min | 0.920 [0.883, 0.951] | 1.000 |

adv1's samples collapsed to orange and blue vertical stripes. The logged ratio explained it: the adversarial gradient
was about 960x the flow loss's, so a weight of 0.1 still left it 96x larger, and clipping the sum to norm 1 handed it
every step. adv2 held it at a tenth of the flow gradient (VQGAN's adaptive weight). Its samples lost their detail
instead: smooth blobs under a regular dot lattice on DINOv3's 16 px patch grid, which is the classic adversarial
pattern for a ViT. The held-out loss did not move in either run (0.1365 -> 0.1382 and 0.1365). The damage is on the
CFG 3 path, which the flow loss never sees, so it gives no warning.

In both runs the discriminator separated every real from every fake within 100 steps and stayed there (hinge loss 0).
Its gradient then points at whatever moves DINOv3's features, not at a better picture. The heads were bare MLPs on raw
hidden states. Intermediate ViT layers carry a few channels of huge magnitude, which a small head can separate on
trivially, and that is also where a 960x gradient comes from. Projected GAN and StyleGAN-T normalise both sides: the
features in, and the heads with spectral norm. adv3 adds both and changes nothing else.

**adv3 and the control: it is the signal, not the plumbing.** adv3 added LayerNorm and spectral norm to the heads.
That cut the logged ratio from about 960 to between 7 and 108. But the discriminator still sat at hinge loss 0 for
most of the run, and the bench did not move: 0.924 [0.886, 0.955], +0.154 [+0.111, +0.199] against w2_16. adv0 is the
same run with `ADV_W=0`: every line of the ADV code runs and the critic trains, but no adversarial gradient reaches
the student. It came out at 0.803 [0.747, 0.857], +0.033 [+0.008, +0.058] against w2_16, so 30 min at 3e-5 off the
trunk's last weights costs a little on its own. The adversarial gradient costs about 0.12 more than that. A frozen
feature critic that separates every sample from the first hundred steps cannot pull this student toward the reals.
Its gradient is a feature-space exploit. ADT starts from a model whose samples are already close to the data, and
ours separate at SigLIP 0.996. The teacher has to judge the student's own samples by score, not by a classifier, which
is DMD2. ADV stays in the code, off by default.

## DMD2 with Iris as the real score: it moves the samples, toward Iris's saturation (2026-10-26)

DMD2 ([arXiv 2405.14867](https://arxiv.org/abs/2405.14867)) replaces the classifier with two scores. Iris-LoRA
(`iris_scene_k2_tmu1`) is the real score, forward only, through the K = 2 bridge at CFG 3. A copy of the student is
the fake score, trained on the student's own 16-step CFG 3 samples at 5 updates per generator step. The generator's
gradient is (fake x0 - real x0), normalised as in DMD. It is mixed in at half the flow loss's gradient norm,
as ADV's was, and the flow loss stays on as the anchor (`DMD=1`, `scratchpad/chain_dmd.sh`). The kill-gate
(`probes/dmd_gate.py`) put Iris at 6.19 GB resident. With the student, the fake copy, CPU EMAs and activation
checkpointing, a step is 0.83 s at a 9-11 GB peak and 100% card.

dmd1, 1 h off w2 at 3e-5, against w2_16 (raw, 16 steps, CFG 3):

| | pixel_ens | SigLIP | recall | R@1 |
|---|---|---|---|---|
| w2_16 | 0.750 | 0.998 | 0.152 | 0.414 |
| dmd1_r | 0.793 | 0.999 | 0.099 | 0.336 |

The paired difference is +0.055 [-0.006, +0.116] on pixel and +0.001 on SigLIP. The ADV_W=0 control cost +0.033
for half an hour at the same LR, so on the critics DMD did nothing either way. The held-out loss did not move
(0.1365 -> 0.1365). The samples did change, though, and by more than any earlier post-training: more saturation and
contrast, posterised shading, and on one sample vertical stripes. Recall and R@1 fell, which is the mode-seeking
that DMD's reverse KL predicts. The saturation has a known source. Iris's own CFG 3 samples carry 1.4-1.5x the
reals' Oklab chroma, and saturation is what the pixel critic reads
([detail-without-a-fight](detail-without-a-fight.md)), so a CFG 3 real score hands the student Iris's
overshoot. DDO's LoRA is the one whose optimum is the data at low guidance. dmd2 uses it as the real score at
CFG 1.5 and changes nothing else.

## The trunk never stalled: the SigLIP probe was saturated (2026-10-26)

bench.py's siglip column is a cross-validated linear probe on 128 fakes against 128 reals in 1,152 dims. Every
student arm sits at 0.996-1.000 on it, so it can only say "separable", never "closer". The w1/w2 "tie" that paused
the WSD-S chain was read off it and the pixel CNN. `probes/semgap.py` measures the distance instead: KID (cubic
polynomial MMD, unbiased) of an arm's SigLIP vectors against the bench's 2,048 reference reals. The bench's own
128 reals score -0.00, and the number has no ceiling. It is now a bench column, and `--diff` pairs it.

| arm | train h | KID x1000 |
|---|---|---|
| best_9h (EMA) | 8.0 | 0.24 [0.23, 0.28] |
| g15_r | 15.5 | 0.21 [0.19, 0.24] |
| cool_r | 16.5 | 0.19 [0.18, 0.22] |
| w1_r | 19.0 | 0.18 [0.17, 0.21] |
| w2_r | 22.5 | 0.16 [0.15, 0.18] |
| dmd1_r / dmd2_r (1 h DMD off w2) | | 0.25 / 0.26 |
| Iris k1 / k2 / tmu1 / DDO r1 | | 0.10 / 0.07 / 0.06 / 0.03 |

Paired against g15_r on the same prompts and noise, w2_r is -0.052 [-0.067, -0.035], and w1_r is -0.030
[-0.046, -0.013]. That is about -0.054 per doubling of train time. If the trend holds, the student reaches Iris k1
around 45 h and tmu1 after one or two more doublings. "Keep training" is the reading, and the chain resumes.

The same re-read changes the following verdicts.

* **DMD made the samples worse, not tied.** It lost 0.06-0.07 KID in one hour, consistent with the oversaturation
  the dumps showed. DMD on the student is closed: at our throughput (4,300 samples/h against SD1.5 DMD2's ~82M)
  it can only drift.
* **Autoguidance is worse** (ag9_2 / ag36_2 0.31, ag9_3 0.40, against g15_r's 0.21).
* **CFG: higher is better up to the highest tried.** On 54k it was CFG 1 0.35, 2 0.26, 2.5 0.24. On the 8k
  pretrain, CFG 4.5 was 0.37 against CFG 3's 0.40. Iris DDO goes 1.5 0.06 -> 2 0.04 -> 3+ 0.03. The student has
  never been benched above CFG 3 on the corpus trunk.
* **EMA is worth a lot early** (w8 0.35 raw -> 0.24 EMA; w54 0.29 -> 0.22). It is worth less after a cooldown
  (cool_r 0.19 against cool_e1 0.21).
* The pref mix (coolpref_r 0.18 against cool_r 0.19), the palette finish (w2_pal 0.16), the Potts weight and the
  hi/lo-t swaps all tie, so these verdicts stand.

The gap left is semantic, and it scales with native size. Across w2_16's prompts, the SigLIP decision rises with
side (rho 0.26), and the 496 px and 368x240 samples are paint with no objects in them. Iris holds those prompts
together. The accelerators with a measured multiplier at this model size are:

* **REG** ([arXiv 2507.01467](https://arxiv.org/abs/2507.01467)): one extra token, the noised class token of the
  REPA encoder, denoised jointly. On SiT-B/2 at 400K it is 15.2 FID against REPA's 24.4, and it adds under 0.5% of
  the FLOPs. Our REPA forward already computes DINOv3's CLS every step.
* **ReDi** ([arXiv 2504.16064](https://arxiv.org/abs/2504.16064)): PCA'd DINO patch features diffused jointly
  with the image, 6x faster convergence than REPA on SiT-XL.
* **PixelDiT2** ([arXiv 2609.24919](https://arxiv.org/abs/2609.24919)): frozen DINOv3 on x_t at every step,
  through spatial AdaLN. It is the largest gain of the three, but it adds an encoder pass to each of the 16 deploy
  steps.

REG is the cheapest of these, so it runs first, as a paired arm against the plain w3 cycle. Both arms start from
w2 and get the same train time, judged on KID.

## The train loop audited, and the bench read whole (2026-10-26)

**dmd3 was stopped 30 min short of its end.** It was the third arm of a direction that two arms had already
closed (dmd1 0.25, dmd2 0.26 KID against w2_r's 0.16), so its bench could only confirm the verdict. The card went
to the CFG sweep instead.

An audit of `probes/student.py` for anything that confounds learning found two bugs (ff7374c).

* **The flip moved the picture.** `make()` puts each picture top-left on a canvas rounded up to 8 px. The flip
  mirrored the whole canvas, so a flipped picture sat at x = W - w: off RoPE's origin, where the sampler always
  puts it, and by a sub-patch phase whenever w is not a multiple of 8. That is 7 in 8 flipped scenes, or about
  40% of all training draws. The model was learning a second, shifted grid phase that it never samples. `mirror()`
  now flips within the picture. Every release up to w2 trained with the bug, so the first arm without it is reg3 /
  w3.
* **The sampler's last step stopped short of x.** Euler divided by `t0.clamp(min=0.05)`, so a step from t0 < 0.05
  to 0 landed at (t0/0.05) of the way to x and kept the rest of that step's noise. Under the size shift, t_last
  falls below 0.05 for every picture under about 666 px at 50 steps, which is every 50-step arm benched so far.
  It also hits pictures under about 63 px at 16 steps. On scene128 at 16 steps, t_last is >= 0.07, so the deploy
  path never hit it. On a CPU check of 8 scenes at 16 steps, the clamp changes nothing. The w2 raw x-prediction is
  itself 51% micro-steps (neighbours 1-4 levels apart, against the reals' 3%) and has 10.9k colours (reals 800).
  That noise is what a continuous regressor does to a discrete medium, and the palette finish exists for it.
  `chain_wsds.sh` re-swaps w2 as `w2_r2` under the fixed sampler before w3 is paired with it.

The rest of the loop checked out:

* The v-loss is from the x-prediction, weighted by 1/t^2 and capped at t 0.05.
* The size-shifted t matches `schedule()`.
* REPA's target is the flipped canvas, and the CFG drop is the null token alone.
* TREAD's prefix carries REG's token, the EMA follows EDM2, and the warmup/cooldown/rewarm factors resume from
  state.

**The bench was never one number. The decisions were.** `probes/bench.py` already scored eight columns. Each one
can fail in a way the others catch:

| column | reads | blind to |
|---|---|---|
| `pixel_ens` | a 5-seed CNN on the pixels: the simple, local real/fake tells | meaning |
| `siglip` AUC | a linear probe on SigLIP vectors | saturated (0.996-1.000 for every student) |
| `kid` | SigLIP-space distribution distance (semgap) | pixel tells: ±2 levels of speckle moves SigLIP little |
| `named` | a logistic regression on critic_why's 10 named statistics (isolated pixels, colours, softness, dither, ...) | anything not named |
| recall / precision | PRDC in SigLIP space | pixels |
| `R@1` | the prompt's own sample retrieved among 128 by text-image cosine: prompt following | quality |

`--diff` now pairs `named` and R@1 beside pixel_ens, siglip and KID. The named stats are where the raw student fails
hardest. w2_r has isolated pixels at 0.95 against the reals' 0.03 and log colours at 9.6 against 3.5, so named sits
at 1.000. The deploy finish brings named to 0.786 and pixel to 0.578 (w2_pal). That is why the release bench now
also scores the deploy path (`w<i>_dep`: 16 steps plus `student_pal.py`) beside the raw 50 steps. KID tracks
meaning, and the deploy arm's pixel and named AUCs track whether the result looks drawn. Once KID stalls, the AUCs
on the deploy arm are the question.

During training, each eval now prints critic_why's isolated, log_colours, soft and dither for the 8 look samples
beside their reals (`px`, [generated, real]). It also logs the pre-clip gradient norm, because a norm that always
exceeds 1 is a lower learning rate than the one configured.

**CFG 4.5 against 3 on w2 (50 steps, raw):** KID ties at -0.005 [-0.015, +0.006]. R@1 rises 0.51 -> 0.57 and
recall rises 0.172 -> 0.188, but pixel_ens worsens by +0.073 [+0.046, +0.100]. Higher guidance follows the prompt
better and draws worse pixels before the finish. One column alone would have called it either way.

**Through the palette finish (the deploy path), against w2_pal at CFG 3:**

| arm | pixel_ens | KID | named | R@1 |
|---|---|---|---|---|
| CFG 4.5 | +0.022 [-0.045, +0.091] | -0.010 [-0.021, +0.001] | +0.028 [-0.006, +0.067] | +0.070 [-0.008, +0.148] |
| CFG 6 | +0.061 [-0.015, +0.142] | **-0.022 [-0.035, -0.010]** | **+0.047 [+0.007, +0.092]** | +0.086 [+0.000, +0.172] |

The finish absorbs most of the raw pixel cost. CFG 6 buys a real KID gain and is borderline on prompt following,
but its named statistics get measurably worse. CFG 4.5 leans the same way on meaning and prompts with no
significant cost on any column, so 4.5 is the deploy guidance. The chain keeps benching at CFG 3, so the release
trend stays comparable.

**REG's first steps:** its token loss starts at 140 (a fresh head) and settles at 2-11 by step 500. At REG_W 0.03
it contributes 0.07-0.3 against a flow loss of about 0.2, with the pre-clip gradient norm at 1-4. Both terms are
v-losses at the paper's λ, so this is the arm as specified. The plain w3 cycle's gradient norm is the reference
for whether the clip is now biting harder.

**Reads fixed before the reg3 bench (2026-10-26).** Paired cycle gains so far are -0.030 (w1 vs g15) and about -0.022
(w2 vs w1) KID, with a paired CI half-width of about 0.016, so a fourth cycle is expected at -0.010 to -0.020: at
the detection floor. reg3_r vs w2_r mixes the cycle, REG and the two loop fixes, so it can only say "the arm is not
broken". Credit goes to REG only through reg3_r vs w3_r at equal train time, and to the clamp fix only through
w2_r2 vs w2_r (same weights). Decisions, on KID plus named and R@1 together:

| reg3_r vs w2_r | then |
|---|---|
| KID < -0.015, named and R@1 not worse | expected. Wait for w3_r; REG stays if reg3_r beats w3_r by -0.010 or more |
| tie, CI inside +-0.015 | bounded tie (a tenth of the 0.16 gap to the reals). If w3_r also ties w2_r, the chain has stalled on KID too: stop cycling, move to the next lever |
| KID or named worse (CI clear of 0) | read w2_r2 first. If the clamp fix alone moves it, the bench compares two samplers, so re-bench w2 with the fix as the reference. Otherwise drop REG and keep w3 plain |
| NaN, Traceback, or samples collapsed | the w2 release is untouched. Fix and resume w3 from it |

Once KID stalls, the pixel_ens AUC on the deploy path is read again for confounds that embeddings miss.

**reg3 read (2026-10-26): REG is dropped.** reg3_r vs w2_r: KID **+0.032 [+0.015, +0.049]** (0.192 against 0.160),
pixel_ens +0.033 [-0.010, +0.075], SigLIP tied, precision 0.586 against 0.750. Per-t eval losses at release tie w2's
(L@0.5 0.0202 vs 0.0200, L@0.9 0.1021 vs 0.1027), so the cost is in what the samples cover, not in the denoising loss.
The clamp fix alone (w2_r2, the same weights) is -0.003 [-0.005, -0.000] KID, so the bench did not move under the
sampler change, and the "worse" row applies: drop REG and keep w3 plain. The chain was stopped at 12:00 for the owner
before w3 began and during w2_dep's palette finish. Resume with
`./gpu-job.sh chain-w3 env PYTHONPATH=. I0=3 S=81000 prev=w2_r sh scratchpad/chain_wsds.sh`, which redoes w2_dep, because it has no
score.json, and then trains w3 from the w2 release in `student/wsds`.

**w3 read (2026-10-26): the chain has stalled on KID, and cycling stops.** w3 released at 93,600 s (step 416,954).
* w3_r vs w2_r2 (both under the fixed sampler, 50 steps, CFG 3): KID **+0.013 [-0.000, +0.031]** (0.172), the
  pixel critic -0.033 [-0.074, +0.010], SigLIP tied at 0.996.
* The deploy path (16 steps plus the palette finish), w3_dep vs w2_dep: KID +0.023 [+0.004, +0.044].
* On pref128, p_w3_r vs p_cool_r: KID -0.025 [-0.039, -0.011]. w3 is still ahead of the 15 h gate.
* The per-t eval loss moved 0.13609 → 0.13532 over the 10,800 s cycle. L@0.9 is 0.1023, against w2's 0.1027.

By the table above, a tie with w2 means stop cycling and move to the next lever. The predicted gain was -0.010 to
-0.020, and the measurement puts it at +0.013, with the CI excluding anything better than 0.000. The chain was
stopped as w4 began, before its first checkpoint, so `student/wsds/last.pt` is the w3 release. The next levers are
the free draw levers on w3 (time-budget.md § A), then the order there.
