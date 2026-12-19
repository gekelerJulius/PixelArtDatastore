# Coarse to fine, part 2: G10 to G10f: flow on the 2 px map (2026-11-11 - 11-12), part 2

previous: [Coarse to fine, part 2: G10 to G10f: flow on the 2 px map (2026-11-11 -
11-12)](01-coarse-to-fine-part-2-g10-to-g10f-flow-on-the-2-px.md) · part 2 of [Coarse to fine, part 2: G10 to G10f: flow
on the 2 px map (2026-11-11 - 11-12)](../2-g10-to-g10f.md)

It warm-starts from G10c's last weights (every shape that fits; the self-condition columns of the input start at zero,
so the first step is G10c's trunk) and runs 24 h on the 30-min clock. Expect it to pass G10d's 10-min FD32 (79.7) by
the 40-min eval, since the trunk is not starting from zero, and to cross G10c's 43.1 at cfg 2 inside 3 h. Next: if it
keeps falling, let it run; a flat curve past 6 h means the floor is not length, and the next lever is the 1 px
whole-scene draw (no G9 hop, no window).

**What could still stop G10e learning the data** (review 2026-11-12, the `weakness-review` skill's first run):

1. *The finish is almost never trained.* SD3's logit-normal at shift 3 puts 0.64% of training steps above t = 0.8,
   0.048% above 0.9 and 0.0023% above 0.95, while the 50-step sampler takes 3 of its steps from t > 0.8, and the last
   of them is the hard argmax that places every pixel. At t = 0.9 the input still carries 0.1 of noise against palette
   colours 0.125 apart in L, so single-pixel choices are made there, on a few hundred training examples a run: the
   speckle both sheets show is where that would appear. Shift 3 was chosen for SD3's 1024 px latents, where the clean
   end is redundant; on a 2 px cell map it is the detail. Fix: a mixture, e.g. 80% the current density and 20% uniform
   t (or shift 1, which gives t > 0.8 8.3%), keeping the sampler grid; card check first - held-out CE by t bin on G10e's
   10-min weights, which says how much of the loss sits at the unseen end. Cost: one line, warm-startable.
2. *EMA 0.999 is a 693-step (4 min) average on a 24 h run.* It washed G10c's init out, which was the reason, but over
   ~250k steps it is close to the raw weights, whose evals wander +-7 FD32. EDM2's post-hoc EMA keeps a short and a
   long average and picks after the run; here, a second EMA at 0.9999 (7k steps), updated every 10 steps on the CPU so
   the card's 11.7 GB does not move, saved beside the first. Cost: ~10 lines, needs a restart of G10e (40 min lost).
3. *The caption is still barely read* (G10d held-out CE 1.895 against 1.912 shuffled, 1%): already written up with its
   options (`docs/generation/conditioning-text.md`); G10e's held-out gap is the yardstick, nothing new to build until
   it is read at 3 h.

Looked at and cleared: the pointer's keys share cross-attention's palette embedding (slot id included, which is what a
present slot needs); self-conditioning matches between train (no-grad E[x1], softmax) and the sampler (its previous
step's, softmax except the last); geometry's Fourier range covers [0, 1] at 1/256 resolution; best.pt chosen on the
EMA's CE rather than FD32 is fine while the CE falls. Settled before and not raised: constant LR, 2x2 folding, palette
floor, whole-scene bench, the G9 hop.

Owner's answers: point 1 measure then fix, point 2 in the same restart. The check (`scratchpad/g10e_tbins.py`, G10e's
raw weights at 10 min, 1,459 held-out windows, self-conditioned):

| t | CE | model's a wrong | nearest colour of x_t / t wrong |
|---|---|---|---|
| 0.0-0.1 | 2.04 | 0.728 | 0.906 |
| 0.5-0.6 | 1.19 | 0.457 | 0.817 |
| 0.7-0.8 | 1.07 | 0.447 | 0.691 |
| 0.8-0.9 | 1.05 | 0.446 | 0.533 |
| 0.9-0.95 | 1.09 | 0.470 | 0.323 |
| 0.95-1.0 | 1.05 | 0.443 | 0.102 |

Confirmed: the loss stops falling at t 0.7, and above 0.9 the model's colour is wrong for 44-47% of cells where its own
input's nearest colour is wrong for 10-32%. The trunk never learned to read a nearly clean input, so the sampler's last
steps re-pick pixels the noise had already settled - the speckle. (10-min weights; G10c's trunk was trained on the same
shift.) G10e resumed from that save (same clock, optimiser and data) with `TMIX=0.2` (t > 0.9 on 2.0% of steps, 40x)
and `EMA2=0.9999` evaluated beside the fast EMA. Expect the >0.9 rows to fall below the nearest-colour column within
an hour, `isolated` and `dither` to leave the top of the stat gap, and FD32 to drop below the 38.6 of the 10-min raw
eval. Next: if the high-t error falls but FD32 does not, the speckle was not the finish and the next lever is layout
(the whole-scene draw); if neither falls, the trunk lacks capacity at that end and the fix is to make the input read
directly (a skip from x_t's nearest colour into the logits).

Every eval from the 40-min save on also prints a `t-bins` line (owner, 2026-11-12): the same check, cut down to 256
held-out windows, run on raw, EMA and EMA2. For each band from t 0 it shows the model's a-wrong rate and its input's
nearest-colour a-wrong rate. A band where the first number stays above the second is under-trained. It tells us when to
move `TMIX`/`SHIFT` by hand or switch to adaptive t sampling. The run restarts from the 40-min save to pick this up
(`scratchpad/queue9.sh`). Settings are unchanged, so nothing is lost but the restart.

**G10e at 40 and 70 min** (`TMIX=0.2`, `EMA2=0.9999`; suite at cfg 1, held-out CE with the shuffled-caption control):

| min | weights | stat_gap | worst | named_auc | cooc_tv | FD32 | held-out | shuffled |
|---|---|---|---|---|---|---|---|---|
| 40 | raw | 1.003 | dither | 0.730 | 0.291 | 40.96 | 1.2124 | 1.2282 |
| 40 | ema | 0.568 | soft | 0.747 | 0.205 | 42.62 | 1.1470 | 1.1631 |
| 40 | ema2 | 1.354 | dither | 0.809 | 0.372 | 38.45 | 1.2713 | 1.2857 |
| 70 | raw | 0.835 | isolated | 0.743 | 0.215 | 37.95 | 1.1591 | 1.1768 |
| 70 | ema | 0.543 | soft | 0.723 | 0.189 | 42.27 | 1.1113 | 1.1294 |
| 70 | ema2 | 1.869 | dither | 0.885 | 0.312 | 41.45 | | |

The 70-min t-bins (model / snap a wrong):

| t | 0.0 | 0.5 | 0.8 | 0.9 | 0.95-1.0 |
|---|---|---|---|---|---|
| raw | 0.71/0.91 | 0.37/0.83 | 0.26/0.54 | 0.24/0.32 | **0.23/0.09** |
| ema | 0.69/0.91 | 0.35/0.83 | 0.22/0.54 | 0.19/0.32 | **0.17/0.09** |
| ema2 | 0.70/0.91 | 0.38/0.83 | 0.29/0.54 | 0.27/0.32 | **0.28/0.09** |

The TMIX restart worked where it was aimed: the 0.9-0.95 band is now below its snap (0.19 against 0.47 at 10 min) and
the top band halved (0.44 -> 0.17). It did not close: above t 0.95 the EMA is still wrong twice as often as its own
input snapped, and its error is flat from t 0.8 up, so it is not reading the input there. That is structural, not a
sampling share: the pointer head predicts x1's slot from the trunk alone, and nothing gives it ε/v-prediction's
identity path (x1 = x_t + (1-t) v, where a net error is scaled by 1-t). The copy has to be learned as an identity
through the patch embed, 8 blocks, the unpatchify and a dot product, from the 1% of steps above 0.95.

**G10f** (`LIK=1`, `scratchpad/queue10.sh`): the logits get log p(x_t | slot) added, -|x_t - t c_k|^2 / 2(1-t)^2 for
a and b, and the flag term plus b-repeats-a for U, so the head's softmax is the per-pixel Bayes posterior with the net
as
the context's share. At t 0 the term is the same for every slot and does nothing; at t 0.95 it is the snap. CPU check:
its argmax agrees with the snap on 100% of a's cells at every t, and b matches from t 0.8 up. Resumed from G10e's 70-min
save with its Adam state, no new parameters. Expect a short suite dip while the net's own copy is double-counted, the
0.95 band at or under 0.09 at the first eval, then `isolated`/`dither` gone from the worst stat and FD32 under G10e's.
Next: if the top bands close but FD32 does not move, the remaining gap is layout, not finish (the whole-scene draw); if
the dip does not recover in an hour, rerun with the term scaled in over the first 2k steps.
The first launch ran out of card memory on its first step: the term built whole in fp32 was 194 MB more on a card 200
MB from full. It is now added into the logits in place, a block at a time (agreement with the snap 99.2% at t 0.3, from
bf16 near-ties, and 100% at 0.95), and runs at 11.8 GB and 100% of the card (`logs/pad-job-queue10b.log`).

**G10f at 100 min** (30 min, ~3.5k steps after the switch):

| weights | stat_gap | worst | named_auc | cooc_tv | FD32 | held-out | shuffled | t-bins 0.9 | t-bins 0.95 |
|---|---|---|---|---|---|---|---|---|---|
| raw | 0.490 | run_px | 0.763 | 0.212 | 42.48 | 1.1177 | 1.1373 | 0.16/0.32 | **0.05/0.09** |
| ema | 0.760 | isolated | 0.845 | 0.193 | 42.49 | 1.0900 | 1.1097 | 0.15/0.32 | **0.05/0.09** |
| ema2 | 1.798 | edge | 0.955 | 0.308 | 46.60 | | | 0.18/0.32 | 0.05/0.09 |

The top band closed in one eval on all three weights: 0.05 against the snap's 0.09 (G10e 0.17-0.28), and the 0.9 band
fell 0.19 -> 0.15. Below t 0.8 nothing moved, as the term predicts. Held-out CE fell on both raw and EMA, and the
caption's gap grew to 0.020. FD32 is level within its noise, so layout has not moved yet. Raw's stat gap fell
0.84 -> 0.49 with `isolated` off the top. The EMA's rose 0.54 -> 0.76 with `isolated` back on top. EMA2 still averages
mostly pre-switch weights (its ~7k-step half-life against 3.5k steps since), so on it the old copy and the term are
double-counted. Next: the 130-min eval. If the EMA's `isolated` stays on top while raw's is gone, the suspect is the
sampler's last hard step (an independent argmax per cell, now with sharper logits). The bench at cfg 1/2 reads that
directly.
The trainer ran out of card memory on the first step after its 100-min save (14,700), as G10e's had after its
70-min one: the eval's draws fragment the allocator's cache, so a 72 MB block will not fit. It now empties the cache
after every save. queue10b's bench and gate ran on that save's best.pt, and `scratchpad/queue11.sh` resumes G10f from
it after them.

**G10f bench on the 100-min best.pt** (EMA, 128 bench prompts, own palettes, G9's last hop):

| | G10b cfg 1 | G10b cfg 2 | G10f cfg 1 | G10f cfg 2 |
|---|---|---|---|---|
| stat_gap (worst) | 0.991 (edge) | 1.125 (edge) | 0.759 (isolated) | 0.718 (isolated) |
| FD32 | 46.18 | 43.07 | 42.63 | **35.70** |
| dino / siglip / pixel auc | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 0.999 / 1.000 |
| precision / recall | 0.469 / 0.117 | 0.406 / 0.055 | 0.570 / 0.125 | 0.586 / 0.164 |
| coverage | 0.211 | 0.203 | 0.352 | 0.328 |
| in-between excess | +7% | +14% | +27% [+0.0016, +0.0230] | +16% [-0.0046, +0.0196] |

The lowest bench FD32 of the G10 line, and coverage up two-thirds, but every critic still separates at 1.000, and
`isolated` tops both cfg rows. So the EMA's speckle is real. A suspect from the grid: shift 3's 50 steps call the net
last at t 0.942, inside the band where it is 15% wrong, and never above 0.95, where it is now 5%. The last hard step
therefore places pixels from the worse band. `scratchpad/g10f_tail.py` splits that last interval into 4 more steps
(t 0.954-0.988), with the same seeds at cfg 2 and the cheap suite, on the CPU beside the trainer. No retrain. Expect
`isolated` off the top and the stat gap under 0.6. If it does not move, the speckle is in the trunk's mid-t layout,
not the finish.

**What could still stop G10f learning the data** (review 2026-11-12, the `weakness-review` skill's second run; read
against `scratchpad/g10e_flow.py` with `LIK=1`, the 130-min eval and the bench above):

1. *Layout from scratch is a sample budget this run cannot reach.* At 130 min G10f has seen 18k steps x 24 = 0.43M
   windows (3 passes over 146k scenes); 24 h at 2.0 steps/s is ~4M. DiT-S/2 (33M, 12 blocks; G10f is 30M in 8) at
   102M samples is still FID 68 on ImageNet. In this repo the shape-C student (97M, 1.36M rows, 15 h trunk plus
   release cycles) stalled with SigLIP at 0.996-1.000, object coherence the whole gap (todo/174), and the time-budget
   review put it compute-short, not parameter-short. G10's own record agrees: FD32 sat in a 42-50 band from 70 to
   180 min on G10b, G10c and G10e/f while held-out CE kept falling. A denoiser learns local statistics first and
   global layout last, and the per-cell CE is mostly local. *Fix:* borrow the layout, as the owner's order for the
   student says (a small model only works with borrowed knowledge): Iris as the teacher at the noisy end, its E[x1]
   at t < ~0.5 (G10's convention, 0 = noise) mapped to slot posteriors through the same Gaussian as `lik` and added as
   a CE term at weight w(t), with w(t) from Iris's per-t bias measured first on a few hundred held-out windows (the
   student's gate 3). *Cost:* the gate is ~1 h of card on 300 windows; the term is ~40 lines, warm-starts from G10f,
   and costs a teacher forward a step (Iris is 70-105x the student per pixel), so it is the expensive one.
2. *A third of every step re-encodes captions that never change.* Each step runs SigLIP2's 411M text tower on 3.08
   caption windows a sample, padded to 64 tokens where the mean is 21.9 (34% used; measured on 3,000 composed
   captions). That is ~160 GFLOP a sample against ~300 for the generator's forward, backward and self-condition pass
   and ~45 for DINOv3, so roughly 32% of the step. A row's windows are fixed text (`compose` only drops and
   reorders them), so 4.65 windows a row encoded once and cached are the same features. Separately, 31% of the
   trunk's 1,024 tokens lie outside the scene (inside share 0.69) and are computed anyway; TREAD measured 1.32x on
   the student (§ 14kc). *Fix:* a window cache (pooled plus non-pad word states, fp16, ~34 GB memmapped on the nvme),
   then TREAD or size buckets. *Cost:* ~30 lines and a few minutes of card for the cache, resumes G10f from last.pt
   with nothing changed in the model: ~1.45x samples per card-hour, ~1.9x with TREAD. It does not change what the
   run can learn, only how soon point 1's question is answered.
3. *The speckle may be the sampler's last hard step*, which places every pixel from t 0.942, inside a band still 15-17%
   wrong. Under test (`scratchpad/g10f_tail.py`, CPU); no new decision until it reads.

Looked at and cleared: G9's hop is not the ceiling (from real 2 px maps DINO 0.652); window geometry, taste and the
centre window agree between training and bench; self-conditioning matches between train and sampler; `lik` is exact
and closed the top band; no train/held-out gap (underfit, as expected at 3 passes); the draw costs ~2.4 s an image at
cfg 2, so a larger trunk would still fit the 1-min budget. The bench reads all 4.65 caption windows where training
mostly saw 3.08, a small mismatch while the caption is worth 2% of the loss (0.023 of 1.106 at 130 min, raw). Settled
and not raised: constant LR, 2x2 folding, palette floor, whole-scene bench, the G9 hop.

Which matter: point 1 decides whether G10f's 24 h can produce objects at all, and everything this repo has measured
says not from scratch. Point 2 is the cheap one and helps whichever way point 1 goes.

**The owner's answers (2026-11-12):** point 1 *later*, as [todo/197](../../../../../todo/197-g10-iris-layout-kd.md),
read
against what the faster run does first; point 2 *both now*, the cache and TREAD in one restart.

G10f at its step-18,300 eval, the last before the restart (the step after its save OOM'd, as at 100 min; nothing
lost):

| weights | stat_gap | worst | FD32 | held-out CE | shuffled caption |
|---|---|---|---|---|---|
| raw | 1.365 | isolated | 38.48 | 1.1061 | 1.1287 |
| EMA 0.999 | 0.725 | edge | 40.29 | 1.0683 | 1.0895 |
| EMA2 0.9999 | 1.652 | edge | 47.49 | 1.1338 | 1.1502 |

The EMA's FD32 went 42.49 -> 40.29 since the previous eval and `isolated` left the top of its stat list; the t-bins
are unchanged in the noisy bands (EMA model-wrong 0.69 at t 0, 0.15 at 0.90 against 0.32 for x_t's own colour).

Its bench (EMA, 256 windows, 50 steps): cfg 1 stat_gap 0.723, FD32 40.18, dino_auc 1.000, coverage 0.352; **cfg 2
stat_gap 0.694, FD32 34.23, dino_auc 0.996 [0.987, 1.000]**, siglip 0.999, pixel 0.999, precision 0.609, recall
0.156, coverage 0.383, 410 s. The first G10 bench whose DINO interval leaves 1.000, and FD32 below the 42-50 band
(queue5's 3 h G10 arm: cfg 2 FD32 43.07, coverage 0.203). Recall 0.16 is the gap now: the draws are plausible but
cover a sixth of the reals' variety, which is what point 1 predicts of missing layout.
