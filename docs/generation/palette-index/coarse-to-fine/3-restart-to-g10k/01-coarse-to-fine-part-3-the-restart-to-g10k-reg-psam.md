# Coarse to fine, part 3: The restart to G10k: REG, PSAMPLE, CLEAN, CONF, BCOND, structure stats (2026-11-12 - 11-13)

part 1 of [Coarse to fine, part 3: The restart to G10k: REG, PSAMPLE, CLEAN, CONF, BCOND, structure stats (2026-11-12 -
11-13)](../3-restart-to-g10k.md) · next: [Coarse to fine, part 3: The restart to G10k: REG, PSAMPLE, CLEAN, CONF, BCOND,
structure stats (2026-11-12 - 11-13), part 2](02-coarse-to-fine-part-3-the-restart-to-g10k-reg-psam.md)

**The restart** (`scratchpad/queue12.sh`): `TCACHE=1` reads every caption window from a cache built once
(`g10e_flow.py cache`: the trainer's parts file's distinct windows through the tower, pooled vectors fp32 and the
non-pad word states as the tower's own bf16; equal to the live encoder to 0.0 on full and composed captions, CPU
check), and the tower leaves the card after the bench captions are encoded. `TREAD=0.5` routes a random half of the
1,024 trunk tokens around blocks 3-5 in training only, after REPA's block 3 so its features stay whole (CPU check:
REPA features identical, output changed, routed blocks get gradient). Resumes from step 18,300. *Expectation:*
~1.5-1.9x steps per card-hour (the cache ~1.45x by FLOPs; TREAD over 3 of 8 blocks saves less than the student's
1.32x, which routed more of its depth), and per-step quality no worse - TREAD measured neutral-to-better per step on
DiT. *Measured:* 3.2 steps/s against 1.94 before (500 steps in 2.6 min of train time, the CPU tail probe up in both),
1.65x, card at 94-99%. The first restart read the cache on the training thread and ran 1.70 steps/s at 31% card:
72 slices a step off a 32 GB file the page cache cannot hold are 0.16 s of page faults, so two `util.tmap` threads now
read the next batches behind it. Evals from here are not like-for-like in wall time, so compare at equal steps. *Next:*
if EMA FD32 reaches the
low 30s within ~4 h, time is working and the run continues; if it holds in the 40s at twice the samples, layout is
the wall and todo/197 is the next build.

**Step 24,000** (first eval after the restart, ~5,700 TREAD steps): EMA stat_gap 0.654 (`isolated` back on top),
named_auc 0.832, FD32 40.55, held-out 1.0699 / shuffled 1.0919; raw FD32 40.49, stat_gap 1.341; EMA2 FD32 44.48 (47.49),
still closing on the EMA as its 10k-step horizon fills. Flat against step
18,300 on every EMA number (FD32 40.29, held-out 1.0683), so the per-step half of the expectation is not met yet. Two
readings: TREAD's half-token blocks 3-5 cost some per-step learning, or the train/draw mismatch it opens (routed in
training, whole at the draw) costs a dip that recovers. The EMA's ~1,000-step horizon means this eval is already all
post-restart. *Next:* if EMA FD32 is still ~40 at step ~30,000, turn TREAD off and keep the cache, which was most of
the speed.

**Step ~30,000:** EMA stat_gap 0.624, named_auc 0.831, FD32 40.44; raw FD32 40.72, held-out raw 1.1031. Second flat
eval, so by the rule above TREAD goes off: `scratchpad/queue13.sh` resumes from this save with `TCACHE=1` alone.
*Expectation:* ~1.3-1.4x the old rate (the cache's share of the 1.65x), and EMA FD32 moving again at ~1-2 an eval if
TREAD was the stall. *Next:* if it stays at ~40 without TREAD too, the stall is not TREAD but the plateau point 1
predicted, and todo/197 (Iris layout KD) is the next build.
*Measured (queue13):* resumed from step 29,900 (queue12b's waiter keyed on a step-30k save that came at 29,900, so it
was stopped by hand a minute after it); 500 steps in 2.9 min of train time, 2.87 steps/s at 95% card / 187 W, so the
cache alone is 1.48x of the 1.94 before and TREAD was the other 0.11x.

**If queue13 holds too (owner, 2026-11-12: "first try option 2, otherwise option 3").** Option 2 is REG (Wu et al.
2025): DINOv3's CLS of the clean window, at unit variance a dimension, rides as a 1,025th token noised at the image's
t; the net's last layer reads its E[x1] off that token (MSE, weight `REGW` 0.03, REG's best beta of 0.01-0.10 in its
Tab. 3; theirs is a velocity MSE beside a velocity MSE, ours an E[x1] MSE beside CE, so only roughly the same ratio) and
the sampler integrates
it with the image under the same cfg. `REG=1` in `g10e_flow.py`, run as `scratchpad/queue14.sh` into
`scratchpad/g10g`, warm from G10f's last save; the new in/out layers and position start at zero. CPU check on
G10f's weights (session scratchpad `reg_check.py`): the empty token moves the velocity 0.7%, gradient reaches all
three new tensors, and under the image loss the token's input layer carries 238 of a 77k gradient norm, so the
clip at 1.0 is not spent on it. *Expectation:* EMA FD32 below the no-REG run's at equal train time within two evals
and recall up from 0.16 (REG's gain is in global structure); a 500-step warm-up again, since Adam's moments no longer
match. *Next:* if it holds at ~40 too, the coarse first stage (todo/198), then todo/197 with Iris's targets computed
in their own pass and stored (owner's order, revised 2026-11-12: 2, then 1, then 3).

**Point 3 read (tail probe, `scratchpad/g10f_tail.py`, CPU):** G10f's ~130-min EMA, 256 bench windows at cfg 2, the
same seeds both arms; the last sampler interval [0.942, 1] split into 5 steps against the usual 1. TAIL 4: stat_gap
0.667, `isolated` worst, named_auc 0.790, FD32 37.15; TAIL 0: stat_gap 0.668, `isolated` worst, named_auc 0.794,
FD32 36.15. Paired on seeds, the stat gap moved 0.001 - under 0.2% of the 0.67 gap the speckle is part of - and FD32
went the wrong way by 1.0. The last hard step is not where the speckle comes from; the sampler's tail is cleared,
and `isolated` is a property of the model's posteriors, which the layout work above is the lever on.

**A layout-finish number beside every eval (2026-11-12, owner's request).** `g10e_flow` now prints a `finish
<tag>` suite line after each `suite <tag>` line, and `bench` prints a `finish t0 .. cfg ..` row per cfg.
- Each of the 128 bench reals' centre windows is encoded as x1 with its own palette (`setup`'s `b["x1"]`, round
  trip a 1.000) and noised to the first grid t >= `FT0` (default 0.5, 0 noise / 1 data).
- From there the model draws the rest of the grid, which is about the last quarter of the 50 steps under shift 3,
  through the same crop, hop and suite as the full draw. Under REG, the token starts from the real's CLS, noised the
  same way.
- It asks one question: given a real's global structure and layout, can the model finish the drawing? A gap between
  `finish` and `suite` is what layout costs; a `finish` that is itself far from the reals means the fine detail is
  the problem, and REG / todo/198 / todo/197 would not close it.
- **Caveat:** it is scored against the same reals whose layout it was handed, so it is a ceiling for the
  full draw, not a full-draw number. queue5's SDEdit sweep is the scale: T0 0.6 read FD32 19.0, T0 0.4 29.5,
  against 46 for a full draw.
- CPU check: with a zero-velocity model the draw is its start state, and its tokens match the real 9% at t0 0
  (chance), 14% at 0.5 and 81% at 0.9. REG and cfg 2 run.
- It applies from the next launch: queue14, or a restart of queue13, which loaded the old code.

**queue13's first eval without TREAD (step ~35.3k, 222 min train time).**
- The EMA read FD32 **37.82**, stat_gap 0.664 (`isolated` worst), named_auc 0.823 and cooc_tv 0.174. Under TREAD it
  read 40.29 / 40.55 / 40.44, so this is its first move off that plateau, by 2.6.
- EMA2 read 42.03 (44.48 at 24k), and the raw weights 35.84, which wander ±7.
- Held-out EMA loss was 1.0479 against 1.0725 with a shuffled caption.
- One eval is not a trend: the decision waits for the second (~252 min). If it holds under 38 and still falls, queue13
  keeps the card; if it climbs back to ~40, REG (queue14) goes next.

**queue13's second eval (step 40.5k, 252 min): the plateau moved, it did not break.**
- The EMA read FD32 38.44, against 37.82 one eval earlier. Its stat_gap was 0.659 and cooc_tv 0.185.
- EMA2 read 40.45 and the raw weights 41.87. Held-out EMA loss was 1.0419, still falling slowly.
- Turning TREAD off bought about 2 FD32 (40.4 -> ~38), and then the run sat flat again.
- By the owner's order, queue13 was stopped right after its step-40,500 save, and queue14 (REG) warm-starts from it.
- **Expectation for REG:** EMA FD32 under 36 within two evals after its re-warmup. REG's paper reports its largest
  gains early, on global structure (Wu et al. 2025, Tab. 2).
- The new `finish` line says which half moves. If `suite` falls toward `finish`, REG is fixing layout. If both stay
  flat, the gap is in the detail, and todo/198's coarse stage is the next card job.

**queue14 (REG) first eval, step ~45.5k, 282 min; the first `finish` numbers.**

| weights | draw | FD32 | stat_gap | worst | named_auc | cooc_tv |
|---|---|---|---|---|---|---|
| raw | suite | 39.28 | 0.634 | soft | 0.815 | 0.193 |
| raw | finish (t0 0.5) | 20.29 | 0.617 | isolated | 0.762 | 0.135 |
| ema | suite | 38.90 | 0.631 | soft | 0.811 | 0.177 |
| ema | finish (t0 0.5) | 18.86 | 0.515 | isolated | 0.736 | 0.109 |

- REG's full draw has not moved yet (EMA 38.90 against queue13's 38.44). It is about 3.5k steps old, and its new
  weights start at zero, so its second eval decides.
- The `finish` split is the useful result. Handing the model a real layout halves its DINO gap (38.9 -> 18.9) and
  cuts cooc_tv by 40%.
- The pixel statistics move far less: stat_gap 0.63 -> 0.52, with `isolated` still the worst.
- So about half of what DINO sees is layout, and the statistics' gap is mostly local detail that no layout stage
  fixes.
- todo/198 passes its free kill-gate (a gap of 20 against the 5 it needed), with the caveat that `finish` is scored
  on its own reals and so flatters FD32.
- The detail half needs its own line. `isolated` has been the worst statistic in every eval since step 24k, and the
  tail probe cleared the sampler's last step as its cause.

**Where the speckle comes from (CPU probes, 2026-11-12, while queue14 trains).**
- **Not the hop.** G9's hop from real 2 px maps gives `isolated` 0.028, against 0.026 for the bench reals (IQR
  0.070, a gap of 0.03). G10f's bench draws read 0.072 / 0.075 at cfg 1 / 2, gaps of 0.65 / 0.69. So the speckle is
  already in G10's 2 px map, which draws 0.42-0.47 of its cells mixed against the reals' 0.34-0.38.
- **Not the head.** From real windows noised to t (32 bench windows, G10f's EMA, one forward each, `LIK=1`), the
  head's argmax calls mixed/uniform 100% right from t 0.8 on, with the mixed share exactly the reals' 0.339. Its
  mean P(mixed) at t 0.5 is 0.329, calibrated.
  - Without `LIK=1` the same probe reads 85% at t 0.98. A probe that forgets the queue's env measures the wrong model.
- **So the sampler's path.** Each ODE step moves toward the posterior mean. In an unsure cell, b's channels become a
  blend of a's colour and others, and the U flag sits near 0. A blend is never exactly a's colour, so the last step
  reads "b differs" and calls the cell mixed.
- **The fix under test:** `PSAMPLE=<t>` steps toward a draw from the posterior instead of its mean (one-hot a, then
  b or U excluding a) above t. This is discrete flow matching's sampler (Gat et al. 2024) in our encoding.
- `scratchpad/g10f_psample.py` reads 32 bench windows at cfg 1 on the CPU for PSAMPLE 2 (off) / 0 / 0.5.
- **Expectation:** mixed share drops toward 0.34-0.38 and `isolated`'s gap halves. At PSAMPLE 0, layout may get
  noisier, because early draws commit before the layout is set; 0.5 is the hedge.
- **If it works,** it is a sampler change with no retrain, so every bench from here reads it. **If mixed falls but
  `isolated` does not,** the speckle is in which colours the cells take, not in how many cells are mixed.

**What REG's second eval (~312 min, step ~50k) should show, and what follows (written before it).**
- The noise floor: the last three EMA FD32 evals read 37.82, 38.44 and 38.90, so a move under ~1.5 is noise.
  "Helps" means EMA or EMA2 suite FD32 at 36.5 or less. "Flat" means 36.5-40. "Worse" means over 40.
- The token's own loss is still falling (cls mse 0.66 at 43.5k, 0.59 at 46.5k). It is a summary the model is
  still learning to predict, not yet one it draws from.
- **Expected: flat (~55%).** REG's gain in its paper is from scratch, and this run warm-starts a model that already
  settled its layout another way. **~30%: a modest gain (35-37). ~15%: a clear win under 35.** Worse is unlikely
  (5-10%), since the new weights started at zero.
- **If flat:** stop queue14 after its save and skip its bench. Start todo/198's first arm, G10 conditioned on the
  real coarse map, warm-started from `g10g/last.pt` with REG kept on so that only one thing changes. Its yardstick is
  suite FD32 against `finish`'s 18.9. Its code is written while REG trains, behind a flag that defaults off.
- **If modest:** one more eval. Keep it only if both EMAs move again.
- **If it wins:** train on while the evals improve, then bench. todo/198 is still next, from the better base.
- **Worse:** back to `g10f/last.pt`, then todo/198.
- Whatever happens, `stat_gap` and `isolated` should not move, because REG is a layout signal and the speckle is
  in the sampler. If PSAMPLE works, every later queue sets it in its env.

**PSAMPLE's baseline arm (2 = off, 32 windows, cfg 1, 785 s on the CPU):** 2 px mixed 0.427 (reals 0.339).
Per-stat gaps: `soft` 0.564, `isolated` 0.507, `edge` 0.485, `run_px` -0.528, `log_colours` 0.251, `dither` 0.210,
`pal_gap` -0.213, `chroma` -0.175, `hf` 0.155, `Lrange` 0.019. These are the numbers the 0 and 0.5 arms are read
against, on the same 32 windows.

**todo/198 arm 1 is ready (`COARSE=1`, off by default; `scratchpad/queue15.sh` → `scratchpad/g10h`).**
- `coarse()` pools the clean 2 px map's a slots to 16×16 cells of 16 px, each holding its commonest slot. That gives
  4 input channels: the cell's Oklab colour and a given flag, which is -1 outside the scene or when dropped.
  10% of training steps drop it, so the path without a coarse map stays trained.
- It warm-starts from `g10g/last.pt` through WARM, whose loader already pads the input layer with zero columns.
  REG stays on. The suite, finish and t-bins evals all read the real window's map.
- CPU check (synthetic maps, no data.pkl): the commonest slot's colour is read correctly, outside-the-scene cells
  are flagged -1, keep 0 drops the map, the warm-started output equals the old net's (max diff 0.0), and
  gradients reach the new columns.
- **Expected:** suite FD32 falls from ~38.9 toward finish's 18.9. I put it at 22-28 within two evals: 16 px cells
  fix the layout, not the arrangement inside a cell, while finish's t 0.5 gives more than that.
  - **Under 25:** the coarse stage is worth building. Arm 2 is a small model that draws the 16×16 map itself, and
    the end-to-end FD32 is the yardstick.
  - **25-32:** the layout this coarse is not most of the gap. Try 8 px cells (32×32) before arm 2.
  - **Above 32:** the model is not reading the map. Check the loss with the map dropped against given (the
    shuffled-caption test's shape) before concluding anything.

**PSAMPLE 0 (a posterior sample at every step, same 32 windows, 722 s):** 2 px mixed 0.379, against 0.427 off and
0.339 for the reals, so it closes about half the excess. `dither` 0.210 → 0.106, `soft` 0.564 → 0.481 and
`chroma` -0.175 → -0.136 all improve. `isolated` barely moves (0.507 → 0.482), and `edge` 0.485 → 0.532 and `hf`
0.155 → 0.233 get worse. This is the "mixed falls, `isolated` does not" outcome, so the single-pixel speckle is in
which colours cells take, not in how many are mixed. Sampling from the start adds high-frequency noise, as expected
of committing before the layout is set. It is 32 windows with no bound yet, so moves under ~0.05 are not read.
0.5 is next.

**PSAMPLE 0.5 (752 s):** 2 px mixed 0.418, almost off's 0.427. `isolated` 0.581 and `edge` 0.570 are both worse
than off. So sampling only once the layout is set does not help. The excess mixed cells are decided early, which
fits half the DINO gap being layout. **Verdict: PSAMPLE is not adopted.** PSAMPLE 0 trades fewer mixed cells and less
dither for worse `edge` and `hf`, and no setting moves `isolated`. The speckle is not the sampler's mean path. It is
which colours the cells take, a question for the model, and the coarse map (G10h) is the next thing that could move
it. Later queues keep the default (2, off).

**REG's second eval (step ~50.8k, 310 min): flat, as the most likely branch said.**

| | suite FD32 | finish FD32 | held-out (shuffled) |
|---|---|---|---|
| raw | 39.23 (39.28) | 19.99 (20.29) | 1.0725 (1.1004) |
| EMA | 38.35 (38.90) | 18.37 (18.86) | 1.0343 (1.0608) |
| EMA2 | 37.36 (38.97) | 18.37 (18.85) | 1.0398 (1.0637) |

The first eval's figures are in brackets. Every move is inside the ~1.5 noise floor except EMA2's 1.6, which sits on
it. The finish rows moved as much as the suite rows, so the small drift is general training, not layout. REG adds a
summary token, and it has not changed how this warm-started model lays out a scene. queue14 was stopped after its
16:01 save and its bench was skipped. `g10g/last.pt` (= best, held-out 1.0343) is the base for queue15 / G10h,
todo/198 arm 1, which started at 16:02.

**G10h's first eval (~10 min after the warm start, step ~1.7k):**

| | suite FD32 | finish FD32 | held-out (shuffled) |
|---|---|---|---|
| raw | **35.39** (G10g 39.23) | 18.74 | **0.9306** (0.9401) |
| EMA | 38.77 | 19.00 | 0.9511 (0.9654) |
| EMA2 | 36.59 | | |

- The map is read: raw held-out CE fell 1.07 → 0.93 and EMA's 1.034 → 0.951 within 1.7k steps. Raw suite FD32 fell
  3.8, more than twice the noise floor.
- The caption's share shrank from 0.028 to 0.009, because the map now carries the layout the caption used to.
  A coarse stage that draws the map from the caption must recover that.
- The EMA's suite has not moved yet. EMA 0.999 is ~2 half-lives in, so about a quarter of it is still the map-blind
  start.
- `stat_gap` on raw is 1.04 against 0.79, from Adam's restart; the EMA's 0.65 is unchanged.
- **Next eval (~40 min) decides**, read on EMA suite FD32 against the bands above (under 25 / 25-32 / above 32).

**G10h's second eval (step ~6.5k, ~39 min):**

| | suite FD32 | finish FD32 | held-out (shuffled) |
|---|---|---|---|
| raw | 34.21 | 20.31 | 0.9015 (0.9102) |
| EMA | **36.16** | 18.14 | **0.8736** (0.8829) |

- Band: **above 32**. Under 1% of the EMA is still the map-blind start, so the lag excuse is gone.
- The suite draw is already given the real 16×16 map of the matching window (`draw_bench`), so this is the ceiling
  of arm 1: with the layout handed over, FD32 moves 38.4 → 36.2 while held-out CE falls 1.034 → 0.874. The loss
  gain is real but buys little in the critics' eyes. The worst statistics stay `isolated` / `soft`, which live
  below 16 px.
- Reading: the gap that remains is mostly not 16 px layout. Arm 2 (drawing the map) cannot beat 36 and is shelved
  until the sub-cell detail moves. PSAMPLE already showed `isolated` comes from which colour a cell takes, not from
  the sampler.

**Where G10h's speckle sits in its 2 px map** (`scratchpad/g10h_cells.py`, 32 bench windows, cfg 1, EMA given the
real coarse map, CPU; same centre crop of the real 2 px map):

| | mixed | a-iso | b-new | slots used | rare cells |
|---|---|---|---|---|---|
| real | 0.375 | 0.050 | 0.070 | 23 | 0.041 |
| G10h | 0.385 | **0.156** | **0.370** | 28 | 0.052 |
