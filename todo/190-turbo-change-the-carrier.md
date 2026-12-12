# 190. Iris-3B Turbo: hand the critics' knowledge over by a denoiser, not by their gradient

* **Status quo** - plain Turbo (4 calls, no CFG, `K_SIDE=1024`) benches against Iris DUO h18 at pixel_ens +0.232,
  SigLIP +0.303, KID +0.033 and R@1 +0.047 [-0.023, +0.117], at 4.6 s an image. By eye it is crisp and follows the
  prompt, but it draws a stock illustrated look and not the corpus's. The h18 LoRA does not transfer (+0.286 / +0.284,
  washed out). Against plain Iris at deploy's K 2 it is SigLIP -0.063, R@1 +0.461, 3.7x faster, though plain Iris shreds
  a third of the K 2 canvases (the-wall.md). Every critic-input-gradient route is closed, on every model
  (docs/generation/the-wall.md, P4).
* **Improvement** - change the carrier. O1: DMD/TDM, i.e. s_fake - s_real on noised draws, with the unguided
  data-trained LoRA as the real score. O2: TDM-R1's diffusion-parameterised surrogate reward, fitted on groups ranked
  by the held-out critics *after* the snap and the finish. **Yardstick:** held-out live-critic AUC, KID, DINO C2ST
  and R@1 on scene128 against plain Turbo, with recall not worse, and by eye.
* **Code ready** - partial. `probes/iris_palsample.py` draws Turbo (`SIGMAS`, `K_SIDE`). The DMD fake/real machinery
  is in `probes/student.py` (`DMD=1`). The data-ward probe is `probes/head_adversarial.py`. The surrogate reward is
  not written.
* **Time** - gates: ~1 h of card. A run: 3-6 h of card.

## Gates, in order (each on a sample, before a run is booked)

1. **Memory and time of one step.** Measure one full-backprop step through all 4 Turbo calls at ~1024², with 1, 2
   and 3 LoRA copies. If 3 do not fit, O2's surrogate shares the fake score's LoRA, or the step drops to the last 2
   calls.
   **Measured 2026-11-09** (`probes/turbo_step.py`, int8 base, rank-64 LoRA, full activation checkpointing): a trained
   LoRA copy is 0.39 GB + 0.79 GB of Adam. At 1024², gradient through the last 1 of 4 calls is 5.8 s / 6.1 GB peak,
   2 of 4 is 7.9 s / 7.6 GB, and all 4 run out of memory. At 768², all 4 is 6.8 s / 8.1 GB, the fake-score
   flow step 1.7 s / 5.1 GB, a no-grad read 0.52 s. So DMD (generator gradient through the last call) fits at
   1024² with a fake LoRA beside it; anything that needs the whole 4-call path trains at 768².
2. **Data-ward test for O1.** On 8 finished Turbo draws, apply (fake x0 - real x0) at t in {0.3, 0.5, 0.7} after
   500 fake-score steps. Re-finish, and score with a critic that never saw the step, then look at the images. Green
   means the gain survives the finish and the images are cleaner by eye. Red means the score difference games the
   same way, and O1 closes.
   **Measured 2026-11-09 (probes/dmd_dataward.py, scratchpad/dmd_dataward): amber.** The direction is data-ward
   only against noise. Re-finished head gain at 8/255 against a random step of the same size, over 8 held-out draws:
   +0.71 [+0.38, +1.04] at t 0.3, +0.94 [+0.25, +1.57] at t 0.5, +1.35 [+0.62, +1.92] at t 0.7 (7/8 draws). Against
   its own 4x4 low-pass it is +0.19 [-0.36, +0.71] at t 0.7, and its absolute gain is +0.15 [-0.48, +0.70]. So the
   finer part adds nothing measurable (bound: +0.71, about half of what noise of that size costs), and one step
   does not improve a draw; it only harms it less. The fine share is 0.77/0.75/0.69 at t 0.3/0.5/0.7, against
   0.86 for the head's gradient. By eye at 24/255, t 0.3 adds speckle and t 0.7 shifts colour and contrast
   (darker, more muted). Neither is cleaner. At 2/255 every direction, random included, reads +0.5 raw and 0 after
   the finish, so the raw column at that size is the head's taste for any perturbation, not a signal.
   The fake's flow loss stayed at 0.09-0.16 for all 500 steps, so a 2,000-step rerun (FAKE_STEPS=2000,
   scratchpad/dmd_dataward_2k) asked whether the fake was too weak. It was not: the stronger fake reads no better.
   Absolute gain at 8/255 is -0.16 / -0.34 / -0.55 at t 0.3 / 0.5 / 0.7 (every interval spans 0 or sits below it).
   The gap over random shrinks to +0.80 [+0.14, +1.47] / +0.34 [-0.33, +1.00] / +0.65 [-0.27, +1.46], and the fine
   share is unchanged (0.78 / 0.77 / 0.68). **First read as red; reopened by gate 3's positive control, which no
   direction can pass.** One step along the
   score difference never improved a finished draw; it only did less harm than noise. What this probe cannot see is
   DMD's dynamics, where the fake tracks the generator over thousands of steps. That is a training run's question,
   and not worth booking on this evidence alone. O1 stays a candidate only as the regulariser beside O2 or O3
   (Flash-DMD, RTDMD).
3. **Data-ward test for O3**, the noised-feature critic. This reads the high-frequency energy share against
   `head_adversarial.py`'s 86%.
   **Measured 2026-11-09 (probes/o3_dataward.py): first read as red; reopened by the control below.** A linear head on
   frozen
   Turbo tokens (blocks 6 and 12) of the noised image separates 360 reals from 104 Turbo draws at held-out AUC
   1.000 / 0.999 / 1.000 at t 0.3 / 0.5 / 0.7. With one shared caption for every image (ONE_CAP, so the caption
   cannot be the tell) it still reads 0.996 / 0.997 / 0.986. Its gradient is no better than O1's. Re-finished gain
   at 8/255 is -0.36 / -0.49 / -0.82, against random by +0.59 [+0.24, +0.93] / +0.19 [-0.68, +1.05] /
   +0.38 [-0.45, +1.18]. The fine share is 0.75 / 0.75 / 0.67. Raw at 8/255 it is worse than random at every t,
   so before the finish it is adversarial, as the pixel critics were. The noise did not hide the channel. The
   critic separates easily at every t, and a separable direction is not a data-ward one.
   **Positive control.** Every direction tested so far (critic gradient, O1, O3) has failed this test, so it has to
   show it can pass at all. Turbo's own SDEdit rendition of each scene128 real, stepped towards its real, is a known
   data-ward direction on a draw-like image (scratchpad/turbo_sdedit.sh). If that step gains after the re-finish, O1
   and O3 are closed. If it does not, the test is blind at these step sizes and closes nothing. Then the question
   becomes the cosine of each direction with real - rendition, which needs no finish and no judge.
   **Measured 2026-11-09 (probes/dataward_control.py, 32 renditions): the test is blind on absolute gain.** Real -
   rendition is data-ward by construction (RMS 92/255; the whole step is worth +5.02 on the head), yet one 8/255 step
   along it gains -0.03 [-0.40, +0.37] once re-finished. So "never improves a finished draw" closes neither O1 nor
   O3. Against random it is +0.91 [+0.49, +1.34] at 8/255 and +2.54 at 24/255. O1's +0.71 to +1.35 is the oracle's
   size. O3's +0.19 to +0.59 is weaker. What does separate them is the fine share. The oracle's is **0.19**: a true
   data direction is mostly coarser than 4x4. O1's is 0.69-0.78, O3's is 0.67-0.77 and the critic gradient's is
   0.86, so every learned direction puts most of its energy where the data's own direction has little. The
   alignment test (probes/dataward_cos.py) asks how much of each part points the right way.
   **Alignment, measured 2026-11-09 (probes/dataward_cos.py, 32 renditions, O1 at 500 fake steps).** Cosine of each
   direction with real - rendition, split into six scale bands (<2, 2-4, 4-8, 8-16, 16-32, >32 px). The null is tight:
   a random direction and the reward head's own input gradient are both 0.000 +-0.001 overall and in every band.
   **So the critic's gradient points nowhere at all,** which explains P4 directly. O1 is 20-90x that bound. Its 8-32 px
   bands align at every t (+0.10 to +0.17 per band). Its fine bands align only at t 0.7 (+0.09 / +0.16 / +0.18 for
   <2 / 2-4 / 4-8), and at t 0.3 they point away (-0.06 / -0.13 / -0.11). Its >32 px band, which holds 49% of the
   oracle's energy, points away at t 0.5 and 0.7 (-0.10, -0.21). That band is the darker, muted global shift seen by
   eye. Dropping it lifts t 0.7 from +0.042 [+0.008, +0.075] to **+0.091 [+0.071, +0.113]**, and the 8-32 px band
   alone is +0.05 to +0.06 at every t. A least-squares weight per band, fit on half and scored on the other half,
   gains +0.11 [+0.08, +0.15] at t 0.3. At t 0.5 and 0.7 its intervals span 0, so the fixed "drop >32" is the one to
   use. **Higher t, measured the same day (TS=0.7,0.8,0.9,0.95, scratchpad/dataward_cos/o1hi):** alignment rises with
   t, to +0.059 / +0.130 / **+0.197 [+0.161, +0.232]** / +0.193 overall. Every band aligns at t >= 0.8, the >32 px one
   included (+0.03 to +0.10), and a fitted weight per band adds nothing at t >= 0.9. **Correction:** this run's t 0.7
   put the >32 px band at +0.003, against the first run's -0.21, while the overall t 0.7 agrees (+0.042 / +0.059). So
   that band's sign came from one fake-score fit, which the per-image intervals do not cover, and the "drop >32"
   filter rests on noise. **Verdict: O1 is green as a carrier, at t 0.8-0.95 on its raw score difference**
   (probes/turbo_dmd.py's defaults; BAND stays as a switch, off).
   **Which real score (REAL=, scratchpad/dataward_cos/real_rows.json):** a second fake fit of the 4 h scene LoRA
   (SEED 1)
   reproduces it: +0.128 / +0.207 / +0.236 at t 0.8 / 0.9 / 0.95, against +0.130 / +0.197 / +0.193. Its 2 h
   checkpoint is far behind at -0.082 / +0.018 / +0.104, although its held-out flow loss at t 0.8 is within 1% (0.0608
   against 0.0603). So the held-out loss does not rank real scores, and the direction was still improving at 4 h.
   Training the scene LoRA further is a lever for the real score, measured by this probe and not by its loss. The
   s2h file holds only `lora`, so whether it is the EMA like last.pt's has not been checked. tmu1, DDO, h18 and a
   nf4 score were not run: the run went first.
   **Trained further, measured 2026-11-10 (SEED 1 each, scratchpad/dataward_cos/real85_rows.json):** overall at t
   0.8 / 0.9 / 0.95, 5 h is **+0.163 / +0.215 / +0.248**, 7 h +0.110 / +0.164 / +0.213, and 8.5 h, after a cosine LR
   decay from 7 h to 1e-5, +0.090 / +0.133 / +0.199. The fine band keeps rising to 7 h (+0.279 -> +0.304 at t 0.8),
   while the coarse one falls (+0.134 -> +0.033), and the decay lowers both. The held-out flow loss at t 0.1 falls
   throughout (0.1094 / 0.1058 / 0.1038), so the loss again ranks real scores backwards. **5 h
   (`scratchpad/iris_scene_k2_long/s5h.pt`) is the real score**, and decay is no lever for it. The DMD restart from
   run_lr5's step 309 with that score is `scratchpad/turbo_dmd/run_r5h`. **It did not lift the ceiling:** head
   +8.43 / +8.68 / +7.87 at steps 343 / 375 / 409, against +8.77 at 309 and run_lr5's own +8.49 / +8.52 after it, so
   the better-aligned real score is not what caps DMD. **Nor is the real score's own sampling** (bench table, same
   critics): pixel / siglip / KID / R@1 are 0.732 / 0.877 / 0.037 / 0.938 for DMD-309, 0.744 / 0.940 / 0.065 / 0.883
   for the scene LoRA's own K 2 draws (s128_k2_4h), and 0.876 / 0.909 / 0.042 / 0.945 for plain Turbo. DMD already
   beats its teacher's samples on siglip (d +0.063 [+0.024, +0.104]). **The Iris DUO line is still far ahead:**
   pal_33h is 0.490 / 0.635 / 0.010 / 0.891, and duo_18h 0.636 / 0.617 / 0.009 / 0.898. So DMD from plain Turbo
   starts 0.27 siglip behind the best model and has closed 0.03 of it, and the next arm is DMD from the best model.

   **That arm's gate, measured 2026-11-10 (`scratchpad/dataward_cos/pal33_rows.json`, SEED 1):** a fake fitted on
   pal_33h's own draws, against the 5 h real score, points along real - rendition at **+0.098 / +0.158 / +0.204**
   overall (t 0.8 / 0.9 / 0.95; coarse +0.102 / +0.172 / +0.229, fine +0.124 / +0.135 / +0.108), against a shuffled
   null of 0.000 +- 0.001. That is a hundred times the null and two thirds of the Turbo fake's own alignment, with a
   |d| about half Turbo's (0.03-0.05 against 0.04-0.11) - there is less left to fix and the direction still holds,
   so DMD on the DUO generator is worth building.
   The caveat is that the oracle is per image, while DMD points at the distribution. A small cosine is expected even
   from a correct direction, so the yardstick is the null, not 1. **O3 (one caption, rerun with activation checkpointing
   after rendition 108 ran out of memory):** it aligns at 2-8 px only (+0.05 to +0.19 per band). It points away at 8 px
   and coarser (-0.02 to -0.13), so overall it is +0.020 [+0.012, +0.028] at t 0.7, a fifth of O1. Its
   held-out band fit is clear of 0 at every t, but it gets there by flipping the coarse bands' sign, which is fitting
   the oracle rather than using the direction. At t 0.7 O1 covers the same 2-8 px bands as well (+0.16 / +0.18), so O3
   adds no band of its own. **Verdict: O3 is not
   the carrier**, and is at most a regulariser.
4. Run whichever is green on a 30-minute checkpoint clock, and keep it going while the evals improve. The planned run
   is O1: DMD on Turbo at t 0.8-0.95, raw score difference, with the gradient through all four Turbo calls (each call
   checkpointed whole) and 8-bit Adam (probes/turbo_dmd.py). It is judged first on crispness by eye.

## Expected outcomes and fallbacks (planned 2026-11-09, so a failure has a next step written down)

Of the O1 run, most likely first:
* **It improves the bench and stays crisp.** Keep training while the evals improve. Add O5 at deploy.
* **It improves the bench but softens edges or the grid.** The fine bands were the only thing shaping crispness, and
  high t leaves them to the base. Widen T_LO toward 0.7, or put the
  finish inside the loss (todo/189's snap-aware idea applied to the generator).
* **It drifts in global colour.** That is the real score's base-Iris chroma (dmd1's failure) or the coarse band. Try
  BAND=32, then match the real score's mean colour to the corpus.
* **It moves nothing.** The fake score is too weak, or one step's alignment does not compound. Before giving up on O1,
  check the fake's flow loss and the cosine after training. Then go to the fallbacks.

If the score-difference line fails, in this order:
1. **Generate on the native grid.** The model emits one value per pixel-art cell, and the image is enlarged by an
   integer with NEAREST. Detail finer than a cell then cannot exist, so P4's channel is gone by construction instead
   of trained away. A cheap first check is to score a NEAREST-down/NEAREST-up round trip of today's Turbo draws with
   the pixel critic: if the critic still separates them, the tell is not sub-cell.
2. **O4, palette + index output** (the-wall.md § O4): palette, grid and dithering become discrete outputs, and the
   snap disappears. It pairs with fallback 1, and it is a bigger build.
3. **O2, the surrogate reward** from critic rankings after the finish. It needs Turbo best-of-8 pools on train
   captions, which also feed O5.
4. **O3 as the carrier** if its rerun aligns better than O1 at coarse scales. Otherwise it is only a regulariser
   beside O1 (Flash-DMD / RTDMD pair them).
5. **O5, best-of-n at deploy.** It is the floor whatever else happens. It lifts content and prompt adherence, but it
   cannot fix a tell that every seed shares.
Not to retry: anything that follows a clean-pixel critic's input gradient (0.000 +-0.001 alignment in every band,
above), and RAFT on finished picks (-0.11 pixel_ens).

**gen33 at 2.5 h (2026-11-10, DMD from s33h, real s5h, ANCHOR 0.3, step 275), scene128 vs pal_33h:**
SigLIP AUC 0.635 -> 0.598 (-0.037 [-0.060, -0.015], 28% of pal_33h's gap to chance), pixel
0.490 -> 0.584 (+0.094 [+0.020, +0.167]: from chance to visible), KID / named / R@1 / prompt cos within
noise, DINO C2ST 0.882 -> 0.879, diversity ratio 0.951 -> 0.941. Draws side by side read as the same
images with a little more detail. So DMD does find headroom past the 33 h point, and pays for it in
pixel statistics - the trade the owner predicted. Resumed from step 275 (s25h.pt kept).
The pixel critic leans on L range (gen33 0.763 vs real 0.790, rho -0.36) and chroma (rho -0.31): tone, not
speckle, so a draw-time question (deploy.toml's chroma / Lrange knobs), not a reason to stop. Bench every
~2.5 h (`scratchpad/gen33_bench55.sh` is the 5.5 h one, keeping `s55h.pt`); keep training while SigLIP AUC
falls outside its CI, stop when it is flat across two benches or diversity / R@1 drop beyond CI.

**Where gen33 stands at 3 h, and the plan for the 5.5 h bench (2026-11-10).** Three findings beside the 2.5 h bench:
* *The pixel cost is a third tone, two thirds texture.* Mean chroma matches the reals (0.0683 against 0.0679), so the
  chroma knob is not the lever. L range went from 4% over the reals (pal_33h 0.824) to 3% under (0.763 against 0.790),
  the darker, muted shift the t 0.7 data-ward check showed by eye. Stretching each finished draw's Oklab L about its
  mean by 1.07 (`scratchpad/lstretch.py`, per palette colour, so the count stays) brings L range to 0.804 and pixel_ens
  0.617 -> 0.591, d -0.027 [-0.055, -0.001], SigLIP -0.003 [-0.008, +0.002], R@1 -0.008, named +0.023 [+0.001, +0.044].
  That is 29% of the +0.094. The rest is texture the stretch cannot touch: dither 0.0050 -> 0.0069 (reals 0.0039,
  rho +0.16).
* *The in-run head disagrees with the bench.* The EMA head fell from +9.16 at step 0 to +8.89 at step 275, while that
  checkpoint's SigLIP AUC improved by -0.037. It is a frozen head fitted on sduo4h2's fakes, so neither its trend
  (+8.40 at 3 h) nor `best.pt` (step 142, picked by it) says anything about the generator. Only the bench chooses.
* *The run ends at 6 h on its own* (`MAX_S` defaults to 6 h). The 5.5 h bench resumes it for 0.5 h more, and then it
  saves `last.pt` and exits. Continuing past that needs `MAX_S=` on the resume.

Outcomes of the 5.5 h bench, most likely first. Turbo-DMD peaked ~110 generator steps after its start, and a better
real score did not lift that ceiling. gen33 is at ~230, with the anchor distance creeping up (0.14 -> 0.21 median).
1. **SigLIP flat against 2.5 h (inside its CI), pixel the same or worse.** DMD has found what it can at this anchor.
   Stop at 6 h. Choose between s25h and s55h on the bench with the L stretch applied to both, and do not spend a third
   bench proving flatness. The rule "flat across two benches" was written before the 6 h stop was noticed.
2. **SigLIP still falling outside its CI (about 0.57 or lower).** Resume to 8 h (`MAX_S=28800`) and bench there. If
   pixel worsens again, the next arm resumes from the best point with `T_LO=0.8`. t 0.7 is where the fine bands align
   weakest (+0.059 overall) and where the dark shift came from, while at t >= 0.8 every band aligns.
3. **Regression** (SigLIP worse than 2.5 h, or diversity / R@1 down beyond CI, or a colour drift by eye). s25h is
   the result. Stop.

Whichever comes, the same three follow. (a) Put the L stretch in `finish.py` as a sampler knob, once it repeats on
the chosen checkpoint's draws. (b) Run best-of-n by the head at deploy on that checkpoint (O5). On sduo4h2 it measured
SigLIP -0.045 and R@1 +0.172 at n = 16, and -0.024 / +0.117 at n = 4. n = 4 is ~1.1 min an image on Iris, at the
generation-time ideal. (c) The dither remainder is the native-grid question (fallback 1): run the CPU NEAREST
round-trip check on the chosen draws before any build.

**gen33 at 5.5 h (step 550, 2026-11-10): outcome 3, regression. s25h is the result and the run is stopped.** Against
s25h:
pixel_ens +0.091 [+0.058, +0.125], SigLIP +0.017 [-0.014, +0.048], named +0.024 [-0.001, +0.049], R@1 / KID / cos
inside noise. Against pal_33h, SigLIP's gain is no longer resolved (-0.020 [-0.057, +0.014]) and pixel_ens is
+0.185 [+0.109, +0.256]. Diversity ratio is 0.941 -> 0.928 and DINO C2ST 0.879 -> 0.886. Contrast kept falling: L range
is 0.739 against the reals' 0.790 (rho -0.45), and dither eased (0.0069 -> 0.0059). So past ~2.5 h, DMD at this
anchor and T_LO trades contrast for nothing. The L stretch helps the 5.5 h draws only partly: x1.07 is pixel_ens
-0.015 [-0.033, +0.002] (L range 0.778), x1.12 -0.025 [-0.048, -0.002] (0.801), SigLIP -0.005 / -0.006 at both. Even
stretched, 5.5 h trails s25h. What is left of this entry: deploy s25h with the L stretch (x1.07 measured -0.027 on its
draws), add best-of-n on it (O5), and if DMD is run again, start from s25h with T_LO=0.8 or a stronger ANCHOR,
benched at 1 h intervals, since the 2.5 -> 5.5 h span hid wherever the peak was.
