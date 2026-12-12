# The train loop audited, and the bench read whole (2026-10-26)

previous: [The trunk never stalled: the SigLIP probe was saturated
(2026-10-26)](21-the-trunk-never-stalled-the-siglip-probe-was-satur.md) · part of [The student's training recipe,
reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md)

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
`./gpu-job.sh chain-w3 env PYTHONPATH=. I0=3 S=81000 prev=w2_r sh scratchpad/chain_wsds.sh`, which redoes w2_dep,
because it has no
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
