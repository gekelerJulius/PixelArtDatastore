# What a 10-minute budget per image changes, and what it does not (2026-10-26)

The owner's requirement (2026-10-26): generation time does not matter up to **10 minutes per image on this
machine**. The student stays the main line until every option for it is exhausted, because it trains far faster
and fits bigger batches, so it is where we find out what works. Pure distillation from Iris cannot pass Iris, and
Iris is not at the goal either.

**Sharpened the same day:** 10 minutes is the hard cap, not the target. **The ideal is about 1 minute or less per
image**, and fast training that reaches good quality matters most. Every extra cost on the draw has to earn a
measured gain, and the deploy setting is the cheapest one on the flat part of each curve. That leaves about 10x of
headroom over today's 5-6 s draw to spend, not 100x.

This section is a research pass over what that requirement opens up. Every paper below was read from
`papers/pdf/` (index: `papers/README.md`, cited in: time-budget.md).

## The headroom

The student's deploy draw today is 50 steps with CFG, about 100 forwards. The training rate at 512² is 7.3
scenes/s with TREAD (§ 14kc). A forward is roughly a third of a train step, and TREAD is worth 1.32x, so the
estimate is about 16 forwards/s at 512², or **5-6 s per 512² image**. That is an estimate from the training rate, not
a measurement, and the first card window after w3 times it. The 10-minute budget is about **100x** that.
Iris, at 70-105x the student per native pixel, would also fit, so the student was never needed for inference
speed. It is the line we develop because it is fast to *train*.

## What the budget does not change

**1. The gap is in the model, not in the draw.** SigLIP's AUC is 0.996-1.000 for every student arm, and the gap is
object coherence. It grows with native size: the 496 px and 368x240 samples are paint with no objects in them
(student-recipe-review.md). On Iris, best-of-4 picked by SigLIP *itself* only reached 0.754 against 0.820 (past-ddo.md):
most of the gap is in every seed. No amount of selection makes a sample indistinguishable when the critic separates
every seed. Inference compute is a finisher. It is not the fix.

**2. A bigger student is not the lever at our training budget.** Liang et al.'s DiT scaling laws
([2410.08184](https://arxiv.org/abs/2410.08184), eq. 7-8) fit the compute-optimal model size as
N_opt = 0.0009 · C^0.568 and data as D_opt = 186.9 · C^0.432.

Our compute:
* The trunk runs at 1.67 real Mpx/s, which is 26k patch-8 tokens/s.
* At 6·N·T that is about 1.5e13 FLOP/s.
* Over 82k s of train time, that is **C ≈ 1.2e18**.

What the fit says:
* At that budget, the compute-optimal model is about **17M** parameters.
* For 97M to be optimal takes about 2.6e19, or **20 days** of card.
* For 200M, about 9e19, or **72 days**.

By the same fit, the student has seen about 22 tokens per parameter, against roughly 700 at the optimum. It is
short of data and steps, not of parameters, which agrees with "keep training while it improves". The 10-minute
budget lifts the cap on inference size, but training compute binds first.

These numbers are an order of magnitude, not a prediction:
* The fit is ImageNet loss, and our yardstick is SigLIP KID.
* 6·N·T ignores attention and the DeCo decoder, and TREAD's dropped tokens.
* The DiT paper's own finding (bigger models reach a given FID with less compute) leans the other way.

## What it changes

### A. Free levers on the draw, with no training (bench on w3 the day it lands)

* **More steps.** 16 → 50 was worth 0.038 [0.024, 0.051] KID on w2. Ma et al.
  ([2501.09732](https://arxiv.org/abs/2501.09732)) find step gains "flatten after a few dozen". Where ours flattens
  is a 50/100/200 sweep.
* **Higher CFG.** On the corpus trunk it was "higher is better up to the highest tried", and the student has never
  been benched above CFG 3 (student-recipe-review.md). Iris DDO goes 1.5 0.06 → 2 0.04 → 3+ 0.03. Sweep 3/4.5/6,
  with APG (why-guidance-works.md) if 6 oversaturates.
* **Stochastic and Restart sampling.** Xu et al. ([2306.14878](https://arxiv.org/abs/2306.14878)): ODE samplers
  have the smaller discretisation error but plateau, while an SDE's noise contracts accumulated error. Restart
  alternates large noise injections with a strict backward ODE, and beats both at equal time, including on
  SD 1.5. Our draw is a deterministic ODE, and exposure bias is a known problem here (detail-without-a-fight.md).
  This is a few lines in the sampler.
* **Lay out at a size the student can hold, then finish at the target size.** This aims at the measured
  size-dependence of the gap. Draw the scene at half the native side, enlarge it by an integer with NEAREST,
  noise it to t ≈ 0.5-0.7, and denoise at the full native size. This is DemoFusion's progressive upscaling
  ([2311.16973](https://arxiv.org/abs/2311.16973), "upsample-diffuse-denoise", with the low-resolution image noised
  back as the start), without its patch fusion: our model takes the whole image. Our own reading supports it: a
  real image noised to t 0.5 comes back with its detail, so the low-t half can draw detail and the high-t half
  is what does not plan for it (current-recipe.md § A). It costs at most 2x.

Each is a paired bench on scene128 at about 30 min of card. Together they are a 2-3 h window and need no code
beyond the sampler.

### B. Things held back for deploy cost are back on the table

* **Discriminator guidance and rejection sampling at draw time.** These are Kim et al.
  ([2211.17091](https://arxiv.org/abs/2211.17091)) and DiffRS ([2405.17880](https://arxiv.org/abs/2405.17880)). A
  time-dependent discriminator on *noisy* x_t, real against the model's own samples, corrects each step (DG) or
  accepts and rejects it (DiffRS).
  * On ImageNet 256 with DiT-XL/2: FID 2.30 → 1.83 (DG) → 1.76 (DG+DiffRS) at about 5.9 min per 100 samples
    (DiffRS Tab. 3).
  * These are modest gains on a model already near the data, and our student is not.
  * Two things still make it the right next component:
    * It reads noisy x_t. At high t, noise hides the pixel-level tells, so it cannot separate everything the way
      our clean-image DINOv3 critic did in adv1-3 and dmd1-2.
    * High t is exactly where the coherence gap is.
  * The same discriminator is the one SiDA-style training needs (§ D), so building it serves both.
  * The discriminator must not be one of the bench's critics (past-ddo.md).
* **PixelDiT2 grounding** ([2609.24919](https://arxiv.org/abs/2609.24919)): frozen DINOv3-S features of x_t,
  injected through spatial AdaLN at every step.
  * The recipe review rated it the largest of three accelerators, then held it back for the encoder pass it adds to
    every deploy step. That objection is gone.
  * The paper's gain on top of REPA is modest and late: Tab. 4 has 1.73 → 1.59 FID at epoch 480, and none at 200.
  * REG, its sibling, was worse on KID here (+0.032).
  * It is a retrain, so it belongs with the next from-scratch run, not the current chain.
* **Experts by noise band** (eDiff-I, [2211.01324](https://arxiv.org/abs/2211.01324)).
  * How it works: train one shared model, then fine-tune copies for separate noise intervals. Each step runs one
    expert, so the cost per step is unchanged.
  * The result: a 2-expert ensemble at 600k iterations beat the baseline at 800k, at equal samples seen (Fig. 7).
  * Why it fits both of the owner's constraints: each expert trains at student speed, and only inference memory
    grows.
  * It also matches where things sit:
    * The **high-t expert** is where the coherence gap is, and where Iris KD belongs (current-recipe.md: Iris's
      composition lives at high t; below it, Iris carries the photo prior and the speckle).
    * The **low-t expert** stays on reals for grid, palette and dithering.
  * The draw path already exists: `probes/student_swap.py`'s `HI+LO@TAU` samples two checkpoints split at a noise
    level.

### C. Search, last, and with a judge the bench does not use

Under the 1-minute target, best-of-N is limited to an N of a few (10x a 5-6 s draw), and large N chases the
judge's bias anyway:
* Ma et al. name this "verifier hacking": FID rises again past some search depth while the verifier's own score
  keeps improving. Their fix is local search near a pivot noise.
* FK steering ([2501.06848](https://arxiv.org/abs/2501.06848)) beats best-of-n at an equal particle count.
* Diffusion Tree Sampling ([2506.20701](https://arxiv.org/abs/2506.20701)) matches best-of-N at about half the
  compute.

On Iris, DINOv2-S best-of-4 moved the pixel critic 0.599 → 0.558 (past-ddo.md). The plan:
* Keep N small, or search locally.
* Judge with a model disjoint from the bench's critics.
* Read recall beside KID, because selection buys precision with diversity.

### D. Past the teacher

Distillation alone is capped by the teacher's score. SiDA ([2410.14919](https://arxiv.org/abs/2410.14919)) names
this as SiD's ceiling, then passes its teacher by adding real images:
* A one-step EDM2-XXL student reaches FID **1.366**, against the teacher's 1.81 at 63 steps with CFG.
* The loss is an adversarial term on *noisy* x_t, from a discriminator that is the fake-score network's own
  encoder.
* The adversarial term is weighted at 0.01 against the distillation term's 100.
* It starts from an already-distilled, close generator.
* "Using only the adversarial loss ... leads to rapid divergence, even when the single-step generator is
  initialized from SiD."

That reads directly onto our failures:
* adv1-3 and dmd1-2 used a frozen clean-image critic, at weights large enough to dominate, on a student far from
  the reals.
* The critic separated everything within 100 steps.

SPIN-Diffusion ([2402.10210](https://arxiv.org/abs/2402.10210)) is the same idea in DDO's family: real images
against the model's own last round, without preference pairs.

The student is also not capped by Iris where the reals are better, because it trains on reals at every t. The
teacher term is mixed in, never a replacement, and its weight per t falls to 0 wherever the student's held-out
loss beats the teacher's (current-recipe.md).

So the order stands, sharpened:
1. KD at high t, to get close.
2. A noisy-x_t discriminator, first as draw-time guidance (a gate with no generator gradient), then as a
   small-weight adversarial term with the flow and KD losses kept.
3. The corpus.

## The order on the student

1. **When w3 lands** (2-3 h of card, no training):
   * Time one image.
   * Run the § A sweep on w3_r: steps, CFG, Restart, and the two-stage size draw on scene128, all paired against
     w3 at 50 steps with the palette finish.
   * Keep the cheapest setting on the flat part of each curve as the deploy path, within about 1 minute per image.
2. **The gate before Iris KD is built** (CLAUDE.md: a kill-gate is measured on a sample first).
   * Iris draws to τ, and the student finishes. The student's native x_t is avg_pool of Iris's display x_t at
     equal SNR (current-recipe.md).
   * If the hybrid at τ ≈ 0.6 does not move KID toward Iris's, KD at high t will not either, and the gap is in the
     low-t half.
3. **Iris KD at high t, as a high-t expert** fine-tuned from w3, with the low-t half kept as w3. Benched through
   `HI+LO@TAU`.
4. **The noisy-x_t discriminator**: DG/DiffRS at draw time, then the SiDA-style term.
5. **The corpus.** PixelDiT2 grounding rides along with the next from-scratch run.
6. **Search** with a disjoint judge, as the finisher.

**Not on the list:** a bigger student (§ 2 above), and further DDO rounds on Iris (past-ddo.md).

## § A measured on w3 (2026-10-26)

All arms are scene128, paired against w3_r (50 steps, CFG 3, raw weights). The columns are the deltas. The pixel
critic is pixel_ens, and named is the AUC on the named pixel statistics. Lower is closer to the reals everywhere.

| arm | s/image | pixel_ens | KID | named |
|---|---|---|---|---|
| w3_r (reference) | 1.18 | 0.631 | 0.172 | 0.993 |
| CFG 4.5 | 1.18 | +0.093 [+0.061, +0.124] | -0.006 [-0.018, +0.008] | -0.000 |
| CFG 6 | 1.18 | +0.130 [+0.087, +0.172] | -0.009 [-0.023, +0.008] | -0.007 |
| 100 steps | 2.36 | +0.034 [+0.003, +0.065] | -0.002 [-0.010, +0.005] | -0.001 |
| palette finish (student_pal) | +0.0 | -0.101 [-0.196, -0.007] | +0.012 [-0.001, +0.025] | **-0.198 [-0.257, -0.142]** |

* **The draw is measured at 1.18 s per image** at 50 steps on bench sizes up to 512. The estimate was 5-6 s. The
  1-minute target is 50x that.
* **Higher CFG and more steps buy nothing on KID and cost on the pixel critic.** CFG 6's KID gain is bounded at
  -0.023 at best, a seventh of the 0.16 gap to the reals, and it costs +0.13 pixel_ens. 100 steps is a tie on KID
  within ±0.010. So the deploy draw stays at 50 steps, CFG 3. The sweep found no free lever on coherence.
* **The palette finish is the pixel-fidelity fix and costs at most +0.025 KID.** It moves named by -0.198 and the
  pixel critic by -0.101.

The deploy path is therefore **50 steps, CFG 3, plus the palette finish, at about 1.2 s per image**. The two-stage
draw (TWO = 0.5 / 0.7 / 0.85) is running next.

**The two-stage draw buys nothing** (w3, TWO = 0.5 / 0.7 / 0.85, paired against w3_r):

| TWO | s/image | pixel_ens | KID |
|---|---|---|---|
| 0.5 | 0.84 | +0.206 [+0.149, +0.261] | +0.008 [-0.014, +0.026] |
| 0.7 | 1.09 | +0.107 [+0.055, +0.158] | +0.007 [-0.013, +0.023] |
| 0.85 | 1.31 | +0.031 [-0.018, +0.079] | +0.001 [-0.015, +0.017] |

A half-size layout is no more coherent than a full-size one, so the gap is not a size the student can hold. The
NEAREST-enlarged blocks survive renoising at the lower TWO and cost the pixel critic. Dropped.

## The gate before Iris KD (2026-10-26): passed, and by a wide margin

`scratchpad/gate_hybrid.sh` takes the DDO Iris arm's scene128 draws (`s128_ddo_cfg4.5`, palette-finished, native
size), noises each to T_START, and lets w3 finish (`student_swap.py`'s START). This is SDEdit from Iris's final
image, not Iris's own trajectory cut at τ. At equal t the signal left is the same, and it needs no new Iris run.

| arm | KID | pixel_ens | SigLIP | recall | R@1 |
|---|---|---|---|---|---|
| w3_r | 0.172 | 0.631 | 0.996 | 0.173 | 0.484 |
| Iris DDO, CFG 4.5 | **0.033** | 0.515 | 0.869 | 0.690 | 0.930 |
| Iris to t 0.9, w3 finishes | 0.128 | 0.625 | 0.990 | 0.240 | 0.773 |
| Iris to t 0.8, w3 finishes | 0.093 | 0.616 | 0.983 | 0.352 | 0.867 |
| Iris to t 0.6, w3 finishes | **0.049** | 0.661 | 0.961 | 0.605 | 0.906 |

* With Iris's layout kept to t 0.6, w3 closes **89%** of the KID gap to Iris (0.172 → 0.049, against 0.033). Its
  prompt following goes from 0.48 to 0.91 R@1. The student's low-t half is close to sufficient. The gap is the
  high-t layout, and so is prompt following.
* What the student's own denoiser lacks at high t is small in x0 error. Its held-out L@0.9 is 0.1023, against
  Iris-LoRA's 0.0986 (bias.json), and L@0.7 is 0.0446 against 0.0416. Most of that error is posterior variance,
  and coherence lives in the part that is not. This is also why off-policy KD on reals' x_t, at w = 1, changed
  nothing in an hour (student-architecture.md, `all_kd2`). For the same x_t, Iris's unguided x0 and the real
  target share the same mean.
* The teacher that won here is the **DDO LoRA with CFG 4.5 and STYLE_CFG 9**, not the unguided tmu1 LoRA the
  first cache was made with. So the next KD cache uses the guided DDO teacher, at t >= 0.6 only.

**Next:** a guided DDO-Iris cache on 3,072 corpus images (biggest first, t in [0.6, 0.98]). Then a high-t expert
(`T_FLOOR=0.6`) fine-tuned for 1 h from w3 with KD_P 0.3, against the same expert on reals only, both drawn as
`HI+LO@0.6` with w3 below (`scratchpad/gate_kd.sh`). The control isolates what Iris adds over the specialisation
itself.

## Iris KD as a high-t expert (2026-10-26): Iris adds a little, and the expert costs as much

`scratchpad/gate_kd.sh` cached 3,072 guided DDO-Iris x0 targets at t in [0.6, 0.98] (CFG 4.5, STYLE_CFG 9; 0.48
img/s, 1.8 h). It then fine-tuned two high-t experts from w3 for 1 h each (`T_FLOOR=0.6`, LR 1e-4 rewarmed over
300 s, 900 s sqrt cooldown). hi_kd took the KD target on 30% of batches; hi_re trained on reals only. Each was drawn
above t 0.6, with w3 below.

| arm | pixel | KID | recall | precision | R@1 |
|---|---|---|---|---|---|
| w3_r | 0.631 | 0.172 | 0.173 | | 0.484 |
| hi_re (control) | 0.750 | 0.183 | 0.175 | 0.602 | 0.586 |
| hi_kd | 0.676 | 0.169 | 0.171 | 0.648 | 0.531 |

Paired differences:

| pair | pixel_ens | KID | R@1 |
|---|---|---|---|
| hi_kd − hi_re | -0.030 [-0.073, +0.010] | **-0.014 [-0.030, -0.002]** | -0.055 [-0.156, +0.047] |
| hi_kd − w3_r | +0.049 [+0.005, +0.091] | -0.003 [-0.017, +0.011] | +0.047 [-0.055, +0.141] |
| hi_re − w3_r | +0.079 [+0.046, +0.114] | +0.011 [-0.004, +0.026] | +0.102 [+0.000, +0.195] |

* **Iris's targets beat the control on KID**, but by -0.014. The hybrid gate's headroom was 0.123 (0.172 → 0.049),
  so this recovers about 11% of it.
* **The specialisation costs about as much as Iris adds.** The control is worse than w3 on pixel (+0.079) and leans
  worse on KID. hi_kd is therefore at w3 on KID and worse on pixel. Re-warming a cooled release to 1e-4 and
  cooling it again for only 15 min probably accounts for most of this. dmd1's ADV_W=0 control showed the same
  shape at 3e-5.
* Held-out L@0.9 did not move in either arm (0.1023 → 0.1021). At high t, the student's x0 error is saturated, so
  more regression toward a teacher or toward reals has little left to take.
* Scaling the cache to 30-50k images would cost 17-29 h of card, for a slope measured as 11% of the headroom per
  3k images, at KD_P 0.3. That is not the best next hour. The cache stays (`scratchpad/iris_kd_ddo`) for a later
  combination.

**Next: DDO on the student** (`DDO=dir`, `probes/student.py`). It is the method that took Iris from KID 0.07 to
0.03. It needs no teacher and no outside critic: the net's likelihood ratio against frozen w3 is the discriminator.
It grades the student's own samples, the thing regression never sees. If it moves the high-t layout, it is the step
past the teacher that § D asks for. The noisy-x_t discriminator (DG) uses the same sample pool and is the fallback.

## DDO round 1 trained, bench deferred; where the separation lives (2026-10-26)

ddo1 (`scratchpad/ddo1.sh`) drew a pool of 2,048 w3 samples at CFG 1 (0.95 s each, 32 min), then trained 1 h from
w3 with DDO against frozen w3 (alpha 4, tau 1e-3, LR 3e-5, 600 s sqrt cooldown). The owner took the card back after
training, so its bench is `scratchpad/resume_ddo1.sh`, and nothing below is a quality result yet.

* **Held-out loss is untouched**: L@0.9 0.10242 → 0.10237, L@0.5 0.01975 → 0.01973. DDO did not cost likelihood.
* **The log has Iris round 2's saturation shape already in round 1.** Averaged per 1,200 steps, d_fake fell from
  -2.5 to -7.7 while d_real sat near -0.3. At those values the fake term's gradient weight per unit of error is
  4 σ(-7)/τ ≈ 3.6 and the real term's σ(0.3)/τ ≈ 570: about 150 to 1. After the first few hundred steps the round
  was mostly MSE on reals tethered to w3, which is what past-ddo.md found had nothing left to fix. The prediction
  is that ddo1 benches near w3.
* **The reading under test**: the student's samples are separable where pixel-level tells survive the noise (low t),
  the model wins the fake term there cheaply, and the high-t layout, which is the gap (89% of KID, the hybrid gate
  above), gets none of the signal. `probes/ddo_tbins.py` scores d and its real-vs-fake AUC per t on scene128 (reals
  against w3's deploy draws). If the AUC is high below t 0.6 and near chance above, the next arm is DDO with
  `T_FLOOR=0.6`, drawn `HI+LO@0.6` over w3. That needs no code: `sample_t` is shared. If d does separate at high
  t and the bench is still flat, DDO is not the lever on the student and the noisy-x_t discriminator is next.

**Iris's own draw is inside the budget.** No Iris draw was timed until now. chain_cfg's log does it: 128 scene128
draws (25 steps, CFG and STYLE_CFG, so three forwards a step, sizes 128-512) took about 34 min, **about 16 s per
image** including the load. Iris DDO at CFG 4.5 is the best generator measured on every axis (KID 0.033, pixel_ens
0.515, R@1 0.93) and is already within the ~1 min ideal. The Iris-layout hybrid would be ~10 s, but its pixel
critic is worse than either parent's (0.661). So draw time does not argue for the student. Training speed does,
which is the owner's reason for keeping it as the main line.

### ddo1 benched (2026-10-27): no KID, worse texture; the separation is at low t

`scratchpad/resume_ddo1.sh`, raw, 50 steps, CFG 3, paired against w3_r on scene128:

| ddo1 − w3_r | pixel_ens | SigLIP AUC | KID | recall | R@1 |
|---|---|---|---|---|---|
| | **+0.108 [+0.069, +0.149]** | -0.000 [-0.003, +0.002] | +0.001 [-0.012, +0.012] | -0.002 [-0.004, +0.000] | +0.000 [-0.086, +0.086] |

The prediction held on KID and prompt following, which tie, and was too kind on texture: the pixel critic is clearly
worse. `probes/ddo_tbins.py` (ddo1 against frozen w3, d per picture averaged over 4 noise draws, 128 reals against
w3's CFG-3 deploy draws):

| t | 0.1 | 0.3 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 0.95 |
|---|---|---|---|---|---|---|---|---|
| d_real | +2.12 | +0.50 | +0.17 | +0.05 | -0.08 | -0.32 | -0.33 | -0.13 |
| d_fake | -3.93 | -1.86 | -1.53 | -1.34 | -1.23 | -1.07 | -1.14 | -1.89 |
| AUC(d) | 0.966 | 0.945 | 0.922 | 0.851 | 0.819 | 0.692 | 0.627 | 0.648 |
| AUC(w3 err) | 0.529 | 0.519 | 0.538 | 0.547 | 0.554 | 0.564 | 0.572 | 0.581 |

* w3's own error barely tells its draws from reals at any t (0.52-0.58), so everything in AUC(d) is what the round
  learned. It learned the low-t tells best (0.97 at t 0.1) and the high-t ones least (0.63 at 0.9).
* Above t 0.7 d_real is **negative**: ddo1 is worse than w3 on reals there, and only more so on the fakes. At high t
  it learned to push the fakes away by getting worse in general, not by being more right about the reals.
* At low t d_real is +2.1: it got better on reals where the pixel tells live, and the draws' texture got worse.
  The likelihood-ratio critic at low t rewards matching the reals' per-pixel statistics under little noise, which is
  not what the pixel critic grades on a whole drawn picture.

**Next:** the same round squeezed to t in [0.6, 1] (`T_FLOOR=0.6`, `scratchpad/ddo_hi.sh`), drawn `HI+LO@0.6`
with w3 below, so the texture is w3's and the signal can only go to the layout. The comparison is w3_r and hi_re
(the reals-only high-t expert, which itself cost pixel +0.079 at its rewarmed 1e-4; this arm is 3e-5 without the
rewarm).

### ddo_hi benched (2026-10-27): ties the reals-only expert; fixed-pool DDO is closed on the student

`scratchpad/ddo_hi.sh`, 3,600 s at 3e-5 with every t in [0.6, 1], drawn `HI+LO@0.6` over w3, 50 steps, CFG 3:

| ddo_hi − | pixel_ens | SigLIP AUC | KID | recall | R@1 |
|---|---|---|---|---|---|
| w3_r | **+0.113 [+0.072, +0.155]** | -0.001 [-0.007, +0.002] | +0.012 [-0.002, +0.023] | -0.001 [-0.003, +0.001] | +0.047 [-0.047, +0.141] |
| hi_re | +0.034 [-0.009, +0.077] | -0.002 [-0.007, +0.002] | +0.001 [-0.016, +0.015] | +0.001 [-0.002, +0.005] | -0.055 [-0.141, +0.031] |

Against hi_re, the reals-only high-t expert, the DDO term buys nothing: KID is +0.001 within ±0.016, an eighth of the
0.123 that Iris's layout closes (0.172 → 0.049), and the pixel cost against w3 is the swap's own, which hi_re already paid (+0.079).
The log says why, and it is the same shape as ddo1 and Iris's round 2: d_fake sat between -5 and -11 against
d_real near 0. At d_fake -9 the fake term's gradient is e^-9 ≈ 1e-4 of its unsaturated value, so the run was
reals-only flow loss tethered to w3. That is hi_re by another name, and it scored like it.

The cause is the pool rather than the critic. 2,048 fixed fakes from w3 can be told apart by learning those pictures,
and they never get harder as the net improves, so nothing makes the critic's win carry over to the net's own draws.
**Next for this line:** online rounds (`DDO_ROUND_S`: every few minutes the reference becomes the current net and
the pool is redrawn from it, the paper's multi-round DDO compressed from a day to minutes) with ADA's controller on
the critic's confidence (`DDO_P`: tau rises when mean s(-d_fake) passes the target, so the fake term never goes
flat). It runs after the encoder gate. If it is also flat, the noisy-x_t discriminator is next.

## The student's text encoder carries half of Iris's caption information (2026-10-27)

The Iris-layout hybrid put the student's prompt-following gap at high t, where only the text says what goes where
(R@1 0.48 → 0.91). `probes/text_probe.py` asks the encoders directly, on CPU: 3,000 live, gated, qwen3-vl-captioned
rows, each encoder's caption states mean-pooled, a ridge (alpha by CV) to the image's stored SigLIP2 vector, and
retrieval of the right image among the 1,000 held out. Paired bootstrap against the student's own features:

| features | width | R@1 | R@5 | dR@1 vs student [95% CI] |
|---|---|---|---|---|
| student: 0.6B L14+L21, layer-normed mean | 1,024 | 0.146 | 0.354 | |
| 0.6B best single layer (L10) | 1,024 | 0.217 | 0.435 | +0.071 [+0.053, +0.090] |
| 0.6B L28 | 1,024 | 0.196 | 0.422 | +0.050 [+0.031, +0.068] |
| Iris 4B L2 | 2,560 | 0.212 | 0.435 | +0.066 [+0.049, +0.086] |
| Iris 4B L32 (best) | 2,560 | 0.346 | 0.586 | +0.200 [+0.175, +0.226] |
| Iris 4B mean of its 12 layers | 2,560 | 0.332 | 0.580 | +0.186 [+0.161, +0.211] |
| Iris 4B L32, random projection to 1,024 | 1,024 | 0.328 | 0.570 | +0.182 [+0.157, +0.206] |

* **At equal width the 4B is +0.11 R@1 over the 0.6B's best layer and +0.18 over what the student reads.** The
  projection control takes the ridge's extra room away and costs only 0.018.
* The student's recipe is below most single layers of its own encoder. Averaging two layer-normed layers loses
  something a pooled linear read needs. This read is pooled and linear, and the DiT reads per-token states through
  attention, so the probe bounds information, not what the net makes of it. That is what the gate below is for.
* Every 0.6B layer is below the 4B's L11-L35. Choosing better 0.6B layers would close about a third of the gap.

**The gate** (`scratchpad/gate_enc.sh`, `TEXT_ENC=iris` / `ROWS_N` / `TXT_RESET` in `probes/student.py`): the first
150k corpus rows re-cached through the 4B (L32, layer-normed, fixed random projection to 1,024, so the net keeps its
shape and the full cache stays 145 GB). Two 1.5 h arms from w3 on those rows, with the text input layer
re-initialised in both, so neither keeps a head start. One reads the 4B, the control the 0.6B. The yardstick is R@1
and KID, paired against the control. If it passes, the full re-cache is ~3 h of card. The deploy cost is the 4B's
one forward per prompt (~8 GB, loaded then dropped before the draw), well inside the minute.

### The encoder gate (2026-10-27): the 4B ties the 0.6B in the net, so the re-cache is not booked

Both arms trained 1.5 h from w3 on the same 150k rows, with the text input re-initialised. Scored on `scene128`
with `bench.py --diff`, paired against the 0.6B control. The `cos` column is new: the image's SigLIP2 cosine to its
own prompt's text vector. It is continuous, so it bounds a tie that R@1's ±0.09 cannot.

| vs enc_q06 | pixel_ens | KID | R@1 | cos |
|---|---|---|---|---|
| enc_iris (4B L32, rp 1,024) | -0.009 [-0.049, +0.034] | -0.011 [-0.028, +0.008] | +0.000 [-0.086, +0.094] | +0.000 [-0.006, +0.005] |
| w3_r (no reset, all rows) | -0.027 [-0.062, +0.009] | -0.022 [-0.038, -0.004] | +0.047 [-0.047, +0.148] | +0.003 [-0.002, +0.008] |

* **Inside the net, the 4B is equivalent to the 0.6B within ±0.006 cos.** That is a tenth of the +0.057
  [+0.049, +0.065] cos that Iris's layout to t 0.6 buys over w3_r on the same scale (hyb0.6). The probe's +0.18 R@1 of
  extra caption information does not reach the picture. Either the DiT does not read it, or 1.5 h is too short to learn
  to. KID leans the 4B's way at a third of a bench's noise, which is not enough to book 3 h of card and 390 GB.
* Prompt following is also flat along w3's own training: w1_r → w3_r is +0.002 [-0.002, +0.007] cos. More of the
  same training does not close the layout gap. What does close it is a better high-t trajectory (Iris's, or a high-t
  expert), not a better caption read.

### Online DDO with a tau controller (2026-10-27): the controller runs away, and must

The owner asked whether DDO's too-easy critic could be balanced the way a GAN's is, by holding the critic back until
the generator catches up. `DDO_ROUND_S` refreshes the reference and the pool from the current net every 600 s.
`DDO_P` is ADA's controller: tau moves by exp(K (p - 0.7)) per step, where p = mean σ(-d_fake). There were two
runs off w3, ddo-on over all t and ddo-onhi at t ≥ 0.6. Both were stopped inside round 0:

| run | steps | tau | d_real | d_fake | grad norm |
|---|---|---|---|---|---|
| ddo-on (all t) | 0 → 1,600 | 1e-3 → 7.6e3 | -0.8 → -1.8 | -2.7 → -4.9 | 390 → 26 |
| ddo-onhi (t ≥ 0.6) | 0 → 1,400 | 1e-3 → 2.9e2 | +1.8 → -3.0 | -2.9 → -3.1 | 300 → 82 |

d is a per-image MSE difference over tau. So d near -3 at tau 290 means the net's error is about 870 above the
reference's, **on the reals as well as the fakes**. That is not a stronger critic. The net has learned to be wrong.
DDO's critic is the generator, and its fake term rewards a larger error on the fakes, which is free and unbounded.
While that term was saturated it was harmless (ddo1, ddo_hi). Once the controller woke it up, it won 4:1 over the
real term, and the net matched every rise in tau. GAN balancing assumes a critic whose strength is a separate
network's skill. DDO's strength is a scale the generator can grow without limit. **DDO is closed on the student**,
fixed-pool and online alike. The balanced-critic idea goes to a separate discriminator on noisy x_t (below).

### Discriminator guidance (2026-10-27): it buys texture the palette finish already buys, and costs layout

`probes/dg_gate.py` was the kill-gate for a separate x_t discriminator. On scene128, a logistic probe of w3's
mean-pooled block-12 features separates the reals from w3's deploy draws at a cross-fitted AUC of 0.81 at t 0.6 and
0.74 at t 0.95. DDO's likelihood ratio managed 0.63 at t 0.9. `probes/dg.py` fitted DG's heads (Kim et al.,
2211.17091), one linear head per t on the frozen w3 block 12. The fit used 2,048 corpus captions and w3's own deploy
draws of them, with scene128 never fitted on. Cross-fitted AUC ran from 0.94 at t 0.3 to 0.81 at t 0.95.
`student.generate(dg=)` adds W t²/(1-t) ∇ logit to the CFG x0, which is W ∇ log D/(1-D) on the score.
`student_swap.py` exposes it as `DG=W[:HEAD]`. It draws at 1.6-2.2 s per image against 1.18 s.

Paired against w3_r (`--diff`):

| arm | pixel_ens | KID | named | R@1 | cos |
|---|---|---|---|---|---|
| W 0.1, W 1 | ties | ties | ties | ties | ties |
| W 10, all t | -0.171 [-0.232, -0.113] | +0.035 [+0.020, +0.050] | | -0.102 | -0.008 |
| W 10, t < 0.6 only | +0.016 [-0.001, +0.033] | -0.007 [-0.012, -0.002] | +0.000 | +0.008 [-0.031, +0.047] | -0.000 |
| W 30, t < 0.6 only | +0.003 [-0.012, +0.018] | -0.008 [-0.017, +0.002] | +0.001 | -0.023 [-0.078, +0.024] | +0.000 |
| W 10, t ≥ 0.6 only | -0.156 [-0.212, -0.103] | +0.039 [+0.023, +0.052] | +0.005 | -0.102 [-0.195, -0.008] | -0.007 [-0.012, -0.002] |
| W 10, t ≥ 0.6, + palette finish, vs w3_pal | +0.008 [-0.065, +0.080] | +0.028 [+0.010, +0.043] | -0.060 [-0.109, -0.012] | -0.117 [-0.219, -0.016] | -0.006 [-0.011, -0.001] |

* **The whole effect is in the high band, and it comes from one head.** It improves the pixel critic and worsens
  KID, recall (0.17 → 0.09) and prompt following together. The low band ties at W 10 and 30, and its KID lean of
  -0.007 is a twentieth of the gap.
* **The pixel gain is the palette finish's gain, so it does not add on top of it.** Through the finish, DG ties w3_pal
  on the pixel critic and keeps every cost. What the head reads at high t is pixel texture that survives the noise,
  not layout. Its gradient pushes the draw toward reals' texture at the expense of content. The AUC was real, but it
  was the wrong signal.
* **DG is closed**, and so is DiffRS, which rejects on the same head. A SiDA-style training term with this
  discriminator would follow the same gradient. A layout discriminator would need features that ignore texture, for
  example on a NEAREST-downsampled x0. That is a new gate and has not been booked.

## The gradient noise scale (2026-10-27): the layout is learned at 1% signal per step

The contact sheet of reals, w3_pal and Iris DDO says where the gap is. w3 gets each scene's composition and colours,
and its objects melt: the dog in a raincoat is a yellow smear and the mushroom person is a red blob. Iris draws the
same prompts with clean objects. `GNS=K` in `probes/student.py` takes K micro-batches at frozen weights and prints
McCandlish et al.'s simple noise scale (1812.06162), B = tr(Σ) / |G|², in batches of 8,192 tokens. `GNS_T` pins t.
`KD_W` fixes the KD mix. All runs are at w3 on the corpus with REPA on, as the trunk trains (`scratchpad/gns_t.sh`,
`scratchpad/gns_kd.sh`).

| draw | B (batches) | \|G\|² | tr(Σ) |
|---|---|---|---|
| training's own t mix (K 256) | 40 | 0.020 | 0.80 |
| t 0.1 | 2.9 | 5.29 | 15.1 |
| t 0.3 | 3.6 | 0.128 | 0.46 |
| t 0.5 | 11 | 0.0146 | 0.16 |
| t 0.7 | 26 | 0.0052 | 0.14 |
| t 0.85 | 94 | 0.0027 | 0.26 |
| t 0.95 | 100 | 0.0105 | 1.06 |
| KD cache draws (t 0.6-0.98), real target (KD_W 0) | 59 | 0.012 | 0.73 |
| the same draws, guided Iris's x0 as the target (KD_W 1) | 1.9 | 5.33 | 9.9 |
| the same draws, half and half (KD_W 0.5) | 2.5 | 1.24 | 3.1 |

* **The batch is two big scenes, and at high t it would need a hundred.** Low t, where the texture is learned, is
  close to efficient at 8k tokens. Above t 0.7, each step's mean gradient is 1-4% of its noise. That is the
  layout, and it is what the samples lack.
* **Accumulation is not the fix on one card.** Below the noise scale, steps fall in proportion to the batch while
  each step costs the batch in time. The card is already at 100%, so ACCUM (now in `student.py`) buys samples, not
  wall clock. It is kept for a run where the optimizer's step count matters, and the trunk is not using it.
* **The noise at high t is the target's.** One real image stands in for every picture consistent with x_t.
  Against the same t, noise and captions, Iris's x0 gives a mean gradient 435x stronger and a noise scale of 1.9
  batches instead of 59. Part of that |G| is guidance, because the cache is CFG 4.5 / STYLE_CFG 9, so the student
  is being pulled to a guided x0 and not to a posterior mean. The hi_kd gate drew that expert at CFG 3 on top (the
  next section asks whether that hid its gain). A guided target costs 2.1 s of Iris per 512 px image (0.48 img/s,
  biggest first), against about 0.15 s per image for a real-image step.

### Was hi_kd's tie double guidance? No (2026-10-27)

hi_kd learned CFG 4.5 targets and was then drawn at CFG 3. If the second guidance overshot, a lower draw CFG would
show the KD expert's gain. Both experts were redrawn at CFG 1 and 1.5, swapped onto w3 at t 0.6
(`scratchpad/kd_cfg.sh`). The values are diffs on scene128, with paired 95% CIs.

| arm | pixel | KID | R@1 |
|---|---|---|---|
| hi_re at CFG 1 − w3_r | +0.039 [-0.063, +0.138] | +0.072 [+0.051, +0.088] | -0.266 [-0.367, -0.164] |
| hi_kd − hi_re, both at CFG 1 | -0.034 [-0.071, +0.002] | +0.012 [-0.004, +0.027] | -0.047 [-0.117, +0.016] |
| hi_re at CFG 1.5 − w3_r | -0.031 [-0.120, +0.054] | +0.046 [+0.030, +0.063] | -0.148 [-0.242, -0.055] |
| hi_kd − hi_re, both at CFG 1.5 | +0.001 [-0.041, +0.045] | -0.004 [-0.018, +0.009] | -0.047 [-0.133, +0.031] |

* **Lowering guidance hurts both experts by the same amount.** KID rises by 0.05-0.07 and R@1 drops by 0.15-0.27.
  KD minus reals stays within ±0.02 KID at every CFG. That bound is a sixth of the 0.123 that Iris's layout closes.
* So hi_kd's tie is not a guidance artefact. The guided target's strong gradient (|G|² 435x) is mostly the
  guidance gap, which the draw's CFG already supplies, and not layout knowledge the student lacks. An unguided
  (CFG 1) Iris target, the posterior mean, is the remaining form of this idea. Its noise scale is measured next.

### The unguided Iris target, and where the high-t loss sits (2026-10-27)

`scratchpad/kd_unguided.sh` drew a CFG 1 Iris cache (1,024 images at t 0.6-0.98, 1.31 img/s, so 290 h for the
corpus) and took w3's noise scale on it, K 128:

| target on the cache's draws | B (batches) | \|G\|² | tr(Σ) |
|---|---|---|---|
| the real image (KD_W 0) | 37.6 | 0.026 | 0.96 |
| unguided Iris's x0 (KD_W 1) | 16.0 | 0.237 | 3.8 |

* **Without guidance, the teacher cuts the noise scale 2.3x, not 31x.** Its mean gradient is 9x the reals' own. If
  Iris's x0 were the corpus's posterior mean, the two would be the same vector. That 9x is therefore mostly Iris's
  distance from the corpus (CFG 1 Iris is washed out), and pulling the student there teaches Iris's bias, not the
  layout. At 290 h of cache, this lever is not booked.
* **The high-t band is on a floor, not short of samples.** w3's held-out L_S at t 0.9 went 0.1059 → 0.1023 from
  3.5 h to 26 h of trunk, while t 0.1 fell 32% (0.00158 → 0.00108). hi_re, 1 h above t 0.6 with 2.5x the high-t
  samples per step, moved t 0.7 by 0.2% (0.04459 → 0.0445). Iris's L_T on the same scale is 0.0416 at t 0.7 and 0.140
  at t 0.95, against w3's 0.0446 and 0.1437. The objects Iris draws and w3 melts are worth 3-7% of held-out MSE.
* That reopens § 2's "bigger is not the lever". The scaling fit is about loss at a data-limited optimum, and at high
  t w3 is neither falling with more data nor with more samples. `probes/grow.py` doubles w3's depth as the same
  function (each block followed by a zero-output copy), so 1 h of hi_re's recipe on it tests capacity alone.

### The capacity gate: the loss moves and the samples do not (2026-10-27)

deep_hi is w3 grown to 24 blocks (182M parameters, `probes/grow.py`), trained exactly as hi_re was: 1 h above t
0.6, LR 1e-4, 900 s sqrt cooldown. It runs at 0.36 s/step against w3's 0.30 (`scratchpad/deep_hi.sh`). It is drawn
above t 0.6 with w3 below.

| held-out L_S at t | 0.7 | 0.8 | 0.9 | 0.95 |
|---|---|---|---|---|
| w3 | 0.04459 | 0.06491 | 0.10233 | 0.14369 |
| hi_re (1 h, 12 blocks) | 0.04450 | 0.06463 | 0.10204 | 0.14349 |
| deep_hi at 30 min | 0.04421 | 0.06395 | 0.10089 | 0.14135 |
| deep_hi at 1 h | 0.04413 | 0.06389 | 0.10078 | 0.14117 |
| Iris L_T | 0.0416 | - | - | 0.140 |

On scene128, as paired diffs:

| | pixel | KID | R@1 |
|---|---|---|---|
| deep_hi − w3_r | +0.024 [-0.019, +0.068] | +0.014 [-0.002, +0.027] | +0.000 [-0.094, +0.094] |
| deep_hi − hi_re | **-0.055 [-0.096, -0.016]** | +0.003 [-0.010, +0.013] | **-0.102 [-0.188, -0.016]** |

* **The depth is used.** The 12-block expert moved 0.2% in its hour, and the 24-block one moved 0.8-1.6%, most of it in
  the first 30 min. That closes 11-63% of the distance to Iris's held-out error, depending on t.
* **The samples ignore it.** KID ties hi_re within ±0.012, a tenth of the 0.123 that Iris's layout closes, and R@1
  drops 0.10. The extra capacity bought the posterior mean, the part of high-t MSE that is a blurrier average, and
  not the objects. Held-out x0 MSE at high t does not rank layouts: Iris and w3 are 3-7% apart on it and 0.12 apart on
  KID.
* So "the student is too small" is not shown at this horizon. One hour cannot rule out a grown trunk trained for days,
  but nothing here predicts it would pay. The yardstick that would is a layout metric on the draws, not on L_S.

## A pretrained layout stage: SANA-0.6B untuned, finished by w3 (2026-10-27)

Neither Iris targets nor double depth put objects into the student, which has only seen 1.36M pixel-art images.
`probes/layout_gate.py` asks whether a small model pretrained on general images can lay out instead. SANA-0.6B at
512 px (DC-AE f32, Gemma-2-2B text) draws each scene128 prompt untuned, at 20 steps and CFG 4.5, in **0.70 s**. w3
renoises the draw to T_START and finishes it, through student_swap.py's START path (`scratchpad/layout_gate.sh`).

| | pixel | siglip | KID | recall | R@1 |
|---|---|---|---|---|---|
| w3_r (student alone) | 0.631 | 0.996 | 0.172 | 0.173 | 0.484 |
| hyb0.6 (Iris to t 0.6, w3 finishes) | 0.661 | 0.961 | 0.049 | 0.605 | 0.906 |
| sana0.6 (SANA to t 0.6, w3 finishes) | 0.854 | 0.985 | 0.082 | 0.530 | 0.914 |
| sana0.8 | 0.756 | 0.989 | 0.102 | 0.327 | 0.875 |

As paired diffs against w3_r, sana0.6 is KID **-0.091 [-0.109, -0.075]** and R@1 **+0.430 [+0.336, +0.523]**. Against
hyb0.6, R@1 ties (+0.008 [-0.039, +0.055]) and KID is +0.033 [+0.024, +0.042].

* **The layout is there, untuned, at a fifteenth of Iris's parameters.** SANA's prompt following on scene128
  matches Iris's, and it takes 0.70 s.
* **What the pixel critic finds is SANA's look.** At t 0.6 the composition and its tones survive the finish, and
  SANA's stock "pixel art" is a muddy dark texture with more detail than the corpus draws. That puts pixel AUC at
  0.854 against 0.631. Finishing from t 0.8 keeps less of it (0.756), but also keeps less layout (R@1 0.875, KID
  0.102). This is a style gap, which fine-tuning closes and a finish cannot. `probes/sana_ft.py` is a LoRA of SANA on
  the corpus, on an integer NEAREST canvas that the draw shares (`sana_ft.canvas`).

### The LoRA over its first two hours (`scratchpad/sanaft_gate.sh`)

Each checkpoint is benched raw, finished by w3 from t 0.6 and 0.8, and each of those again through student_pal's
palette finish (Oklab k-means at the prompt's colour budget, Potts 0.024).

| arm | pixel | siglip | KID | recall | R@1 |
|---|---|---|---|---|---|
| ft1053 (30 min) raw | | | 0.284 | | 0.883 |
| ft1053 + w3 from 0.6 | 0.816 | | 0.134 | | 0.836 |
| ft1053 + w3 0.6 + palette | 0.654 | | 0.123 | | 0.852 |
| ft4275 (2 h) raw | 0.867 | 1.000 | 0.248 | 0.445 | 0.898 |
| ft4275 + w3 from 0.6 | 0.797 | 0.992 | 0.118 | 0.426 | 0.891 |
| ft4275 + w3 0.6 + palette | **0.620** | 0.988 | **0.105** | 0.390 | **0.891** |
| ft4275 + w3 0.8 + palette | **0.564** | 0.992 | 0.130 | 0.258 | 0.852 |
| ft8615 (4 h) raw | 0.872 | 0.999 | 0.248 | 0.425 | 0.883 |
| ft8615 + w3 from 0.6 | 0.795 | 0.986 | 0.114 | 0.423 | 0.883 |
| ft8615 + w3 0.6 + palette | **0.553** | 0.984 | **0.102** | 0.400 | 0.875 |
| ft8615 + w3 0.8 + palette | **0.491** | 0.991 | 0.127 | 0.281 | 0.828 |
| untuned sana0.6 + palette | 0.852 | | | | |

* **The tuning is what lets the palette finish work.** Untuned SANA through the same finish stays at 0.852; at 30
  min of LoRA it is 0.654. A draw has to sit near a palette before snapping it to one stops reading as a filter.
* **Every column still moves the right way at 2 h.** ft4275's 0.6 + palette against ft1053's is KID -0.019 [-0.029,
  -0.008], R@1 +0.039 [-0.008, +0.094], pixel -0.047 [-0.101, +0.005]. The LoRA keeps training.
* **At 4 h the gain is in the pixel critic, now under the finish's own floor.** ft8615's 0.6 + palette is 0.553
  against ft4275's 0.620, and its 0.8 + palette 0.491 - both under 0.571, what the same finish scores on the
  reals themselves (paradigm.md gate 1). KID 0.105 → 0.102 and R@1 0.891 → 0.875 are inside noise; held-out flow
  loss is still falling (0.7175 at 2 h, 0.7158 at 4 h), so training continues.
* **0.6 + palette is the first arm inside two of the three yardsticks** (pixel ≤ 0.70, R@1 ≥ 0.85). Its KID is
  0.105 against the 0.08 bar, and against Iris's hybrid + palette (hyb0.6_pal 0.735 / 0.054 / 0.883) it is better
  on pixel and ties on R@1. SigLIP still separates every arm at 0.99, Iris's own draws included (0.87).
