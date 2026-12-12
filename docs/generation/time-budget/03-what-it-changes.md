# What it changes

previous: [What the budget does not change](02-what-the-budget-does-not-change.md) · part of [What a 10-minute budget
per image changes, and what it does not (2026-10-26)](../time-budget.md) · next: [The order on the
student](04-the-order-on-the-student.md)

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
