# Every adversarial attempt, why it went as it did, and what carries to A and B

previous: [Where A's gap is: not B, not the step count](26-where-a-s-gap-is.md) · [index](../8-any-vs-raster.md)

Written 2026-11-24, while pick2 ran. The owner asked for this review: the easy changes to A are used up (part 26),
best-of-k by a critic is running, and DUO once worked well on Iris. So: which ways of training against a critic did
we try, which worked and why, and which carry over to the chain's models? Two things are different now:
* A draws binary links and B draws one colour per region. Both outputs are discrete, so no gradient flows through
  the sample itself.
* Both models are small and trained from scratch. Neither has a strong pretrained base to hold it in place.

## What was tried

| attempt | model | what it did | result | why |
|---|---|---|---|---|
| **DDO round 1** | Iris LoRA (3B) | the model's own likelihood ratio against a frozen copy is the discriminator; reals vs a fixed pool of its own samples | **worked**: KID 0.07 to 0.03 ([past DDO](../../../past-ddo.md)) | the critic is refit for free (it is the model), there is nothing outside to game, and the LoRA on a strong base holds it in place |
| DDO rounds 2+, online rounds, ddo1 | Iris, the 97M student | the same, repeated | nothing; on the student, pixel +0.108 worse ([08](../../../time-budget/08-ddo-round-1-trained-bench-deferred-where-the-separ.md)) | d_fake saturates (-5 to -12), so only the real term trains; the separation sits at low noise (fine detail); a larger error on fakes costs nothing, so softening tau let the model degrade |
| **DUO h18** | Iris LoRA | pathwise gradient through 2 rollout steps into SigLIP2-feature heads and a pixel critic; R1, adaptive weight, an accuracy controller | **best ever**: pixel 0.695, SigLIP 0.607, KID 0.009 ([student DUO](../../../student-duo.md)) | the critics see the finished image, which was already close; a LoRA moves the base only a little |
| DUO sduo1-3 | 97M student, full | the same, full net, Muon 1e-4 | collapse (black fields, grid textures), or the prompt dropped | at 1.0 a critic hands over an adversarial-example gradient, and full-size steps follow it into texture |
| **DUO sduo4** | 97M student | LR 1e-5, critic floor | **worked on texture**: pixel -0.325, KID -0.117, R@1 held; transfers to SANA's layouts | the small LR is the brake a LoRA gave Iris |
| DUO plateau, sstart1 | student | 3 h on | KID about 0.12, then noise in flat areas | DUO only polishes the finish; the critics separate on layout, which its gradient never reaches |
| ADT | the student | a frozen DINOv2 critic head trained online at batch 1 | nothing moved ([07](../../../past-ddo/07-adt-2-h-from-w-nothing-moved-2026-10-22.md)) | the critic sat at 0.58-0.61, so the gradient flipped sign step to step |
| Straight-through renderer | 2.7M per-pixel MaskGIT | critic gradient into soft tokens | speckle within 30 min (§ 14km) | the input gradient is the wall: 86% of its energy is finer than 4x4 ([the wall](../../../the-wall.md)), and each pixel is free |
| G10 push, G10l-q | per-cell index model | policy gradient on a learned critic's verdict, group advantages, KL anchor | speckle ([02](../4-g10l-to-g10t/02-g10o-the-advantage-scaled-by-the-batch-not-the-gro.md)) | the negative half pushes a cell's pick down and spreads its mass over every other slot; each cell is sampled on its own, so that entropy becomes stray cells |
| G10r | the same | the positive half only (RAFT-like) | a drift spike, then no gain | within one condition the draws differed too little for a verdict to pick between |
| Best-of-k: G9, bon_iris, pick1 | several | keep the critic's pick | G9: FD32 -4.4, but in the critic's own space; bon_iris: R@1 +0.07, SigLIP worse; pick1: DINO tied, stat_gap 0.252 to 0.145 | a verdict buys only the tell its critic sees; across judges it carries partly or not at all (learnings 17, 18) |
| padv1 | the scene prior | GRPO on the MDM bound against a critic of its plans | plan c2st within noise, chain DINO worse ([24](24-detail-and-belief.md)) | the critic never saw the image A makes from the plan |
| Professor forcing | A (links) | a critic on trunk states | nothing to correct ([08](08-the-head-s-view.md)) | the trunk states of free runs and teacher-forced runs did not differ |
| EAM, DG (todo/180, 185, 186) | Iris | reward gradients from fitted heads | the pull failed four ways; the 186 line is still open | the reward was either a surrogate or the wrong shape |

## What the working ones share

Three attempts worked: DDO round 1, DUO on Iris, and DUO sduo4. They share three things:
1. **A brake on the step.** Either a LoRA on a strong base or a tenth of the LR. Without it, every DUO and DDO
   variant degraded the image.
2. **A critic that keeps learning.** DDO's critic is the model itself. DUO's critics were refit every step under a
   floor. The frozen or weak critics (ADT, the frozen DINO and CLIP rewards) moved nothing.
3. **No pixel is free.** Iris and the student moved continuous images through a smooth decoder. The two runs that
   speckled (the renderer, G10) let every cell move on its own.

The failures split by the same three things:
* **Too large a step:** sduo1-3.
* **A weak, frozen or blind critic:** ADT, padv1.
* **Free cells:** the renderer, G10.
* **Nothing between the draws to choose from:** G10r, and Iris best-of-4.

DUO also shows the limit: **it only polishes what the critic can reach.** On the student it fixed texture and left
the layout alone.

## What carries to the chain

* **B fits the working pattern best.** It picks one colour per region, from candidates, with each region's shape
  fixed by A's links. A critic's gradient lands on whole regions, so it cannot paint finer than a region: B has no
  free cells. pick1 found that colour is the RGB critic's easiest tell, and colour is B's output.
* **A is like the G10 case.** Each link is a free binary pick, so a negative push on a drawn link flips that link:
  exactly the stray-cell mechanism. Anything that trains A against a verdict needs the positive-only or
  likelihood-ratio form, a small LR, and a read of lone pixels at every eval.

| form | on | carries? | why |
|---|---|---|---|
| **DDO, one round, fixed pool** | B | **yes, first** | no outside critic; B's region CE is an exact categorical; B's moves are whole regions; one round, as on Iris. Fakes are B's colouring of A's links, which also tunes B to the links it gets at deploy |
| **DDO, one round, fixed pool** | A | **yes, with a guard** | the one adversarial form with no outside critic. Its risk is the student's: separation at low noise, which for A means a few hidden links, local specks. A trains at RP 3 (mostly hidden), so the DDO term uses the same rates, where A errs. Guard: LR 1e-5, lone pixels and stroke read at every eval |
| **DUO-style pathwise into B** | B | **yes, if pick3 shows B's own gap** | the expected Oklab of each region's softmax is a smooth image; the critics are a pixel ConvNeXt plus SigLIP2 heads, never DINO or CLIP (learning 18); R1 and a critic floor, LR 1e-5 (sduo4's brake). It needs a differentiable last step of draw_b |
| **RL on A by a verdict, logit or rank reward, KL to hold1** | A | **only if pick2's links pick gains** | its ceiling is best-of-k (critic-training.md), and the negative half speckles (G10). Positive-only plus KL is the form to use |
| **DPO on the cached best and worst of 8** | A or B | after the above | the exact likelihood makes DPO exact, not a surrogate, and pick2's cache already holds the pairs. Its worst half is the negative push |
| **Prior RL by the chain's image critic** | the prior | later | it fixes padv1's stated cause (a blind critic), but each reward costs a full chain draw |
| FUDGE: a critic on partial draws | A | later | the ladder spreads A's error evenly over its draw; it costs a critic call per step at deploy |
| Pathwise into A's soft maps | A | **no** | the wall: the gradient is finer than a link and A's links are free cells; the renderer's speckle again |
| Projected GAN on DINO or CLIP (M4) | any | **no** | it optimises the judges' own space (learning 18) |
| Frozen-feature online critic (ADT) | any | **no** | a weak live critic flips sign; the FAIL paper ranks it last |

## The queue that follows

All of it goes on the card after pick2 and pick3, so the pipeline does not run:
1. **ddo_b1:** B on one fixed pool of the chain's draws on training windows. LR 1e-5, alpha 1, 60 train-min, evals
   at the fixed 16 steps. Yardstick: colour AUC, stat_gap and pixel AUC under coolb1's, with DINO no worse.
   * **Expectation:** colour moves, DINO barely. 40%.
   * **If it gains:** read it under A hold1 in the deploy chain on 4 seeds, then try DUO on B.
   * **If d_fake saturates within minutes:** tau 10x, once.
   * **If nothing moves at all:** DUO on B is next.
2. **ddo_a1:** the same on A, against the same pool, LR 1e-5, rates as A's RP 3. Yardstick: the deploy read, DINO
   at least 0.2 better on 4 seeds, with lone and stroke at the reals'.
   * **Expectation:** a small DINO gain or speckle. 30%.
   * **If it speckles:** stop it. A is a G10 case, and only the positive-only RL form remains.
3. **pick2's outcome gates RL on A, and pick3's gates DUO on B** (todo/210).

Code: train.py reads `ddo`, `ddo_alpha` and `ddo_tau` in both recipes. `nets.a_loss` and `nets.b_loss` return a
loss per window, so the model and its frozen copy can be compared on one shared mask.

next: [pick2: which critic's verdict picks better draws](28-which-critic-ranks.md)
