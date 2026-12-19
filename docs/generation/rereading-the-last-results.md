# The last results, re-read: what held, what was missed, and the route the literature adds (2026-11-07)

The week's runs (todo/180's pull, todo/185's discriminator guidance, the finish tell, the guidance sweep) are re-read
here against what each could and could not see, beside a targeted pass over the papers. The short version:

* **Every route that moved the LoRA by a critic failed for one of two separate reasons**, and no single run had
  both fixed. Either the gradient path was a surrogate (the pull, ADT: todo/180's four cuts), or the reward had a
  bad shape (a critic trained from scratch, whose gradient is an adversarial example, or a caption-agnostic pooled
  head, which buys realism by dropping the prompt: DG, todo/185).
* **The literature has a method that fixes both at once and costs about what our training step costs.** It
  combines DRL's frozen-feature density-ratio reward (arXiv 2606.19162) with Efficient Adjoint Matching (EAM, arXiv
  2605.11480), which needs neither a backward pass through the sampler nor a VJP through the 3B model per solver step.
* **A CPU probe bounds what one such round can buy** (`probes/feature_moments.py`, below). Almost all of the SigLIP gap
  is a mean offset, which a linear reward can reach. About half of the DINO gap is not, and needs a richer reward
  feature map or several rounds.
* Guidance 3 / 6 is now confirmed as the peak from both sides. The distillation aimed at it **missed its gate**: after
  3 h the cfg 1 student follows prompts better than the teacher (R@1 0.438 against 0.375) but is 0.15 worse on both
  realism C2STs (pixel_ens and SigLIP), and it stopped improving after hour 2. So EAM's base is the guided teacher, at 3
  forwards a
  regression (below).

## The results, one by one

### The finish tell (todo/185, "What the pixel critic reads")

**What we concluded.** The live critics (0.96) were largely detecting the finish (Potts + chroma 0.8 + twins), which
the generator cannot undo. A fresh critic finds no pixel difference between finished and unfinished draws
(+0.035 [-0.051, +0.125]), and finishing is worth 0.068 of SigLIP. So the finish stays and the no-finish DUO arms were
held.

**What holds.** The held-out reals scored at 0.80 once finished is a clean control: the live critics read the finish.
The SigLIP part is measured with a CI that excludes zero.

**What was over-read.** "No pixel difference within +-0.1" rests on pixel_ens, the weakest critic we have. It reads
0.651 on these draws, where the live pixel critic reads 0.958 and a fresh ImageNet convnext_tiny read 0.840 on an
earlier set (todo/180, backbone bench). A probe that sits a third of the way from chance cannot bound a pixel effect
tightly, so the +-0.1 is the probe's resolution, not the finish's size. The control that was missing is the strong
fresh critic run on both arms, below. Two further readings were not separated:
* SigLIP prefers the finished draws because the finish's chroma x0.8 undoes CFG 3's oversaturation (todo/168). That
  makes the finish a patch over a guidance tell, not neutral polish.
* The live critics never saw an unfinished fake, so their 0.32 on unfinished draws is a blind spot, as the entry says.
  It is no evidence that unfinished draws look real.

**Strong-critic control** (`probes/pixel_critic_init.py`, TIMM=convnext_tiny, 128 px native crops at 2x NEAREST, 300
steps, 3 folds by image, CPU): pending (both arms on CPU, 2026-11-07).

### The guidance sweep (todo/185, "Guidance is monotone up to deploy's 3 / 6")

**What we concluded.** Lower guidance is worse on every axis, so the distilled student is aimed at 3 / 6.

**The gap in it.** The sweep went downward only, and why-guidance-works.md had DDO r1's peak at 4.5 / 9. The upward
arms answer it (`scratchpad/cfghi.sh`, same 56h LoRA and jobs):

| cfg / style | pixel | siglip | DINO | R@1 |
|---|---|---|---|---|
| 2 / 3 | 0.750 | 0.769 | 0.931 | 0.406 |
| **3 / 6** | **0.651** | **0.636** | **0.925** | 0.375 |
| 4 / 8 | 0.715 | 0.750 | 0.946 | 0.367 |
| 3 / 9 | pending | | | |

4 / 8 is worse than 3 / 6 on every axis, so 3 / 6 is a peak, not a cliff edge. DDO r1's 4.5 / 9 was a different model.
The distillation teacher stays at 3 / 6.

### Discriminator guidance (todo/185)

**What we concluded.** A caption-agnostic head buys SigLIP by dropping the prompt (fwd w16: sig 0.720, R@1 0.250). A
caption-aware head (GAN-CLS negatives) is too weak to move anything.

**What holds.** The verdict, and both mechanisms. The SigLIP critic is fooled by wrecked images (traj w16, 0.584),
which is why no arm was judged on one critic.

**What was missed.**
* DG is a *sample-time* gradient of a fixed linear map. At the w it needed (16, against the theorem's 1) it leaves the
  states the head was fitted on, which is the adversarial-example regime. DRL makes the same density-ratio correction,
  but amortises it into the weights under a KL leash, and its paper reports it working where sample-time correction
  does not.
* Caption awareness was tried in one form, mismatched-caption negatives, which cost the head its separation (Platt
  slopes 0.00-0.29). The form the literature uses is a *projection* head, logit = w.phi(x) + e(c).phi(x), which is
  DRL's class-conditional head and Miyato's projection discriminator. It adds a caption term without asking the
  realism direction to carry it. In SigLIP space e(c) can be the caption's own text vector, so the second term is
  prompt adherence, and nothing new has to be learned for it.

### The pull (todo/180)

**What we concluded.** The pull's LoRA gradient is a surrogate, cut four ways: the snap and finish are
straight-through, the trajectory is detached at every call, the guidance branches are cut (6x), and only 2 of 25 calls
carry gradient. A step of 0.3 along it raises its critic and Adam's 1.0 lowers it.

**What holds.** All of it: the frozen-critic run (217 G steps, no fall) is the clean test. It also explains why lr
3e-5 changed nothing.

**What it implies that we had not used.** The cure is not a better surrogate. It is a method whose target is exact
without differentiating the sampler, and adjoint matching is that method.

### DRL's earlier gate (past-ddo.md, "(c)'s gate")

**What we concluded (2026-10-22).** Best-of-4 by a frozen DINO head moves SigLIP 0.820 -> 0.794, against the 0.754
that SigLIP's own head buys. So DRL was not booked.

**Re-read.** The gate tested *within-prompt selection among 4 seeds by a DINO head*, and asked whether it moves a
*SigLIP* yardstick. That is three things at once, and it answered the third. DINO's within-fake ranking is not
SigLIP's (rho +0.29), so a DINO reward was the wrong instrument for a SigLIP yardstick. The gate never tried a reward
built on SigLIP's own features, and its own bound (0.754) is that reward's selection effect. The gate also could not
see what training adds over selection, because the tilt it approximates is over the whole base distribution, not 4
seeds. DRL's own tilt reaches FID 9.38 -> 2.62, where selection could not.

### Guidance distillation (done: missed its gate, 2026-11-07)

Three hours on duo6's full-only 56h LoRA (`scratchpad/distill.sh`, `train.distill=true`), each hour drawn at cfg 1 /
style 1 / chroma 1.0 on scene128's 128 prompts (hour 3 re-finished at chroma 1.0 from its 0.8 draw). Lower is better
on the three C2STs:

| | DINO C2ST | pixel_ens | SigLIP | R@1 |
|---|---|---|---|---|
| teacher cfg 3 / style 6 | 0.925 | 0.644 | 0.636 | 0.375 |
| student hour 1 | 0.964 | 0.807 | 0.766 | 0.453 |
| student hour 2 | 0.969 | 0.771 | 0.778 | 0.461 |
| student hour 3 | 0.957 | 0.784 | 0.785 | 0.438 |

Hour 3 against hour 2, paired: pixel_ens -0.005 [-0.030, +0.017], SigLIP +0.007 [-0.023, +0.038], R@1 +0.008
[-0.047, +0.062] - flat within a seventh of hour 1 -> 2's pixel gain, so more hours were not booked. Against the
teacher, pixel_ens +0.153 [+0.084, +0.227] and SigLIP +0.149 [+0.094, +0.209]. By eye the student is crisp, clean and
on-prompt but simpler: bigger flat areas, less texture and shading detail than the teacher's draw of the same prompt.
That is what a squared-error student of a sampler does - it learns the mean of the guided targets, and the mean of
several detailed drawings is a plainer one - so a longer run of the same loss is not the fix.

The plan below already named the branch: EAM on the guided velocity. The reward's fakes are therefore the teacher's
draws at deploy (`scratchpad/reward_fit.sh`, `fakes_t56c3s6`). The student stays useful for its prompt following;
contrastive flow matching (todo/188) on it is the cheap test of whether that advantage survives.

#### What it was expected to do

It is capped at its teacher, so on its own it cannot reach parity, and that was always so. GFT (arXiv 2501.15420)
reports fine-tuning a CFG model into a guidance-free one as "almost lossless" in 1-5% of pretraining epochs, so a
student near the teacher is the expected outcome. Its value is as an enabler. It gives 3x faster sampling, a
single-branch velocity that is an exact base for adjoint matching (whose base drift must be one velocity), and a
CFG-off model, which is how DRL trains.

## The bound on a frozen-feature reward (`probes/feature_moments.py`)

At logistic regression's optimum, the tilt exp(w.phi) matches the mean of phi between model and data (the
max-entropy dual). So one DRL round can close the part of the gap that moving the fakes' mean onto the reals' closes,
and not more. A linear C2ST is blind by construction once the means match (it reads exactly 0.500, w = 0), so the
shifted features are judged by an RBF SVM and a kNN. The shift is fitted on the training folds. 56h EMA, deploy
c3s6, 128 against scene128's 128 reals, 5-fold:

| space | moment matched | linear | RBF SVM | kNN-10 |
|---|---|---|---|---|
| SigLIP | none | 0.772 [0.715, 0.828] | 0.634 [0.564, 0.699] | 0.569 [0.500, 0.634] |
| SigLIP | mean | (0.500) | 0.545 [0.474, 0.618] | 0.539 [0.471, 0.606] |
| SigLIP | mean + var | (0.500) | 0.462 [0.388, 0.535] | 0.518 [0.451, 0.585] |
| DINOv2-S | none | 0.930 [0.898, 0.960] | 0.882 [0.836, 0.923] | 0.791 [0.733, 0.844] |
| DINOv2-S | mean | (0.500) | 0.743 [0.683, 0.799] | 0.706 [0.642, 0.768] |
| DINOv2-S | mean + var | (0.500) | 0.711 [0.647, 0.773] | 0.703 [0.640, 0.763] |

* **SigLIP's gap is nearly all first moment.** With the mean matched, neither non-linear probe's interval excludes
  chance. A linear SigLIP reward is aimed at almost everything SigLIP sees. This is also why a caption-agnostic head
  dropped the prompt: the cheapest way to move a mean is toward the reals' commonest look.
* **DINO's gap is about half first moment.** The RBF probe falls 0.882 -> 0.743 and stays there with the variance
  matched too. What is left is shape (multi-modal, local), not position. A linear head on pooled DINO cannot reach it,
  and refitting the head in rounds does not either, because a fixed point of linear rounds is still only matched
  means. The reward's feature map has to be richer. Random Fourier features of phi turn mean matching into RBF-MMD
  matching, which is what the RBF probe reads; per-patch tokens add the local statistics that pooling drops.
* **Caveat.** A uniform shift is not a tilt: a tilt reweights within the base's support, and moves the higher
  moments as it matches the mean. This is a bound on what the reward is aimed at, not a forecast of the run.
* **Caveat, the yardstick.** Once SigLIP features are in the reward, the bench's linear SigLIP C2ST is
  close to the reward itself and reads 0.5 by construction. CRAFT (arXiv 2605.12650) trains against one frozen
  encoder (MedSigLIP) and evaluates on another (SigLIP), and we need the same separation. The judges become the
  non-linear SigLIP probes, DINOv2 at a size the reward does not use, the fresh pixel critics, R@1, and the owner's eye.

## What the papers add

| paper | what it says that we can use | read from |
|---|---|---|
| DRL, arXiv 2606.19162 | A frozen linear class-conditional head on frozen DINOv2-L, fit once on base samples, is the reward. Adjoint matching, CFG off, KL leash, lr 1e-5, 3k steps. A scratch discriminator at 95% accuracy is *worse*, and fine-tuned features trail frozen ones, which is our scratch critics' failure. SFT on DRL samples plateaus below DRL. | PDF |
| EAM, arXiv 2605.11480 | Linear base drift D(t)x plus a corrected terminal cost gives a closed-form adjoint, a(t) = exp(int D) grad g(X1). X1 from a few-step *deterministic* ODE with no grad, X_t = noised X1, one regression per sample. Terminal score from Tweedie on the same forward. LoRA rank 32 on SD3.5-M, 4x fewer GPU-hours than AM at equal reward. | PDF |
| Adjoint Matching, arXiv 2409.08861 | The memoryless noise schedule is required for an unbiased tilt. AM needs a backward adjoint with a VJP through v at every step, which is K backward passes of the 3B model per sample. | PDF |
| GFT, arXiv 2501.15420 | CFG to guidance-free fine-tuning is "almost lossless" in 1-5% of pretraining epochs; zero-init any new input. | PDF |
| Model-guidance, arXiv 2502.12154 | The online-EMA alternative to a frozen teacher: target u_data + w sg(EMA(c) - EMA(null)). | PDF |
| CRAFT, arXiv 2605.12650 | Train against one frozen encoder's linear probe, evaluate on a different encoder's; DRaFT-1 (K = 1) beat K = 4. | PDF |
| PixDiff-PIG; SD-piXL (arXiv 2410.06236) | The pixel-art-specific work is palette quantisation in the model or post hoc. Nobody reports critic-level indistinguishability, so there is no recipe to copy on that front. | search / earlier |

Already weighed in earlier docs and still standing: DiffusionNFT (online RL without likelihoods; the-target.md),
FAIL and CAFM (the flow model as its own critic; todo/170(d) failed its gate on Iris's tokens, 0.931 against DINO's
0.964), and SSG (current-recipe.md).

## Put together

Two failure classes, and the one method that answers both:

| route | gradient path | reward shape | result |
|---|---|---|---|
| pull / ADT (180, 170b) | surrogate (4 cuts) | scratch critics | flat |
| DG (185) | none, at sample time | pooled linear, caption-agnostic | prompt dropped |
| DG round 1 | none | caption-aware, weak | null |
| best-of-4 (170c gate) | none, selection | DINO head vs a SigLIP yardstick | 0.026 of 0.066 |
| **DRL x EAM (proposed)** | **exact regression, no sampler grad** | **frozen SigLIP + DINO, projection term, RFF / patch stats** | - |

The steps, each with its gate, cheapest first:

1. **Distil 3 / 6 into one branch** (done, missed: see above; EAM runs on the guided teacher). Gate: the student at cfg
   1 is within the
   teacher's CI on pixel, SigLIP, DINO and R@1. If it is, it is EAM's base. If not, EAM can still run on the guided
   velocity at 3 forwards per regression.
2. **Fit the reward, CPU** (training reals, never the bench's, against base draws). The terms are a linear head on
   pooled SigLIP, a projection term on the caption's SigLIP text vector, and DINOv2-S pooled layers plus random
   Fourier features of them. Gate: out-of-fold AUC well above chance on each term, and best-of-N picks by it move the
   *held-out* judges (non-linear SigLIP, DINOv2-B, convnext) by more than within-seed noise.
3. **EAM smoke, ~1 h of card.** X1 from the distilled student, 10-25 steps no-grad. The finish, if any, is applied
   straight-through at the terminal only, one cut instead of four. grad r(X1) is one backward through the frozen
   encoders, then the closed-form regression target. Gate: a *refit* head (not the trained one) loses separation,
   and R@1 holds. Reward hacking shows as the trained head falling while the refit one does not.
4. **Rounds.** Refit the reward on the new model's draws, repeat, with every judge held out. Stop when a round stops
   moving the held-out judges.

Costs, from this week's draws: 3-branch 25-step drawing runs at about 20 s an image at 128 px, so a distilled
single-branch 10-step X1 is about 3 s, and the regression about one LoRA step. A 3k-sample round is therefore about
3-4 h of card, inside the 30-minute checkpoint clock.

## Options this review found unexplored

* The strong fresh critic on finished against unfinished draws (run here, above).
* Style guidance above 6 at cfg 3 (run here, above).
* A projection-form caption term for any linear head (DG or reward), instead of mismatched negatives.
* Holding the judges out of the reward's feature space, as a rule, before any reward run.
* Whether the finish's SigLIP benefit is its chroma half alone (CFG's oversaturation, todo/168). A chroma-only arm
  would say whether Potts is helping or hurting. The arm is on CPU, from raw_pal.

## The SigLIP tell, split over the named axes (2026-11-07)

`probes/axes_critic.py`, the bench's SigLIP probe on 128 draws vs the 128 reals.
Each axis from `STORE/axes/v1.npz` (embedder.md § 14ff) is scored against 20 random bases of the same rank.
"shift" is the share of the draws-minus-reals mean vector that falls inside the axis. Chance is r/1152.

| arm (probe AUC) | colour r64 shift | bg | flip | perspective | dither | aa | medium | union of 5 clean, removed |
|---|---|---|---|---|---|---|---|---|
| c3s6 teacher (0.636) | 0.400 [rnd 0.058] | 0.464 | 0.431 | 0.227 | 0.142 [0.021] | 0.035 [0.022] | 0.013 [0.007] | 0.619, d -0.017 [-0.071, +0.035] |
| c1.5s1.5 (0.888) | 0.598 | 0.682 | 0.619 | 0.280 | 0.155 | 0.085 | 0.014 | 0.802, d -0.085 [-0.128, -0.044] |
| c1s1 no-CFG (0.957) | 0.580 | 0.708 | 0.667 | 0.312 | 0.150 | 0.079 | 0.024 | 0.924, d -0.032 [-0.054, -0.013] |

* **Medium carries no tell.** Removing it moves no arm by more than 0.003. SigLIP's medium axis reads the draws as
  pixel art.
* **The mean gap is colour.** About 10x chance sits in colour, and bg and flip are mostly inside colour
  (§ 14ff), so that is one direction, not three. It holds at every guidance level. It is not the 16 transparent
  bench reals' `convert("RGB")` vectors either: without them, the c3s6 colour shift is 0.357 and no-CFG's is 0.576.
  This backs the deferred palette work as the next lever on SigLIP.
* **But the separability is mostly elsewhere.** With all 188 named dims removed, no-CFG still reads 0.924. The tell
  CFG removes (0.957 to 0.636) is in the remainder: content and structure, and the spread rather than the mean.
  Dither holds 7x chance of the shift, and removing it changes nothing.
* At 0.636 the teacher is too close to chance for n=128 to say which axis holds what is left. Removal reads are
  blind inside about ±0.05.
