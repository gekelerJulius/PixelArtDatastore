# Detail without a fight: where the Iris LoRA loses it, and losses that agree with MSE

(draft, 2026-10-21; TODO 160's plan after § 14jx's EDGE = 1.5 read and chain-r's ladder)

## The problem, checked

The Iris-3B LoRA benches at pixel C2ST 0.61-0.68 and SigLIP 0.57-0.64 on the
matched bench (floors 0.429 / 0.418). Its samples have 65-70% of the reals'
edge density: the gap sits on canvases >= 144 px (fg edge 0.13-0.19 against
0.264, fg runs 4.1 px against 3.5) and in background share (0.32-0.36
against 0.28), with small canvases' foreground close (0.243 against 0.240 on
e15adv). An x0-space detail term (EDGE 0.5 -> 1.5) and an x0-space critic
(e15adv, d_acc 0.508) did not move the samples.

**Why the x0 terms fight MSE (verified).** Flow matching's minimiser is
E[x0 | x_t]. That conditional mean is legitimately flatter than any one real
at high t, and the ODE turns means into samples. A term that grades the
one-step x0 against a real's edge density asks for a different minimiser, so
MSE and the term pull apart by construction. The literature agrees in its
own way: when papers change the loss itself, the optimum moves (Lin & Yang's
self-perceptual loss, CAFM's learned criterion "induces a different
generalized distribution").

**chain-r's ladder (measured, `LADDER=1`, EMA30 weights).** The x0's edge
share minus its real's, on held-out reals noised to t:

| t | 0.5 | 0.3 | 0.2 | 0.1 | 0.05 | 0.02 |
|---|---|---|---|---|---|---|
| gap | -0.029 | -0.011 | -0.0048 | -0.0020 | -0.0018 | -0.0009 |

The gap closes as t -> 0. **Given a real x_t, the network draws the detail.**
Capacity (TODO 164) and low-t weighting (`T_MU`) are not the bottleneck. The
loss happens between the network and the finished sample: in the sampler, or
in the network's inputs during sampling, which are its own x_t and not a
real's.

A caveat on reading t. Iris works at 4x, so one art pixel is a 4x4 block of
i.i.d. noise. The block mean's noise is t/4, which makes the art-pixel SNR 16x
the nominal one. 1-art-pixel detail is therefore decided around t = 0.2-0.5,
not near 0. That is the window where the projected sampler fits its palette
(T_FIT 0.5) and freezes it (T_FREEZE 0.2), and where guidance acts. It also
means `T_MU < 0` would move training steps to where the ladder says nothing
is left to learn. Dropped.

## Candidate causes in the sampler, with the published fix for each

1. **Guidance simplifies the composition.** Guidance at high noise costs
   diversity and pushes towards a template. Guidance at low noise adds
   little. Limiting it to a middle interval set ImageNet-512's record FID
   (1.81 -> 1.40) and helped SDXL ([Kynkäänniemi et al. 2024]). Fakes with
   more background and bigger blobs are what template-seeking would look
   like.
   - *Fix, free:* `FlowDPMSolver` already takes `cfg_interval`. EDM2's
     interval sigma in (0.28, 5.42] is t in (0.22, 0.84).
   - *Others:* APG removes CFG's parallel component, which drives
     oversaturation ([Sadat et al. 2024]). CFG-Zero* zeroes the first steps
     and fits the scale; it helps most on underfit flows ([Fan et al. 2025]).
   - Autoguidance guides with a weaker copy of the model and keeps variation
     where CFG removes it ([Karras et al. 2024]).
   - *Caveats:* the guide must differ from the main model only in "being
     worse", not in data, and good rules for choosing it are open. AutoLoRA
     applies the idea to LoRAs ([AutoLoRA]). Our guide `iris_x0_map/s3600`
     is the main model's parent on the same data, which fits.
2. **The per-step projection commits a mean to flat regions.** Hard
   projections at intermediate steps knock x_t off the noisy-data manifold,
   and the error compounds ([Chung et al. 2022, MCG]). Projecting only the
   clean estimate is the milder form, and that is ours. It still snaps a
   *mean* to 16 colours inside the window where detail is decided.
   - *Fix:* project later (T_FIT <= 0.2), or only at the end with the
     refiner (`pix_render`, TODO 163).
   - chain-r's snap-vs-pal pair measures it.
3. **Exposure bias.** The network never saw its own x_t in training, and the
   ladder used reals', so a sampling-only drift is invisible to it. The
   mismatch compounds over the chain ([Ning et al. 2023], [Li et al. 2023,
   time-shift], [MixFlow 2025]).
   - *Fixes:* epsilon scaling or time-shift at sampling (free), input
     perturbation in training. DDO and DiffusionNFT (below) also train on
     the model's own samples, which addresses this at the root.
   - § 14jx's eta result (stochastic sampling *lowered* detail) fits a
     drifted field better than an accurate one. With an accurate field,
     fresh noise should cost nothing.
4. **Which half of the trajectory loses it?** The cheap test is SDEdit from
   real: noise each bench real to t0 = 0.3 / 0.5 / 0.7 and sample down.
   - Detail recovered from 0.3 but not from 0.7 means composition is decided
     flat at high t (cause 1).
   - Detail lost even from 0.3 means the low-t field or the projection
     (cause 2 or 3).

## Losses that agree with MSE

There are two families. Neither has a minimiser different from the data.

**(a) Reweighting MSE.** Any positive weighting of the squared error, by
time (`T_MU`, EDM, min-SNR) or by frequency in an orthonormal basis (DeCo's
DCT weights from JPEG tables, [Ma et al. 2025]), keeps E[x0 | x_t] as the
minimiser. It only moves finite capacity between noise levels or bands, so
it cannot fight MSE. The ladder says capacity on real inputs is not short,
so this family is demoted. It stays the right tool if a later ladder opens
at some t.

**(b) Objectives whose optimum is p_data, graded on the model's own
samples:**

- **DDO** ([Zheng et al. 2025]) defines the discriminator implicitly by the
  likelihood ratio between the trainable model and a frozen reference copy.
  Both start from the same weights. With per-sample
  Δ = −w(t)(‖v_θ(x_t) − v‖² − ‖v_ref(x_t) − v‖²), the loss is
  −E[log σ(βΔ) on reals] − α·E[log(1 − σ(βΔ)) on the reference's samples].
  - It is MSE turned into a classifier: be better than the reference on
    reals, worse on the samples. Whatever separates samples from reals, such
    as flat interiors, is what the gradient removes.
  - The generator *is* the discriminator, so there is no second network, no
    ODE backprop and no change at inference.
  - It works on a LoRA, with the reference being the frozen adapter (the AG
    swap already does this).
  - Reported: EDM ImageNet-64 FID 1.58 -> 0.97, each round under 1% of
    pretraining, CFG-free.
  - *Caveats:* α and β need a grid search (α 0.5-50, β 0.01-0.1). β < 1 can
    overshoot p_data. Large α can slightly weaken CFG-combined results. The
    gradient does not converge in one round, so it runs in self-play rounds
    of fresh samples. Reference samples are guidance-free in the paper.
- **DiffusionNFT** ([Zheng et al. 2025b]) is online RL on the forward
  process. Positive and negative samples, split by a reward, define the
  improvement direction inside a flow-matching loss. It is solver-agnostic,
  CFG-free and up to 25x FlowGRPO's efficiency. It needs a reward. Our
  critic's log-ratio is one, but a learned reward is hackable, so DDO is the
  cleaner instance of the same idea for "match the data".
- **Discriminator guidance** ([Kim et al. 2023]) trains a small
  time-conditioned real-vs-sample head after the fact. Its log-ratio
  gradient corrects the score to the data score at the optimum, and it
  needs no generator training. It shares DDO's sample set, but each
  sampling step needs a backward pass through the head's encoder.
- **CAFM** ([CAFM 2026]) post-trains a flow model with a discriminator
  on the velocity (a JVP). It is simulation-free and post-trained JiT and a
  6B text-to-image model. The discriminator is a copy of the generator with
  16 updates per generator step, which is out of reach on a 12 GB card at
  3B. Not planned.
- **DMD2 / ADD** (TODO 166) stay last: heavier, and they change the sampler.

## Pixel-space caveats from the 2025-26 papers

- JiT ([Li & He 2025]) shows noise- and v-prediction failing on
  high-dimensional pixel patches, where x-prediction does not. Iris predicts
  v on 16 px patches of a 4x image, whose content lies on a far smaller
  manifold. This is a reason v-prediction could spend capacity on noise,
  but the ladder says it is not the binding limit here.
- TODO 157's from-scratch design already uses x-prediction, and DeCo's
  split of a DiT plus a pixel decoder is the same shape as TODO 163's
  hybrid.
- SD-πXL ([SD-πXL 2024]) is the one paper on palette-constrained
  generation. It optimises an H×W×n palette-logit grid with Gumbel-softmax
  under score distillation. It is per-image optimisation, not a sampler, so
  it is a reference for 163's discrete output rather than a replacement.

## The order

1. **chain-r (running):** snap vs pal, CFG 3 vs 1, AG weight 2.
2. **Sampler sweep, about 1 h, no training:** guidance interval (0.22,
   0.84) and (0, 0.7) at CFG 3, later projection (T_FIT 0.2), and SDEdit
   from real at t0 = 0.3 / 0.5 / 0.7. Pick the best sampler by edge density
   and both C2STs.
3. **DDO kill-gate:**
   - 512 guidance-free samples from EMA30 (about 50 min);
   - one hour of DDO at α = 4, β = 0.05 (the paper's EDM pair), with the
     reference frozen;
   - benched with step 2's sampler.
   - Yardstick: pixel and SigLIP C2ST below EMA30's 0.610 / 0.572, with edge
     density up. Then α/β and self-play rounds.
4. **TODO 162's SIZE arm** (one hour, ready). Its DENSE arm is dropped: it
   trains on a tilted distribution, so its samples cannot match the full
   bench by construction.
5. **Discriminator guidance** on DDO's samples, if DDO stalls. Then 163,
   then 166.

## Where it is lost, measured (2026-10-22)

- **Projection:** pal against snap at CFG 3 is edge p50 0.127 against 0.140
  (real 0.156), with SigLIP preferring pal (0.572 against 0.628). Projecting
  late (T_FIT 0.2, T_FREEZE 0.1) is 0.137, pixel 0.618, SigLIP 0.587.
  Adopted.
- **Autoguidance** alone at weight 2 washes the samples out (Lrange 0.43,
  pixel 0.822, SigLIP 0.893). Dropped.
- **SDEdit from the bench's own real.** C2ST is void here, because each fake
  is compared with the real it started from (SigLIP 0.11).

  | start t0 | paired fake-real edge | large-canvas fg edge (real 0.264) |
  |---|---|---|
  | 1.0 | -0.038 | 0.190 |
  | 0.7 | -0.024 | |
  | 0.5 | -0.011 | 0.266 |
  | 0.3 | -0.003 | 0.271 |

  From t0 = 0.5 the network draws the reals' large-canvas detail. The
  deficit is laid down over t 1.0 -> 0.5, where structure is placed (about
  40% above 0.7, 35% in 0.7-0.5, 20% in 0.5-0.3), so every fix aims there.
- **CFG 1 against CFG 3: guidance is not what simplifies.** CFG 1 is pixel
  0.840 and SigLIP 0.968 (snap), against 0.609 and 0.628. Its samples are
  washed out (Lrange 0.39 against the reals' 0.60) and speckled (fg run
  2.37 px against 3.38), and large-canvas fg edge is no better (0.137).
  Prompt R@1 falls from 0.95 to 0.64. That is the "messier" branch below,
  so the interval runs are expected to be null. DDO's reference fakes are
  CFG 1 samples, so its discriminator first sees contrast and coherence,
  and DDO's own published regime is guidance-free. Bench its weights at
  CFG 1 as well as CFG 3.
- **Guidance intervals: guidance is needed everywhere above t 0.84.**

  | | pixel C2ST | SigLIP | Lrange | large-canvas fg edge |
  |---|---|---|---|---|
  | CFG 3 throughout (pal) | 0.610 | 0.572 | ~0.60 | 0.13-0.15 |
  | CFG 3 on (0.22, 0.84) | 0.825 [0.747, 0.893] | 0.806 [0.728, 0.878] | 0.39 | 0.154 |
  | CFG 3 on (0, 0.7) | 0.850 [0.776, 0.910] | 0.875 [0.814, 0.930] | 0.38 | 0.125 |
  | CFG 1 | 0.843 | 0.957 | 0.38 | 0.137 |

  Every arm that drops guidance at the top of the schedule loses
  contrast, which is the same washed-out look as CFG 1. None of them
  draws more large-canvas detail. That is the opposite of [Kynkäänniemi et
  al. 2024]'s finding on ImageNet: here, high-t guidance is what sets the
  palette's lightness range. The guidance family was closed here and is
  reopened by [why-guidance-works.md](why-guidance-works.md) (2026-10-24): the
  CFG ratio still paid at 4.5/9, and APG is the cause-level fix for its chroma.
- **Prompt following** (`probes/prompt_follow.py`, the subject paragraph
  through `pixel_nouns`' text tower, 64-way retrieval):

  | | R@1 | cos to own prompt, fake-real | style rho vs real: edge | soft | dither |
  |---|---|---|---|---|---|
  | reals | 0.938 | | | | |
  | CFG 3 pal | 0.953 | +0.018 [+0.012, +0.024] | +0.56 [+0.36, +0.72] | +0.11 [-0.15, +0.35] | +0.35 [+0.07, +0.58] |
  | late pal | 0.953 | +0.018 [+0.012, +0.024] | +0.60 [+0.41, +0.74] | +0.10 [-0.16, +0.35] | +0.22 [-0.04, +0.47] |
  | CFG 1 pal | 0.641 | -0.037 [-0.051, -0.023] | +0.47 [+0.25, +0.64] | +0.27 [+0.00, +0.51] | +0.19 [-0.06, +0.43] |

  The subject is followed better than the reals show it. The fakes sit
  closer to their caption than the image it was written from does, which
  is a guided sample drawing what is named and dropping what is not. The
  probe is not blind: CFG 1 moves it by 0.31 R@1. The style words are the
  half that is not followed. Detail follows (rho 0.6). Soft against crisp
  shading does not; its CI spans 0 on every guided arm. Dither is weak.
  Shading is the next prompt-following gap after dither.

  The cause of the shading gap is the colour count. The sampler gave every
  fake 15-16 colours whatever the prompt asked. Crisp-tagged reals use 14
  well-separated colours (nearest neighbour p50 0.079 Oklab, soft share
  0.003). Soft-tagged reals use 44.5 colours in fine ramps (0.016). The
  fakes sit at 0.05 for both: near-duplicate colours on crisp drawings
  (soft share 0.24-0.26 against 0.003), too few for ramps on soft ones.
  The style line already states a budget ("at most 8 colours"), and the
  projection ignored it. `NCOL=real` (oracle) and `NCOL=prompt` are queued
  at the head of chain-q.

  Neither critic sees the colour count, though (`probes/quantreal.py`).
  Training reals with more than 32 colours (median 78.5) were cut to 16
  the way the sampler projects. Against the bench's reals they score pixel
  0.558 [0.455, 0.660] against raw 0.547, and SigLIP 0.458 against raw
  0.525. The moves are +0.011 and -0.067, inside CIs of about ±0.1, and
  the fakes sit 0.17 above the floor on pixel. Quantising also *lowers*
  soft share (0.39 -> 0.17), while the fakes are high. So the fakes' soft
  steps come from the network's own in-between colours, which k-means
  keeps, and not from the count. The NCOL runs are a palette-following fix
  for the goal's "correct palette", not a critic fix.

  They fix it. The runs used EMA30, late projection and the pal arm, with
  sw_late's fixed 16 as the paired control on the same seeds:

  | colours | pixel C2ST | SigLIP | style rho vs real: colours | soft | dither | R@1 |
  |---|---|---|---|---|---|---|
  | fixed 16 | 0.618 | 0.587 | (constant) | +0.10 [-0.16, +0.35] | +0.22 | 0.953 |
  | real's own count (oracle) | 0.615 [0.516, 0.707] | 0.606 [0.505, 0.706] | +0.95 [+0.90, +0.98] | +0.54 [+0.32, +0.69] | +0.06 | 0.969 |
  | the prompt's budget | 0.602 [0.503, 0.699] | 0.605 [0.505, 0.704] | +0.88 [+0.80, +0.93] | +0.57 [+0.36, +0.74] | +0.07 | 0.969 |

  Reading the budget off the prompt does as well as the oracle, and soft
  against crisp shading goes from unfollowed to followed. Both critics
  are unmoved, as quantreal predicted. `fit_tol` is not needed and is not
  run. Edge density and fg runs fall (fg edge 0.168, runs 2.21 px), but
  that is the metric reading fine ramps: an Oklab step between two ramp
  neighbours sits under the edge threshold, and a ramp shortens every
  exact-colour run. The dither rho drops to 0.07. At up to 64 colours the
  network's in-between tones survive k-means, so the projection has no
  reason to alternate two colours where one in-between exists. Adopted:
  every bench passes `NCOL=prompt` from here on (the code default stays
  fixed, so earlier rows replay), and DDO's weights
  get a bench with it.

  Dither on request does arrive, at a third of the asked-for amount: 13
  of the 64 prompts carry "Dithered shading", and EMA30 dithers 0.028 on
  them against 0.007 on the rest (reals 0.090 against 0.004). The
  earlier "ignored at 0.011" was the mean over all 64 prompts. On the
  first `map` weights it was truly ignored (0.012 against 0.014), so the
  tag is being learned with training. The `dith` projection adds little
  on top (0.030-0.033) and costs SigLIP (0.754-0.829).
- **DDO round 1 draws the detail (TODO 167).** It ran one hour at alpha 4,
  tau 1e-3, against 512 CFG 1 samples of EMA30, from that same EMA30. It
  did not diverge. Held-out flow loss at 3,600 s was 0.0356 / 0.0106 /
  0.0123 / 0.0335 at t 0.1 / 0.3 / 0.5 / 0.8, against step 0's 0.0359 /
  0.0106 / 0.0123 / 0.0332. d_real dipped to about -0.9 in the first 500
  steps and came back to about 0 (it reached +0.25), while d_fake went to
  -8 to -11. The bench used CFG 3 without late projection, the same
  sampler as EMA30's row:

  | | pixel C2ST | SigLIP | fg edge, large canvas (real 0.264) | fg edge, small (real 0.240) | bg share (real 0.28) |
  |---|---|---|---|---|---|
  | EMA30 pal | 0.610 | 0.572 | 0.182 | 0.277 | 0.37 |
  | DDO r1 pal | 0.674 [0.579, 0.765] | 0.533 [0.428, 0.637] | 0.245 | 0.253 | 0.30 |
  | DDO r1 snap | 0.684 | 0.566 | | | |

  Both critics stay inside their CIs. Every structural statistic moved
  towards the reals at once. Large-canvas detail closed three quarters of
  its gap (0.182 -> 0.245). Small canvases lost the over-detail that EMA30
  had (0.277 -> 0.253). The empty-background excess is gone (0.37 -> 0.30).
  Paired fake-real edge at p50 is -0.019, against SDEdit-from-noise's
  -0.038. By eye the samples have more contrast and saturation and harder
  shading, and skies carry ordered checker dither where EMA30 painted flat
  fills. Prompt following held: R@1 0.953, cos fake-real +0.020, and edge
  rho 0.60. Large-canvas fg runs are shorter (2.92 px against 3.48), which
  is the one stat to watch for speckle in later rounds. This is the "pass"
  branch on structure, with the critics undecided. Self-play round 2 is
  running (chain-u), and TODO 162's size arm is dropped: it was aimed at
  this same large-canvas gap and trained from the pre-DDO weights.

  Guidance-free, the DDO weights moved towards the reals on every axis
  against EMA30's CFG 1. Pixel went 0.843 -> 0.756 [0.663, 0.835], SigLIP
  0.957 -> 0.865 [0.800, 0.921], and R@1 0.64 -> 0.81, with late
  projection on pal. CFG 3 is still far ahead, though. CFG 1 samples are
  washed out (Lrange 0.44 against 0.60) and now *over*-detailed: fg edge
  0.355 against 0.251, fg runs 1.75 px against 3.38, which is speckle. So
  DDO, whose optimum is the data at CFG 1, has pushed CFG 1 past the
  reals' detail while CFG 3 lands near it. Round 2's fakes are these
  speckled CFG 1 samples, so it may pull detail back down. If ddo2_cfg3
  loses edge density, the next round's fakes should be CFG 3 samples, the
  regime that is deployed.

  **What the pixel critic reads is saturation** ([past DDO](past-ddo.md)).
  CFG 3 fakes carry 1.4-1.5x their real's Oklab chroma, and scaling DDO r1's
  chroma by 0.8 takes pixel C2ST 0.674 -> 0.467 and SigLIP 0.533 -> 0.500,
  both inside the floor at n = 64. The plan and its outcome tree continue
  there.

## If X, then Y

- **CFG 1 against CFG 3.**
  - If CFG 1 has more detail and less background, guidance simplifies the
    layout, and the interval runs should confirm it.
  - If CFG 1 is messier, or the two are equal, guidance is not the cause,
    and the interval runs are expected to be null.
- **Guidance interval (0.22, 0.84) and (0, 0.7).**
  - If one lifts edge and lowers background share with both C2STs inside
    their CIs, it becomes the default sampler, with late projection, and DDO
    is re-benched with it.
  - If (0, 0.7) lifts detail but loses the prompt's composition, the high-t
    guidance is needed but too strong there. Try a ramped scale (1.5 at
    t > 0.7, 3 below) or APG, about 1 h each.
  - If both are null, drop the guidance family (APG, CFG-Zero*) unrun.
- **DDO's 1 h kill-gate** (alpha 4, tau 1e-3).
  - *Crash or OOM.* It is two graphs plus two reference forwards at 3B. Fall
    back to reference losses computed first under no_grad, or to alternating
    real and fake steps.
  - *Divergence.* That is d_real or d_fake running away, or held-out loss
    rising. Raise tau to 1e-2 (smaller beta) and set alpha 1, as 30 min
    arms.
  - *Null.* If d stays near 0, beta is too weak: tau 3e-4. If d separates
    and the samples do not move, the reference samples are stale, so run
    round 2 on fresh samples. Check the colour and size statistics of fakes
    against reals first. A discriminator that learns colour count instead
    of detail moves nothing useful.
  - *Pass.* Run self-play rounds: fresh 512 samples from the new weights,
    reference := new weights, 1 h each, benched each round. Continue while
    both C2STs fall. Then the alpha/tau grid and an n = 256 bench.
  - *One critic up, one down.* Read the arm stats (colours, Lrange, dither)
    for what it traded, and pair it with late projection.
- **TODO 162 SIZE arm.** If large-canvas detail rises, size tags join the
  default prompts and the next DDO round. If it is null, 162 closes.
- **If DDO and the sampler stall together:** the t 0.5-0.7 window is a
  capacity question after all. Run T_MU > 0 (logit-normal shifted towards
  high t, MSE kept) for 1 h; it is the positive reweighting that cannot
  fight MSE. Then discriminator guidance on DDO's sample set, then 163.
- **Not on the card, built while it is busy:**
  - ~~a prompt-following number~~: built, above;
  - dither-conditioned data: not needed as stated. 20% of the training
    set carries the tag, and it is followed at a third and rising. Longer
    training is the cheaper lever.

[Kynkäänniemi et al. 2024]: https://arxiv.org/abs/2404.07724
[Sadat et al. 2024]: https://arxiv.org/abs/2410.02416
[Fan et al. 2025]: https://arxiv.org/abs/2503.18886
[Karras et al. 2024]: https://arxiv.org/abs/2406.02507
[AutoLoRA]: https://arxiv.org/abs/2410.03941
[Chung et al. 2022, MCG]: https://arxiv.org/abs/2206.00941
[Ning et al. 2023]: https://arxiv.org/abs/2301.11706
[Li et al. 2023, time-shift]: https://arxiv.org/abs/2305.15583
[MixFlow 2025]: https://arxiv.org/abs/2512.19311
[Ma et al. 2025]: https://arxiv.org/abs/2511.19365
[Zheng et al. 2025]: https://arxiv.org/abs/2503.01103
[Zheng et al. 2025b]: https://arxiv.org/abs/2509.16117
[Kim et al. 2023]: https://arxiv.org/abs/2211.17091
[CAFM 2026]: https://arxiv.org/abs/2604.11521
[Li & He 2025]: https://arxiv.org/abs/2511.13720
[SD-πXL 2024]: https://arxiv.org/abs/2410.06236
