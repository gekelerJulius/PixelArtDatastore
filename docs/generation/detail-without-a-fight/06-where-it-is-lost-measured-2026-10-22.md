# Where it is lost, measured (2026-10-22)

previous: [The order](05-the-order.md) · part of [Detail without a fight: where the Iris LoRA loses it, and losses that
agree with MSE](../detail-without-a-fight.md) · next: [If X, then Y](07-if-x-then-y.md)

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
  reopened by [why-guidance-works.md](../why-guidance-works.md) (2026-10-24): the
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

  **What the pixel critic reads is saturation** ([past DDO](../past-ddo.md)).
  CFG 3 fakes carry 1.4-1.5x their real's Oklab chroma, and scaling DDO r1's
  chroma by 0.8 takes pixel C2ST 0.674 -> 0.467 and SigLIP 0.533 -> 0.500,
  both inside the floor at n = 64. The plan and its outcome tree continue
  there.
