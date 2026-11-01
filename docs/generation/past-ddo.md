# Past DDO: what the critics read, what the literature adds, and the next steps per outcome

This document was written 2026-10-22, while DDO self-play round 2 was benching. It continues
[detail without a fight](detail-without-a-fight.md), and every number in it is on the n = 64
matched bench unless it says otherwise.

## Where the goal stands

| requirement | state | evidence |
|---|---|---|
| grid | met | late projection: every sample is on its native grid by construction |
| palette | count off with a fixed k, met with `NCOL=prompt` | DDO r1 at k = 16: log colours -0.87 against its real (below) |
| dithering | present, weakly prompt-led | soft rho 0.57 under `NCOL=prompt`; dither rho 0.24 [-0.01, +0.44] |
| SigLIP critic | **fails at n = 256** (the n = 64 tie was power and selection) | bench256 0.850 [0.815, 0.882] against floor 0.475 [0.427, 0.528] |
| pixel critic | **fails at n = 256** | bench256 0.614 [0.568, 0.661] against floor 0.430 [0.381, 0.479] |
| prompts | subject followed | R@1 0.953 against the reals' 0.938 |
| crisp | met | no soft edge survives projection |

The chroma factor was picked on these 64 prompts out of three tries (x1.0, x0.8, x0.67, then
x0.9). That is selection on the bench, so it is not a pass until bench256's 192 unseen prompts
repeat it at n = 256 against that bench's floor (pixel 0.430, SigLIP 0.475, +-0.05).

## What the pixel critic was reading: saturation

`probes/critic_why.py` follows Lopez-Paz & Oquab's advice to read a C2ST's surest calls
([ICLR 2017](https://arxiv.org/abs/1610.06545)). It does three things. It fits a logistic C2ST on
ten named per-image statistics, so the gap can be pinned to a number. It reads each statistic's
AUC and its rank correlation with the CNN's score. And it draws sheets of the surest fakes and
reals.

The ten statistics are:

* dither share, log colour count, soft share and edge share (`iris_caption.style`);
* isolated pixels and mean horizontal run;
* Oklab L range and mean chroma;
* palette spacing: the median distance from each colour to its nearest other;
* the share of luminance FFT energy above half Nyquist.

**The named statistics are a stronger critic than the CNN.** They separate at 0.871
[0.803, 0.927] on EMA30 `NCOL=prompt`, where the CNN reads 0.602. On DDO r1 at k = 16 they reach
0.821 [0.745, 0.888], where the CNN reads 0.674. Of the ten, mean chroma is the one the CNN leans
on most: Spearman with its per-image score is +0.37 and +0.52.

The surest fakes on both runs are fully saturated magenta-and-violet sunsets. The surest reals
have muted, hue-shifted palettes.

Paired against its own real, each fake is more saturated in 81% of prompts (EMA30, +0.027
[+0.017, +0.037] Oklab chroma) and in 88% (DDO r1, +0.040 [+0.029, +0.051]). That is 1.37x and
1.49x the real's median of 0.074. The snap arm, which skips projection, is just as saturated
(0.110), so the excess comes from the model and not from the palette fit. Oversaturation at high
guidance is the textbook CFG artifact: [Sadat et al. 2024 (APG)](https://arxiv.org/abs/2410.02416)
and [Lin et al. 2024](https://arxiv.org/abs/2305.08891) both name it. DDO raised it further, which
is the "more contrast and saturation" seen by eye in round 1.

**The kill-gate ran on the samples already in hand** (`probes/chroma_scale.py`). It scales each fake's Oklab chroma, keeps L
and hue, and re-runs both critics from scratch:

| DDO r1 pal | pixel C2ST | SigLIP C2ST | named stats |
|---|---|---|---|
| chroma x1.0 | 0.674 [0.579, 0.765] | 0.533 [0.428, 0.637] | 0.821 |
| chroma x0.9 | 0.521 [0.418, 0.620] | 0.504 [0.400, 0.607] | |
| chroma x0.8 | 0.467 [0.368, 0.569] | 0.500 [0.396, 0.601] | 0.779 [0.698, 0.856] |
| chroma x0.67 | 0.552 [0.453, 0.654] | | |
| snap x0.8 | 0.484 [0.381, 0.583] | | |

Prompt following is unchanged at x0.8: R@1 0.953, cos fake-real +0.019. The minimum near x0.8
matches the measured 1.49x excess, and x0.67 overshoots. The sampler now has `CHROMA` (an
output scale) and `RESCALE` (Lin et al.'s guided-v rescale, the fix aimed at the cause). Both
default to off.

**What the named-stats critic still sees at x0.8 (0.779):**

* *Colour count.* DDO r1 used k = 16 against the reals' median 25 (AUC 0.311). `NCOL=prompt`
  closes this, and it was not on for that bench.
* *Luminance high-frequency energy.* The fakes have 0.094 against 0.143 (AUC 0.370; paired
  -0.042 [-0.069, -0.011]). This is the diffusion high-frequency deficit that
  [Ricker et al. 2022](https://arxiv.org/abs/2210.14571) and
  [Corvi et al. 2023](https://arxiv.org/abs/2211.00680) measure in photos: an MSE objective
  under-weights high frequencies.
* *Soft share.* The fakes have 0.25 against 0.10. These are small colour steps, the ramps of
  near-identical colours. Under EMA30 `NCOL=prompt` it was 0.53, so DDO already halved it.

This is a third critic, stronger than the two the goal names. It belongs with TODO 165's final
exam: held out, never trained against.

## What the literature changes

**DDO itself** ([Zheng et al. 2025](https://arxiv.org/abs/2503.01103), appendix):

* *Sample size.* The paper draws 50k reference samples per round; we draw 512. Round 2's d_fake
  sat at -11 to -16 for most of the hour, while d_real stayed near -0.3 to -3. A
  likelihood-ratio discriminator that pushes 512 fixed fakes that far may be memorising them
  rather than learning "fake". *Check (minutes):* compute d on fakes held out of training. If
  they score near 0 while the trained fakes sit at -10, the fix is more fakes per round, which
  costs card time linearly.
* *Precision.* The paper disables mixed precision for diffusion DDO ("numerical precision is
  critical for the DDO loss"). Ours runs bf16 at tau = 1e-3, so a forward error of 1e-3 in the
  MSE difference is a full logit. *Check (minutes):* the same batch's Delta in bf16 and in fp32
  on round 2's weights. If the noise is a sizeable fraction of tau, the reference forward and
  the loss go to fp32.
  *Measured:* |d_bf16 - d_fp32| p50 0.05, max 0.17, on 32 rows whose fp32 |d| is 0.41. Every
  sign agrees, so bf16 stays (`probes/ddo_check.py`).
* *Schedule and selection.* The paper runs 12-28 self-play rounds on diffusion, raises the
  noise-level spread and lowers the LR in later rounds, and keeps the best checkpoint by FID each
  round. Ours: keep the round with the best bench, and lower the LR once a round's gain falls
  inside the CI.
* *Knobs.* Varying alpha at fixed beta behaves like varying beta, so one grid axis is enough.
  On VAR, larger alpha improved guidance-free FID and could hurt CFG. That is our round 1, where
  CFG 1 went past the reals' detail while CFG 3 landed on it.

**Self-consuming loops** ([Alemohammad et al. 2023](https://arxiv.org/abs/2307.01850);
[Shumailov et al., Nature 2024](https://www.nature.com/articles/s41586-024-07566-y)): training on
your own samples collapses diversity unless fresh real data enters every generation. DDO's
real-side term is that fresh data. Its fakes are still our own samples, though, and the bench has
no diversity number. *Add:* precision / recall / density / coverage
([Kynkäänniemi et al. 2019](https://arxiv.org/abs/1904.06991);
[Naeem et al. 2020](https://arxiv.org/abs/2002.09797); `prdc` on PyPI) on SigLIP vectors at
n = 256, with a real-vs-real control, read every round. A recall drop is the collapse signal, and
it shows before the critics move.

**Memorisation** ([Somepalli et al. 2023](https://arxiv.org/abs/2305.20086);
[Carlini et al. 2023](https://arxiv.org/abs/2301.13188)): text-conditioned models replicate far
more than unconditional ones, and duplicated captions drive it. bench256 draws 192 of its prompts
from training captions, so a memorising model would pass by copying. `prompt_follow.py` already
prints the trained-on against held-out own-real cosine gap. A gap whose CI excludes 0 means the
192 cannot certify, and the n = 64 held-out rows carry the verdict.

**Discriminator guidance** ([Kim et al., ICML 2023](https://arxiv.org/abs/2211.17091)): a
discriminator trained on noisy real and generated samples, after the score model is frozen,
corrects the score toward the data. It reached FID 1.83 and recall 0.64 on ImageNet 256 against
validation's 1.68 and 0.66. It is the inference-time version of what DDO trains in, and it
needs no generator gradient. The guiding discriminator must not be the scoring critic, or the
bench measures its own training signal: different architecture, different features, held-out
critics untouched.

**Adversarial post-training.** [APT](https://arxiv.org/abs/2501.08316) and
[ADT](https://arxiv.org/abs/2504.11423) tune a pretrained DiT against real data. ADT keeps the
diffusion loss "to prevent discriminator hacking" and uses a frozen-backbone discriminator
(DINOv2 with light heads, the [ADD](https://arxiv.org/abs/2311.17042) design). This is TODO 166
without the distillation: multi-step, diffusion loss kept. It is the next rung if DDO stalls.

**RL with a realism reward** ([DiffusionNFT](https://arxiv.org/abs/2509.16117), forward-process
and CFG-free, reported 25x Flow-GRPO's efficiency): proxy rewards are over-optimised. Gold
reward rises, then falls ([Gao et al. 2023](https://arxiv.org/abs/2210.10760)), and in diffusion
RL quality and diversity fall while the proxy climbs
([GARDO](https://arxiv.org/abs/2512.24138)). If a discriminator is ever a reward, it must be
re-fitted each round and scored by critics it never saw. It sits below DDO and discriminator
guidance.

**High-frequency loss weighting.** A positively weighted squared error in any orthonormal basis,
Fourier included, has the same minimiser as plain MSE: the conditional mean. So frequency-weighted
flow losses ([FourierFlow](https://arxiv.org/abs/2506.00862); the 2026 spectral-loss preprints)
reallocate capacity without fighting MSE, as `T_MU` does across t. They are a candidate for the
high-frequency luminance deficit. That deficit is a texture statistic, though, and DDO already
moved it (0.079 to 0.094), so rounds are the cheaper test first.

**Dithering.** Pixel-art practice favours the checkerboard and small ordered patterns over error
diffusion. Every editor ships a checker brush, and Bayer matrices are the larger-gradient form
([Pixel Parmesan](https://pixelparmesan.com/dithering-for-pixel-artists);
[pixnote](https://pixnote.net/en/learn/dithering)). Artists also warn against dither as texture
noise. Round 1 drew ordered checker in skies unprompted. Generative halftoning exists
([CDH, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/2492288f6878e6f99124b362604e58f5-Paper-Conference.pdf)),
but it is for binary print and does not carry over. The cheap lever is the projection's existing
`dith` arm (ordered between the two nearest palette colours), turned on only when the prompt
asks.

**Pixel-art generation papers** ([PixDiff-PIG 2025](https://www.researchgate.net/publication/398825200_PixDiff-PIG_Palette-Informed_Diffusion_for_Pixel_Art_Generation);
[SD-πXL](https://arxiv.org/abs/2410.06236)) use k-means palettes in Oklab, as we do. None
reports a realism C2ST or handles dithering, so there is no published bar to beat.

## bench256: the n = 64 pass did not repeat (2026-10-22)

`b256_r1_style6` is round 1, CFG 3, `STYLE_CFG` 6, Potts, x0.8, the best arm on the 64 bench, and it was
sampled on all 256 prompts (the held 64 reused bit for bit):

| row | bench256 | floor at n = 256 |
|---|---|---|
| pixel C2ST | 0.614 [0.568, 0.661] | 0.430 [0.381, 0.479] |
| SigLIP C2ST | 0.850 [0.815, 0.882] | 0.475 [0.427, 0.528] |
| named stats | 0.802 [0.764, 0.841] | |
| PRDC precision / recall / coverage | 0.832 / **0.692** / 0.438 | 0.826 / 0.829 [0.798, 0.849] / 0.456 [0.420, 0.489] |
| R@1, memorisation gap | 0.883, -0.0112 [-0.0286, +0.0076] | reals 0.816 |

**Why the 64 bench lied, in two parts.** The held 64 alone read SigLIP 0.448; the drawn 192, 0.842. Random
64-subsets of the drawn 192 read 0.68-0.76 and 128-subsets 0.75-0.82 (`probes/c2st_power.py`). A
linear probe on 1152 dims gains power steeply with n, and every arm since round 1 was picked on the same
64, so the best of a dozen draws with SE ~0.05 sits low. Every "tie" on the 64 bench is a tie within noise
on an underpowered test, and none of them is evidence. The literature agreed before we measured it: a frozen CLIP linear probe is a
standard fake detector from a handful of pairs ([Ojha et al. 2023](https://arxiv.org/abs/2302.10174);
[Cozzolino et al. 2024](https://openaccess.thecvf.com/content/CVPR2024W/WMF/papers/Cozzolino_Raising_the_Bar_of_AI-generated_Image_Detection_with_CLIP_CVPRW_2024_paper.pdf)).

**It is the samples, not the pipeline.** Reals sent down the fakes' embed path score 0.508 [0.459, 0.555]
against the stored reals, and the floor reads 0.475 (`probes/embed_path_ctl.py`).

**What SigLIP reads is not a pixel statistic.** Its held-out score correlates with no named stat beyond
|rho| 0.23 (hf). The fakest fakes are human portraits with photographic faces, and human prompts read
0.922 alone against 0.838 for the rest, so the gap is broad. Recall at 0.69 says the guided samples are
narrower than the reals. The named-stats gap is texture: more edge (0.237 against 0.194), more isolated
pixels (0.055 against 0.038), less dither and hf. Merging near-duplicate palette colours fixes pal_gap and
dither but moves named stats only 0.803 -> 0.781.

**What follows.** The sampler arms cannot close a 0.85. The gap sits where detail-without-a-fight put
the detail loss, between the network and its own sampling trajectory, and DDO round 2 at tau 5e-3, then
TODO 170 (discriminator guidance, ADT), are the levers aimed there. From here no decision is read off the
held 64. Arms are screened on 128 of the drawn 192, and the held 64 are scored once, on a candidate.

## Round 2, and why it bought nothing

Round 2 (chain-u: WARM and reference = round 1, 512 round-1 CFG 1 fakes, 1 h) is no better
than round 1. CFG 3 `pal` on the 64 bench:

| | raw | x0.9 | x0.8 | round 1 x0.8 |
|---|---|---|---|---|
| pixel | 0.715 | 0.608 | 0.524 [0.419, 0.623] | 0.467 |
| SigLIP | 0.572 | 0.540 | 0.527 | 0.500 |

The large-canvas foreground edge fell back to 0.167 (round 1: 0.245, real 0.264). R@1 is
0.969. Named-stats is 0.828. **W stays round 1.**

`probes/ddo_check.py` (step 3) says why, and memorisation is not the reason:

| set | d (EMA, all t) | share d > 0 |
|---|---|---|
| real_train | -0.18 [-0.27, -0.11] | 0.26 |
| real_held | -0.15 [-0.21, -0.08] | 0.22 |
| fake_train | -4.73 [-5.28, -4.23] | 0.00 |
| fake_held | -4.11 [-4.63, -3.63] | 0.02 |

- **The fakes were not memorised.** Fakes no round trained on carry 87% of the trained ones'
  d, so 512 fakes taught "what a round-1 sample is" and not those 512 images.
- **Reals got slightly *less* likely than under round 1.** The training log explains it. Live
  d_fake averaged -12 to -13 (round 1: -5 to -7), so at DDO_TAU 1e-3 the fake term's
  gradient per unit of error was 4 s(-12)/tau ~ 0.02. The real term's (d_real ~ -1 live) was
  s(1)/tau ~ 730. After its first few hundred steps, round 2 was MSE on reals tethered to
  round 1, and chain-r already showed that MSE on reals has nothing left to fix.
- **The fix was supposed to be tau, not more fakes.** About 5e-3 was meant to keep d_fake
  O(1). It did not (next section).

## Round 2 at tau 5e-3, and the end of DDO self-play

chain-z re-ran round 2 with DDO_TAU 5e-3 and nothing else changed. Over windows of six logged
steps up to step 474, d_fake averaged -4.9, -13.3 and -6.7, against d_real at -0.3 to -0.5. That
is round 2 at 1e-3 again: the model pushed its error on its own samples five times further, so
d = (err_ref - err)/tau landed in the same place. **The prediction above is refuted.** The fake
term saturates at any tau, because the fakes are separable from the reals. It does not matter how
the separation is scaled. The run was stopped at 25 minutes. Round 1's own gain was read on the
64 bench that bench256 later failed, so DDO has no measured gain left that survives n = 256.

**The drawn128 baseline** (bench256 positions 64-191, `probes/bench256.py` DEV=1; W, deployed
sampler) is what every arm from here is screened against. Pixel C2ST 0.603 [0.534, 0.675], SigLIP
0.827 [0.773, 0.875], named-stats 0.799 [0.742, 0.851]. Recall 0.725 against a floor of 0.833
[0.812, 0.861], precision 0.828, R@1 0.922 (reals 0.891). Fake against real medians: dither 0.0015
vs 0.0052, edge 0.223 vs 0.194, isolated 0.054 vs 0.038, hf 0.114 vs 0.151. On the full 256,
holding the drawing's checkers on dither-tagged prompts reads 0.623 / SigLIP 0.851, the same as
without it.

**ADT's kill-gate passes** (`probes/dino_c2st.py`). A linear probe on frozen DINOv2-S, using the
features ADT's critic heads read (hidden states 3/6/9/12, mean-pooled), separates bench256's W
fakes from their reals at AUC **0.964 [0.950, 0.976]**. SigLIP in the same script reads 0.859. The
per-sample ranks agree: rho(DINO, SigLIP) is +0.67 overall, +0.29 within fakes and +0.40 within
reals. So a DINO critic has plenty to learn, and what it flags is mostly what SigLIP flags.
Within fakes the agreement is only 0.29, which is the risk: ADT can win against DINO on cues
SigLIP does not weigh. chain-aa runs ADT (`ADT=1` in `probes/iris_caption.py`, 2 h from W) and
then CADS (0.7, 0.95, 0.25) on W, both on drawn128.

## ADT, 2 h from W: nothing moved (2026-10-22)

2,723 steps, about 1,100 of them generator steps (after 500 critic-only steps, every second
step), with the adversarial gradient at half the MSE gradient's norm throughout. On drawn128
against W:

| | W | ADT |
|---|---|---|
| SigLIP C2ST | 0.827 [0.773, 0.875] | 0.827 [0.775, 0.874] |
| pixel C2ST | 0.603 | 0.593 [0.524, 0.660] |
| named-stats | 0.799 | 0.796 [0.735, 0.847] |
| recall (floor 0.833) | 0.725 | 0.693 |
| dither rho / fake median (real 0.0052) | +0.40 / 0.0015 | +0.44 / 0.0012 |

Held-out flow loss was flat, so the run cost nothing and bought nothing. The critic is why:
its running token accuracy sat at 0.58-0.61 for the whole run and `g_adv` changed sign from
one logged step to the next. A batch-1 critic trained online never found what an offline linear
probe on the same features finds at 0.964 on 256 finished samples. FAIL (arXiv 2602.12155)
reports the same ordering for pathwise generator updates: a frozen vision-foundation-model
critic (DINOv3-B) was the weakest, and a critic on the flow model's own backbone (heads on its
intermediate features, text-conditioned) the strongest. The run had one OOM at 5,268 s on a
148 px image, which lost 1,664 s back to the checkpoint; a step that OOMs is now skipped.

## (d)'s gate: Iris's own tokens read less than DINO does (2026-10-22)

`probes/iris_c2st.py` is `dino_c2st.py` with (d)'s backbone in DINO's place. It takes Iris's base
weights with the caption's real tokens in the trunk, noises the image to t, mean-pools the image
tokens at blocks 8/16/24, and puts a linear probe on top. It runs on the same 256 W fakes and their reals:

| t | AUC | rho with SigLIP: all / fakes / reals |
|---|---|---|
| 0.1 | 0.931 [0.909, 0.951] | +0.55 / +0.13 / +0.16 |
| 0.3 | 0.906 [0.880, 0.931] | +0.54 / +0.13 / +0.19 |
| 0.5 | 0.885 [0.855, 0.912] | +0.50 / +0.14 / +0.10 |
| DINOv2-S | 0.964 [0.950, 0.976] | +0.67 / +0.29 / +0.40 |

The bar was DINO on both counts, and Iris misses both. Its best AUC sits below DINO's CI. Within
the fakes its ranking shares half as much with SigLIP's (+0.13 against +0.29), and that within-fake
rank is what a critic trains the generator on. The model's own features carry the caption, so they
are best placed to judge "drawn as asked", which is not where SigLIP's gap is. **BBC (TODO 170(d))
is not booked.** FAIL's ordering, with the model's own critic first, was measured on ImageNet SiT,
where the generator's features are its strongest; a pixel-space 3B model fine-tuned at K = 4 is
not that case.

## (c)'s gate: no frozen encoder's head is aimed at SigLIP's gap (2026-10-22)

DRL's reward is a linear head on frozen features, fitted reals-against-fakes. Resampling is its
training-free test: if picking the best of N seeds by that head does not move the bench's SigLIP
C2ST, training toward it will not either. `probes/reward_pick.py` takes W's 4 seeds of drawn128
(deploy sampler, 512 samples), fits each head on realctl's reals, never the bench's, and picks per
prompt with a fold that never saw that prompt. SigLIP's own head brackets what selection can buy:

| pick | SigLIP C2ST |
|---|---|
| one seed (no selection) | 0.805-0.830, mean 0.820 |
| CLIP B/32 | 0.814 |
| DINOv2-S / -B / -L | 0.805 / 0.794 / 0.806 |
| DINOv3-B / -L | 0.800 / 0.804 |
| SigLIP's own head (bound) | 0.754 |

The best frozen head (DINOv2-B) buys 0.026 of the 0.066 that selection can, and bigger encoders
are not closer. Their picks share little with SigLIP's: on the same samples DINO separates the
fakes at 0.964, but what it ranks as fakest within them is not what SigLIP ranks fakest. **DRL
(TODO 170(c)) is not booked.** Two things survive. DINOv2-S best-of-4 lowers the pixel critic
(0.599 -> 0.558) and named stats (0.781 -> 0.770), a cheap deploy option at 4x sampling. And the
bound itself, 0.754 against 0.820, says that most of the gap is not seed noise but sits in every
seed: it has to come from the model.

## chain-af: 25 steps, the padding kept, and two recall arms (2026-10-23)

W on drawn128 at 25 steps, one seed, Potts and chroma x0.8 (`scratchpad/chain_fast2.sh`):

| arm | SigLIP | pixel | named | recall | R@1 |
|---|---|---|---|---|---|
| 50 steps (d128_r1_style6) | 0.827 | 0.603 | 0.799 | 0.725 | 0.922 |
| 25 steps | 0.813 | 0.579 | 0.777 | 0.701 | 0.938 |
| 25, padding trimmed | 0.812 | 0.693 | 0.833 | 0.724 | 0.922 |
| 25 trimmed, CFG only below t 0.7 | 0.856 | 0.655 | 0.781 | 0.545 | 0.766 |
| 25 trimmed, CFG 2 / STYLE_CFG 4 | 0.793 | 0.578 | 0.779 | 0.663 | 0.906 |

25 steps is 50's equal and is the deploy default now. The LoRA trained on real tokens only, yet
the padded caption the base trained on draws better pixels (0.579 against 0.693 on the same seeds),
so TRIM stays off. The guidance interval loses on everything, as it did before. Lower guidance did
not buy recall (0.663): the narrowness is not CFG's alone. The CADS arm came out with R@1 0.008
and SigLIP 1.000, which is the condition destroyed, not a measurement; it is not read.

## The soft share is the palette's (TODO 171)

The named-stats critic's lead statistic, soft share, is mostly made *after* the model.
k-means lays the colour budget along the drawing's smooth gradients. At k 16 soft is 0.25,
and at the prompt's ~24 colours it is 0.53, against the reals' 0.096 at 25. A Potts prior on
the image's own palette (ICM, Besag 1986; `POTTS` in the sampler, `probes/potts_offline.py`)
brings soft, speckle, edge and run length to the reals' range. On round 1 at CFG 1 (whose
chroma, 0.066, needs no x0.8) it gives soft 0.077, iso 0.038, edge 0.188 and run 4.48,
against 0.096 / 0.031 / 0.156 / 5.11. What Potts cannot reach is luminance high frequency:
CFG 3 draws 0.09, CFG 1 draws 0.11 and reals 0.143. SDEdit from a real at t0 <= 0.7
recovers 0.13-0.14, which puts that gap at high t. Potts does not rescue CFG 1, though:
its SigLIP is 0.873, since unguided samples miss the caption's content. chain-v samples CFG 1.5 / 2 raw at
the prompt's budget, so that Potts and chroma can be applied offline.

## Queued steps, each with its outcomes and the next step for each

1. **DDO round 2** (done: W = round 1, see above; tau 5e-3 saturated too, so DDO self-play is closed). Every arm is scored raw
   *and* at chroma x0.8, since raw saturation now dominates the pixel critic.
   - *Both critics at or below round 1 at x0.8, with large-canvas edge held.* W = round 2 goes
     to chain-v.
   - *Round 2 is worse at x0.8, or loses edge.* W = round 1 goes to chain-v, and round 3, if
     run, takes CFG 3 fakes.
   - *Raw chroma climbed again.* DDO is learning guidance overshoot. Round 3 runs only together
     with `RESCALE`.
2. **chain-v**: bench256 of W at `NCOL=prompt`, CFG 3, about 1 h 40 m; then `RESCALE=0.7` on
   the 64 bench, about 25 min.
   - *Both critics' n = 256 CIs at x0.8 sit inside the floor ± 0.05 (a TOST against the floor
     with that margin), memorisation gap CI covers 0, and R@1 holds.* This is the claimed pass.
     Run 161's full bar (dither on request, PRDC) and 165's exam, write it up, and set the
     sampler default to `CHROMA` or `RESCALE`, whichever ties.
   - *x0.8 passes on the held-out 64 but not on the drawn 192.* The factor was fitted to the
     bench. Re-pick it on the drawn half only and certify on the held-out half, or switch to
     `RESCALE`, which has no per-bench factor.
   - *`RESCALE=0.7` reaches x0.8's chroma and critics.* It becomes the default, being the cause
     fixed rather than the symptom. If it desaturates but loses detail, keep `CHROMA` and try
     APG ([Sadat et al. 2024](https://arxiv.org/abs/2410.02416)).
   - *The pixel critic still separates with chroma matched.* Re-run `critic_why.py` on the new
     fakes. The next statistics in line are luminance high frequency and soft share.
3. **DDO hygiene** (done: no memorisation, bf16 noise 0.05 against the 0.3 bar; the fake term saturated, see above): d on held-out fakes, then bf16
   against fp32 Delta.
   - *Held-out fakes near 0.* The rounds learn the sample set, so draw 1024-2048 fakes.
   - *bf16 noise of 0.3 tau or more.* Run the reference and the loss in fp32.
   - *Neither.* Keep the setup, and lower the LR from round 3.
4. **Named-stats critic as a standing bar row** (CPU, done in `critic_why.py`). A pass on both
   named critics with this one above 0.6 is reported as such and not rounded up. Its two open
   statistics are what further DDO rounds are judged on.
5. **Dither on request** (`dith` arm when the prompt carries the tag; about 25 min of card).
   - *Dither rho rises and the pixel critic holds.* It joins the default.
   - *The critic rises.* Ordered dither reads mechanical, so restrict it to wide flat ramps, or
     drop it and let DDO rounds carry dither.
6. **If DDO stalls on high-frequency luminance:** discriminator guidance (Kim 2023) with a
   time-conditioned pixel CNN trained on the fakes, then ADT-style adversarial tuning with the
   flow loss kept. TODO 163 (the refiner) stays the fallback for texture.

## The pixel critic's gate: orthogonal to SigLIP at any receptive field (2026-10-30)

The owner's next design is a live discriminator on native pixels. `probes/pixel_pick.py` runs (c)'s resample test
with a CNN trained on native crops (realctl's reals against the other folds' fakes) in place of a frozen head, on
the same 512 samples:

| pick | SigLIP C2ST | rho to SigLIP's head within fakes |
|---|---|---|
| one seed (no selection) | 0.805-0.830, mean 0.820 | |
| c2st.net, 32 px crops (~18 px receptive field) | 0.821 | +0.003 |
| 5-stage CNN, 64 px crops (whole sprite) | 0.800 | -0.009 |
| DINOv2-B head | 0.794 | |
| SigLIP's own head (bound) | 0.754 | |

What a pixel critic finds fake is unrelated to what SigLIP finds fake, local or global. So a pixel critic alone
buys pixel statistics and leaves SigLIP's gap, and the semantic half has to come from a critic in a semantic space.
The run built on this trains both live and separately: a head on SigLIP features for the gap, a native-pixel critic
for the speckle that head's gradient asks for (pix_adv's failure), each retrained every step on a replay of recent
fakes, with DINO and the speckle statistics held out as the gaming check.

## DUO's first two hours, and Iris's base in int8 (2026-10-30)

DUO (`probes/iris_caption.py`, `DUO=1`) trains the scene LoRA from DDO r1's `last.pt` against both critics live: a
head on SigLIP2 patch tokens and ImageNet ResNet-18 fed native crops at 4x NEAREST, its BatchNorm frozen at ImageNet
statistics because every critic batch is one class. Each critic's update count and pull follow its accuracy in a
0.6-0.8 band. Benched hourly on scene128 (`bench.py`, deploy draw, retrieved prompts), against DDO r1 (deploy):

| arm | pixel C2ST | SigLIP C2ST | KID | prompt cos vs deploy | DINOv2-S C2ST |
|---|---|---|---|---|---|
| DUO 1 h | 0.590, +0.004 [-0.054, +0.058] | 0.726, **-0.042 [-0.067, -0.018]** | 0.016 | +0.002 [-0.001, +0.004] | 0.955 |
| DUO 2 h | 0.636, +0.035 [-0.029, +0.096] | 0.713, **-0.055 [-0.096, -0.015]** | 0.014 | **+0.005 [+0.002, +0.008]** | 0.961 |
| DUO 3 h (int8 base) | 0.571, +0.015 [-0.043, +0.076] | 0.667, **-0.100 [-0.140, -0.062]** | 0.012 | +0.004 [-0.000, +0.007] | 0.927 [0.894, 0.958] |
| DUO 4 h (orphan term from 3.5 h) | 0.660, **+0.059 [+0.005, +0.113]** | 0.675, **-0.092 [-0.138, -0.046]** | 0.013 | +0.002 [-0.002, +0.007] | 0.925 [0.893, 0.953] |

SigLIP and the prompt improve; the pixel critic does not move inside +-0.06, and the fakes' orphan share holds at
0.12-0.15 against the reals' 0.06. Part of hour 2 was not trained: **139 of 1,127 steps OOMed and were skipped,
nearly all on the generator's adversarial (even) steps**, from 1 in 30 early in the hour to 1 in 4 after step
1,400, at every size down to 128x128. Late in the hour half the adversarial updates were lost, so hour 2's pixel
reading is not yet a reading of the method.

The bf16 frozen base is 6.0 of the card's 12 GB. `probes/iris_quant.py` asks whether it can sit there as torchao's
per-channel int8 under the LoRA, on 2 scene128 reals x 3 flow levels against bf16 with the same adapter: int8's
velocity error is **0.070 (max 0.131) of what the LoRA itself changes** in the velocity, and its LoRA gradient is
**cos 0.991 (min 0.981)** to bf16's. The base is 2.86 GB on the card. A 10-minute DUO run on it from the same
checkpoint skipped **0 of 106 steps** at 7.5-8.4 GB (bf16: ~11 GB), 336x256 scenes with the pixel critic training
included, at 0.8x bf16's step rate in the same minutes after a restart (6.0 against 4.8 s/step, 4.1 by its end).
In adversarial updates an hour that is a tie or better, with no bias against big scenes, so DUO trains on int8
from hour 3 and the hourly draws stay bf16, as deploy draws. Two traps on the way: without full activation
checkpointing autograd keeps every int8 Linear's dequantised bf16 weight for the backward (6 GB again), and Iris
checkpoints only in training mode.

## Contradictory captions in PLAN (2026-10-30)

The retrieved bench's prompts pair a qwen3-vl title with a *neighbour's* florence2 description, and its subject is
another one than the title's on **0.696 [0.607, 0.775]** of 125 prompts (`probes/caption_conflict.py`: the title's
first vocabulary noun has to be the description's first-sentence subject or a WordNet kind of it). Training's PLAN
pairs the title with the image's *own* florence2, and that disagrees on **0.512 [0.493, 0.531]** of 2,614 rows. On
those rows the noun head's tags carry the title's subject 0.555 of the time (0.881 where the two agree), so florence2
is the one that is wrong more often, as § 14hu's 0.51 against 0.73 says.

From DUO hour 5 the plan paragraph is florence2 only where it agrees with the title, and otherwise the image's
nouns:v1 tags, likeliest first ("It shows horn, warrior, armor, ..."; precision 0.877, § 14jd). The new bench
`scratchpad/scene128_retr_agree` (`AGREE=20 plan_prompts.py retrieve`) uses the first of the top 20 neighbours whose
florence2 agrees. It falls back to tags on 30 of 128 prompts. The hourly benches stay on `scene128_retr` so the
hours compare. A fresh long qwen3-vl description (~4 h of card) is held as the lever if conflicts persist. Its own
invention rate has to be measured first, because a longer answer than § 14hx's 0.135 one-sentence caption may
invent more.

## The colour term off, an orphan term on (2026-10-30)

W_PAL ran DUO's hour 4 at 0.1 of MSE's gradient: the raw rollout already sat ~5/255 from its own k-means palette
(res_pal median 0.0012) and the fakes' orphan share was 0.127 against hour 3's 0.136 - noise on 12 logged G steps,
so no bound, but an orphan on an exact palette colour costs that term nothing, so it was never aimed at the tell that
is left. Off from the hour-4 restart (W_PAL default 0), which also saved its backward through the rollout.

Is the pixel critic going to learn the orphans by itself? `probes/pix_orphan_sense.py` on hour 4's critic says not as
it stands. Real 64 px crops with orphans added (0.046 -> 0.087 of pixels) lose 0.040 [0.021, 0.058] logit, AUC 0.540;
removing the orphans from hour 3's bench fakes (0.076 -> 0.027) gains 0.054 [0.040, 0.067], AUC 0.607, so it reads
them a little. Its gradient does not say how to fix them: the descent step on a fake's orphan points toward its
neighbours' colour on 0.500 [0.496, 0.503] of 79,291, and |grad| there is 1.19x the rest. The controller adds a
reason it may never learn them: it skips the critic's steps above 0.8 accuracy, which the other tells already give.

So W_ORPH (0.3, weighted like the critics) asks for the excess directly: of the raw rollout, the q most unlike their
nearest 4-neighbour, q = the fake's orphan share over its own real's, so the real's dither stays free and the
gradient is the fix by construction. The orphan rate is no longer a gaming check; DINO and the bench's speckle stats
are.

## Hour 3's failure modes, and which ones get their own term (2026-10-30)

Eight random hour-3 bench draws (`s128_duo_3h_retr_c3s6`, seed 7: #12 #14 #18 #24 #38 #82 #93 #101), read by eye.
All sit on a true grid with hard edges; #93, #101 and #38 would pass in the dataset. Per bench statistic, fakes
against scene128's reals (AUC above 0.5 = fakes higher; any one statistic is weak, the ten together 0.837):

| statistic | AUC | fakes p50 | reals p50 |
|---|---|---|---|
| ordered dither (`style`) | **0.316** | 0.0010 | 0.0039 |
| luminance range | 0.596 | 0.860 | 0.790 |
| edge share | 0.579 | 0.173 | 0.130 |
| isolated pixels | 0.541 | 0.040 | 0.031 |
| run length | 0.437 | 4.32 | 5.32 |
| colours (log) | 0.461 | 52 | 34 |

Split per image, orphans are two things: lone speckle (p50 0.031 against the reals' 0.018) and checkerboard dither
(an orphan matching 2+ diagonals, 0.005 against 0.008). The fakes have too much of the first and too little of the
second, so the orphan term now skips dither-shaped pixels in both its count and its pull (live from hour 5): pulling
every orphan would have cut the dither to fix the speckle.

What is left, and why each one waits for the critics rather than getting a term. The owner's argument: once the
critics fall under 0.8, they have to find new tells, and these are the candidates.

* **Ghost contours**: faint 1 px wavy outlines inside smooth skies (#93, #24, #18). Local texture inside a 64 px
  crop, so the pixel critic can see it, and it is part of the edge-share and luminance-range excess above. No term;
  if it is still visible once the speckle is gone, it gets `pix_orphan_sense.py`'s test (does the critic flag it,
  does its gradient point at the fix) before it gets a loss.
* **Incoherent objects**: a weapon floating beside its owner (#82), a scribbled sun next to a swirl moon (#18).
  Global, so it is SigLIP's to see (all three of its heads read the whole image) and the pixel critic's crops
  cannot. No term: no hand-made loss knows what "holds the axe" means, and DINO's 0.927 is the check that it
  improves.
* **Signatures** (#38's corner scribble): the reals carry them, so it matches the data, not a tell. Making it
  controllable is a caption job (say "signed" in training prompts), for the quality phase below.
* **Posterisation** (#14, 5 colours, 1-bit blocks): one image, not the trend. The fakes have *more* colours than
  the reals (p50 52 against 34). No term.

Parity settles it: a critic at chance has no tell left that its architecture can read, so every such tell is learned
before parity, rare ones later than common ones, and the generator then learns to fool it. What has to be checked is
coverage, not patience: the pixel critic reads native texture in 64 px crops, SigLIP's three heads the whole image.
A failure mode gets its own term only if it is outside both (as orphans were in practice: the gradient did not point
at the fix), and that is what `pix_orphan_sense.py`'s kind of test answers.

**Later, once both critics sit at the floor: a quality anneal.** At par, the critics only tell us that DUO matches
the data's average, and the data's average includes its weak drawings. The next run swaps the critics' reals for
the corpus's best: the owner's 4s and 5s, and the taste model (`pref`) above a high cut. The critics then learn
only the quality gap, and the generator learns to close it. todo/181 holds it, gated on the floor.

## The one way parity can lie: critics too small to hold every tell (2026-10-30)

The owner's caveat on "the critics learn every tell". A critic can only hold as many tells at once as its capacity
allows. Too small, and it drops an old tell to learn a new one, the generator brings the old one back, and the run
circles below dataset level while the live critics read near chance. DUO's replay does not stop this on its own: it
is the last 512 fakes (about 40 min) and starts empty at each hourly restart.

Two readings catch it, both from `probes/duo_cycle.py` (CPU, about 15 min, run after each hourly bench):

* **Forgetting matrix.** Every saved critic scores every hour's bench fakes against scene128's reals. Later fakes
  are better, so a healthy later critic flags an earlier hour's fakes at least as well as that hour's own critic.
  A cell more than 0.05 under the diagonal is a forgotten tell.
* **Capacity gap.** The newest critic's AUC on the newest fakes beside the bench's C2ST, which trains fresh
  classifiers from scratch on the same samples. A live critic near chance while the fresh one still separates
  them means the live critic is behind, not the generator done.

The bench's fresh C2ST is the yardstick for parity, never the live critics' accuracy. The named stats' per-statistic
AUCs across hours are the third witness: a statistic that goes to 0.5 and comes back is a cycle by eye. If cycling
shows up, the levers in order: a long replay that survives the restarts (a reservoir over the whole run), then
more critic capacity (a wider pixel net, a fourth SigLIP layer).

`crit_{h}h.pt` holds the critics at each hourly run's end from hour 6 on; 3.5 h and 5.0 h were lifted out of `last.pt` (hour 4's was overwritten first).

First reading (hour 3.5's critic, the only one saved yet): SigLIP critic AUC 0.887 / 0.866 / 0.856 on hours 1-3's
fakes, falling as the fakes improve and well above the bench's fresh 0.667, so it is not behind. The pixel critic
reads 0.553 / 0.536 / **0.503**: at chance on hour 3's fakes, while the bench's fresh pixel C2ST says 0.571 and the
named stats 0.837. That is the capacity-gap pattern. Two readings are not separated yet: the live critic is behind,
or it trained on training rollouts (a partial denoise from t >= 0.3) and is judging full deploy draws it never saw,
through 4 crops an image. The hour-5 and hour-6 rows tell which. If the gap holds on the newest fakes from rollouts
too, the pixel critic's capacity is the knob.

Hour 4 against hour 3: pixel +0.021 [-0.027, +0.070], SigLIP +0.024 [-0.019, +0.065], both ties; KID +0.003
[+0.001, +0.006]. Prompt dither-following fell 0.342 -> 0.218 (Spearman, n = 128, hour 1 read 0.223, so within its
noise). Pixel against deploy turned significant (+0.059), and its four hourly reads (0.590 / 0.636 / 0.571 / 0.660)
are one band at n = 128, no trend. Hour 4 carried a mid-hour restart (replay emptied, W_PAL off) and the orphan term
without the dither exemption, which landed with hour 5. The fakes' orphan share in training fell 0.14 -> 0.10 within
the half hour. Hours 5-6 decide: SigLIP has to move again, pixel has to leave its band downward.

### Hours 5-6, ghost contours, and the pixel critic on deploy draws (2026-10-31)

Hour 5: pixel 0.668, SigLIP 0.658. **Hour 6: pixel 0.639, SigLIP 0.647**, the best of the run. Against deploy, SigLIP
is -0.121 [-0.170, -0.075] and pixel +0.037 [-0.010, +0.081], a tie for the first time since hour 3. Against
plan-r1, both are ties. DINO, the held-out check, moves the other way: 0.925 -> 0.947 -> 0.954. That is the gaming
signal to watch: if it keeps rising while SigLIP falls, the run is fitting SigLIP's view and not the data.

**The ghost contours are deploy's Potts finish, not the model.** Each draw is saved raw (`raw_pal`) and finished
(`pal`). Raw skies are smooth, and every 1 px wavy outline appears in the finish. The cause is the penalty:
`pixcolor.potts` charges a pair closer than SOFT `soft + any` = 0.0075 and a farther pair only `any` = 0.0015. A
boundary pixel between two close shades pays 2 x 0.0075 to keep either, and 4 x 0.0015 + SOFT^2 ~ 0.0096 to become
a third colour >= SOFT away. The cheapest state of a ramp is therefore a seam (`tests/test_probe_potts_seam.py`
reproduces it on a synthetic boundary).

The finish still wins on the bench. Every seam-free variant loses SigLIP. On hour 5's 128 raw draws,
re-finished offline (`probes/potts_seam.py`, chroma x0.8 after, as deploy):

| finish | pixel | SigLIP | named | dither rho | thin share (reals 0.102) |
|---|---|---|---|---|---|
| none (raw) | 0.691 | 0.739 | 0.936 | | 0.272 |
| deploy 0.006,0.0015 (offline control) | 0.668 | **0.657** | **0.845** | 0.277 | 0.109 |
| mono 0.002 (every differing pair >= a near one) | **0.633** | 0.697 | 0.897 | **0.369** | 0.073 |
| mono 0.0075 | 0.672 | 0.700 | 0.938 | 0.164 | 0.059 |
| 0.0045,0.003 (near as deploy, far past the seam threshold) | 0.690 | 0.697 | 0.893 | 0.307 | 0.068 |

The offline control reproduces the shipped `pal` row to the third decimal (0.668 / 0.658). Each SigLIP read has
about +-0.045 of CI, but all three seam-free arms land 0.040 above deploy, the same direction. A likely reading
is in the last column: the reals draw 1 px lines (outlines) at 0.102, the deploy finish 0.109, and the seam-free arms
0.06-0.07. The seams stand in for line work that the model does not draw. So the finish stays, and the fix is the
model's: once its raw output has the reals' line work, the ramps that turn into seams are gone too. No term is added
for this. The critics judge the raw rollout, where the missing lines are visible to both of them.

**The live pixel critic does not transfer to deploy draws.** `duo_cycle.py` now scores what the critics trained on:
reals snapped to 64 colours as in `real_nat`, and the raw draws (ARM=raw_pal). Its first version fed native reals
and finished draws and read 0.426 on hour 5, which reflects the probe's own mismatch.

| critic | AUC on hours 1-5's deploy draws | bench's fresh C2ST |
|---|---|---|
| SigLIP, hour 6 | 0.943 / 0.920 / 0.911 / 0.923 / 0.901 | 0.658 (hour 5) |
| pixel, hour 5 | 0.540 / 0.537 / 0.541 / 0.546 / 0.532 | 0.668 (hour 5) |
| pixel, hour 6 | 0.513 / 0.507 / 0.495 / 0.468 / **0.434** | |

The SigLIP critic carries over to deploy draws and forgets nothing. The pixel critic runs 0.84 accurate on training
rollouts and sits at chance on deploy draws, below it on hour 5's. A fresh classifier separates those same draws
at 0.668. Its tells are therefore the training rollout's, and deploy draws do not carry them. The two pipelines differ
in three ways:

* The rollout is unguided. Deploy runs CFG 3 and style CFG 6.
* The rollout starts from a noised real at t <= 1 on the Euler grid. Deploy starts from noise on the 25-step DPM grid.
* The rollout gets a plain k-means snap at the real's count. Deploy fits its palette inside the loop from t 0.2.

The first is the likeliest, since guidance changes texture and chroma (deploy's chroma x0.8 exists because of it). The
test is one GPU pass once hour 8 ends: draw the 128 prompts at CFG 1 / style CFG 1, then score them with
`duo_cycle.py`. If the pixel critic's AUC rises toward its training accuracy, guidance is the gap, and the rollout
needs it. The bench still improves hourly, so the rollout's tells and deploy's overlap in part.

**Guidance stays, so the rollout gets it (2026-10-31).** The owner asked the other way round first: could deploy drop
guidance instead, since DUO's rollouts, and so all its critic pressure, are unguided? CFG 1 / style 1 at chroma 1,
paired against the same hour's deploy draw on scene128 (`scratchpad/guidance_check.sh`):

| hour | pixel_ens | SigLIP | R@1 |
|---|---|---|---|
| 0 (DDO r1) | +0.210 [+0.142, +0.280] | +0.212 [+0.156, +0.273] | -0.188 [-0.266, -0.109] |
| 3 | +0.199 [+0.115, +0.284] | +0.246 [+0.175, +0.315] | -0.195 [-0.273, -0.117] |
| 8 | +0.233 [+0.162, +0.303] | +0.274 [+0.206, +0.342] | -0.258 [-0.336, -0.180] |

Every interval clears zero by more than 0.1, and the gap widens with training: unguided SigLIP did improve
(0.980 -> 0.914 -> 0.927) but guided improved more. Chroma x0.8 on CFG 1 costs a further +0.034 pixel. Guidance is
also not the source of the noisy texture: hour 8's raw near-shade share is 0.83 unguided against 0.63 guided
(reals 0.16), orphans 0.129 against 0.108. So from hour 9 the rollout runs deploy's mix (ADT_CFG 3, ADT_STYLE 6,
the style-less row from the training caption split as the sampler splits it), with W_NEAR 0.3 on. Hour 9 kept all
three rows on the graph and lost 12 of ~180 steps to OOM, every one a scene of 74k px or more, so from hour 10 the
null and style-less rows carry no gradient. Steps are ~3x slower (16-19 s against 5.3 s).

### Hours 9-11, and the rollout made deploy's own draw (2026-10-31)

Scene128 bench, deploy preset (lower is better on the AUCs):

| hour | steps | pixel AUC | SigLIP AUC | R@1 | dither | DINO C2ST |
|---|---|---|---|---|---|---|
| 9 | ~180 | 0.592 | 0.662 | 0.859 | 0.385 | 0.944 |
| 10 | 241 | 0.606 | 0.627 | 0.906 | 0.159 | 0.948 |
| 11 (T_S_LO 1) | 239 | 0.598 | 0.632 | 0.898 | 0.189 | 0.951 [0.926, 0.972] |

Hour 11 against DDO r1: SigLIP -0.136 [-0.184, -0.090] and pixel +0.003 [-0.045, +0.050]. Starting every rollout at t = 1
(T_S_LO 1) moved nothing on its own. The live pixel critic went from 0.82-0.89 to 0.95-0.97 under it, and its AUC
on the bench's deploy draws is still near chance. So what it learned from the rollout was the rollout's tells.

**The draws ran on int8 from hour 3.** `iris_roundtrip.load` reads QUANT from the environment, and duo3.sh exported
`QUANT=int8` for the training base, so its draws inherited it. Hours 1-2, the CFG 1 checks and DDO r1's baseline drew
bf16. Every "vs DDO" difference above therefore also carries int8 against bf16. DEPLOY now pins `"QUANT": "int8"`
because that is what was being judged from hour 3 on.

**ADT_DEPLOY (hour 12 on).** The rollout is `Projected.rollout`, the same method deploy's pal draws call. Its
settings are the preset's: DPM++ 25 on the shift-4 grid, grid projection at every call, PALFIT resid at the
prompt's budget from T_FIT 0.2 (so in effect at the last call), unguided at t = 1, then CFG 3 and style 6, then
Potts and chroma x0.8. Gradient runs straight-through: the soft block mean takes the gradient of the hard
palette and the finish. ADT_K = 2 random calls keep their graph, and the two guidance rows that carry no gradient
are no_grad. `tests/test_probe_iris_palsample.py` pins rollout == FlowDPMSolver.sample (max diff 9.8e-7 on CPU, 0
uint8 pixels). That leaves no code-path difference between what the critics see and what is judged. The price is
**~25 s/step against 15**: the card is at 100% for 75 forwards a step. An hour is now ~145 steps against 240, so
hours are compared by step count from here, not by hour number.

**Overfitting, measured two ways.** At batch 1 the run has seen ~6,100 of 43,695 training rows, so 0.14 epoch.
Memorisation should not be possible yet, but it is watched anyway:

* *Generator copying* (`probes/duo_memo.py`). Each draw's nearest training row by SigLIP2 cosine, against the
  bench's held-out reals' nearest training row for the same prompt. DDO r1 is +0.0025 [-0.006, +0.011], and hours
  1-11 are +0.003 to +0.007, all with intervals that include 0. Hour 11 is +0.0052 [-0.0030, +0.0129], and the bound
  is an eighth of the 0.10 from a typical neighbour (p50 0.89) to a recolour (0.99, docs/measured/duplicates.md § 13).
  The closest draws (0.966 max, against 0.988 for a held-out real) share a subject with their neighbour and not a
  drawing (compass rose, sunset ridge).
* *Critic memorising its reals* (`probes/duo_critfit.py`). Each hourly critic scores 128 training reals against the
  128 held-out reals. AUC 0.5 means it learned pixel art and not these images. Of 192 training rows drawn, 68 survived `prepare` and the
AREA cut. Every critic from 3.5 h to 11 h is 0.48-0.57 on both heads, and every interval includes 0.5 (hour 11:
SigLIP 0.538 [0.448, 0.625], pixel 0.508 [0.424, 0.597]). At this n the probe rules out only AUC above ~0.63, a
quarter of the way from chance to a critic that knows its reals perfectly. That is enough for a run at 0.14 epoch;
rerun it with more rows once the run passes 1 epoch. ADA's r_t is not readable here: the pixel critic's sign
threshold drifts (it scores 0-100% of reals as real depending on the hour) because the controller holds accuracy on
fakes and reals together.

**Both critics are mostly frozen, and the generator does not catch them up.** That probe turned up something
else. SigLIP's heads are bit-identical from 5 h to 6 h, 6 h to 7 h, and 10 h to 11 h, and moved 0.8% from 7 h to 8 h.
The pixel critic moves 8-17% an hour. The cause is the controller: above DUO_ACC's 0.8 a critic skips its step,
"and the generator catches up". After hour 2, SigLIP's accuracy on the newest fake sits at 0.83-0.96, so it trains
on 0-10% of steps. The pixel critic is at 0.86-0.95 and trains on 5-15%. A critic frozen while it wins at 0.9 for
4,000 generator steps, at full pull (duo_gate = 1), means the generator's gradient does not move what the critic
reads. The controller skipping a winning critic is not the fault. The bench plateau (SigLIP 0.627-0.662, pixel
0.59-0.61 over hours 9-11) is the same fact seen from outside. This is the next question, and a sample answers
it: freeze both critics, take ~200 generator steps on a fixed prompt set, and measure whether their accuracy on
fresh draws falls. That separates "the pull is too weak" (W_SIG / W_PIX, or ADT_K above 2 of 25 calls) from "the
straight-through path does not carry it". Hour 12 on deploy rollouts is a partial answer already: the pixel
critic's accuracy fell from 0.93 to 0.79 within the first ~40 steps and it resumed training, while SigLIP stayed
at 0.88-0.90.

**More data is not the lever yet.** The gated pool at the run's cut (pref >= 4, sides 128-512) is 51,058, and the run
uses all of it but the AREA cap and the bench. Loosening widens it: pref >= 3.5 is 101,791 (115,230 to side 768),
and pref >= 3.0 is 146,073. That is worth doing once training passes ~1 epoch, which is ~300 h of card at ~145
steps/h. Before then a new row costs as much as a repeat would and is not seen any sooner. The sign to act on is
the critics' train-vs-held-out AUC rising, or draw - real in duo_memo leaving zero.

**Hour 11's draws by eye (128 prompts, real beside draw).** On grid, crispness and palette discipline at 3x zoom,
the draws are hard to tell from the reals: no off-grid pixels, flat fills, clean outlines, and dither where the real
has it. Most failures are content, not medium:

1. *Text is glyph soup.* Every prompt with lettering in the real ("HAPPY ...", title cards, dialogue boxes,
   signatures) comes out as letter-shaped noise, and some draws add it without being asked (a "Your new ..." corner
   on a plain night sky). This is the commonest tell a person would catch. The base model has no text skill at
   this scale, and the critics see it only on the few crops that land on it.
2. *Multi-panel and sheet prompts drift in content.* Character sheets, "four backgrounds" and portrait-plus-icon
   sets keep the layout but not the subject: three clown portraits came back as six black cats in hats.
3. *Named IP and odd species fall back to a neighbour.* Buzz Lightyear became a collage, and the "pigeon" caption
   followed its long description to a penguin. These are prompt-following failures, and R@1 0.90 counts them.
4. *Large flat areas get a stipple.* A castle on a grey cliff filled the rock with an irregular 1 px speckle that
   is neither the real's flat fill nor an ordered dither. A quiet night sky came out as near-empty horizontal bands.
5. *The palette is always full.* 60% of draws use exactly their budget and 3% use under 0.75 of it. Reals
   are a median 7 / 12 / 26 under caps of 8 / 16 / 32, so 26% sit under 0.75 of the cap. On "rich palette" prompts
   reals use 131 colours against our 64. `budget()` has noted this since DDO, and `NCOL_SCALE` was never measured.
   Colour count is visible to both critics, so per the parity rule it is a tell they will learn first. One draw
   tests it: hour 12 at NCOL_SCALE 0.8 / RICH 128, paired against hour 12 at 1 / 64 (`scratchpad/duo7.sh`). If
   it wins, the setting goes into DEPLOY and so into the rollout too, because ADT_DEPLOY calls the same budget().

Items 1-3 are the base's ceiling under a 2B LoRA at this data size, and no critic term reaches them cheaply. Items
4 and 5 are the medium: 4 is what W_NEAR and the orphan term aim at, and 5 is a budget setting.

### Hour 12: the frozen-critic test is the live run (2026-10-31)

Hour 12 was the first hour on ADT_DEPLOY rollouts (steps 6,064-6,233). Hour-means of the critics' running accuracy,
per restart segment, from `logs/pad-job-duo.log`:

| segment from step | acc_sig | acc_pix | share of steps SigLIP trained | pixel trained |
|---|---|---|---|---|
| 4072 | 0.888 | 0.862 | 0.00 | 0.07 |
| 4432 | 0.882 | 0.895 | 0.00 | 0.02 |
| 4767 | 0.870 | 0.902 | 0.00 | 0.00 |
| 5398 | 0.883 | 0.844 | 0.00 | 0.12 |
| 5583 | 0.872 | 0.881 | 0.00 | 0.00 |
| 5824 | 0.910 | 0.911 | 0.00 | 0.00 |
| **6063 (ADT_DEPLOY)** | **0.871** | **0.829** | 0.08 | 0.13 |

The pixel critic's 0.829 is the lowest of the seven, about two segment-SDs (~0.025) under the earlier mean. It is not
yet read as the generator learning faster. The drop from 0.95 to 0.77 came in the first ~40 steps, too few for the
LoRA to move much, and it is the moment the fakes changed: the critic was fitted on the old rollout's fakes and was
first shown deploy's cleaner draws then. Segment 5398 has the same shape with no change of path (0.92 -> 0.79,
mean 0.844). SigLIP's 0.871 is inside its earlier range (0.870-0.910).

That means the planned frozen-critic test was dropped. With accuracy over DUO_ACC's 0.8 the live run's critic does
not step, and duo_gate is 1, so the pull is full: that *is* the test. Hours 9-11 already ran it for the old path for
~2,000 steps on SigLIP (stepped on 0% of them), and accuracy did not fall. On the old path the generator did not learn
SigLIP's signal. Hours 13+ answer the same question for ADT_DEPLOY at no extra cost.

The owner's reading of a flat SigLIP is sequential: the generator may be closing the pixel critic's tells first, and
the two critics overlap, so SigLIP can move later, once the pixel critic is beaten. That fits ADT_DEPLOY's hour, but
not hours 9-11, where neither critic fell. The adaptive weight fixes each term's gradient *norm* at w x MSE's, so the
LoRA does not choose a critic by strength. What decides which tell closes first is the *directions*: SigLIP's pull
against the pixel critic's and against MSE's. From hour 13 the step log carries those directions on every fourth G
step: `cos_ps` (SigLIP's LoRA gradient against the pixel critic's), `cos_sm` and `cos_pm` (each against MSE's). The
rule, written before the result, now has three cases:

* both critics flat over 0.8 and neither training: nothing is learned on this path either, so raise the pull
  (W_SIG/W_PIX 0.3 -> 1.0, or ADT_K);
* the pixel critic beaten (near 0.8 and training again) while SigLIP stays flat, with `cos_ps` > 0: the overlap the
  owner describes, so keep training and re-read once the pixel critic sits near chance;
* the same, but with `cos_ps` or `cos_sm` clearly negative: SigLIP's tell is fought by the other terms and will not
  close by waiting, so W_SIG goes up on its own.

**Hour 12's bench: worse than hour 11 on both judges.** Scene128, deploy preset, paired on the same prompts and seeds:

| arm | pixel AUC | SigLIP AUC | R@1 | dither | paired against | d pixel | d SigLIP | d R@1 |
|---|---|---|---|---|---|---|---|---|
| hour 12 | 0.654 | 0.669 | 0.867 | 0.292 | hour 11 | +0.049 [+0.017, +0.081] | +0.038 [+0.013, +0.065] | -0.031 [-0.086, +0.016] |
| hour 12, NCOL_SCALE 0.8 / RICH 128 | 0.620 | 0.660 | 0.875 | 0.187 | hour 12 | **-0.049 [-0.081, -0.019]** | -0.009 [-0.023, +0.004] | +0.008 [-0.016, +0.039] |
| hour 12 on the agree prompts | 0.655 | 0.666 | 0.891 | 0.381 | hour 12 | -0.013 [-0.054, +0.026] | -0.003 [-0.045, +0.038] | +0.023 [-0.031, +0.078] |

The palette scale wins on the pixel critic at no cost elsewhere, so `NCOL_SCALE 0.8` / `RICH 128` are in DEPLOY from
hour 13's draw on, and in the rollout from hour 14's run (hour 13's process had already read the preset). The agree
prompts move R@1 by +0.023 with an interval that includes zero and a +-0.05 half-width: on 128 prompts the bench cannot
tell title/description conflict from the fallback-to-a-neighbour failure, so that question stays open, not answered.

The hour-12 regression is the first hour on ADT_DEPLOY rollouts with both critics frozen above DUO_ACC's 0.8 the whole
hour (n = 0): a full pull from critics that no longer learn is a fixed target the LoRA can overfit, and side by side the
draws gain speckle and busier detail on flat areas (failure mode 4) without any new break. One hour is not a trend.
Hour 12's weights are kept as `h12_last.pt`; hour 11's are gone, because the hourly runs stopped on the hour, before the
in-loop `s{h}h.pt`, and only `last.pt` carried them (fixed: each run now writes its `s{h}h.pt` at its end). The rule
for hour 13, written before it: its draw is paired against hour 12 at NCOL 0.8 (the same preset). If it is worse
again on both critics, the ADT_DEPLOY hours are drifting rather than noisy, and hour 14 starts from `h12_last.pt` with
the critics stepping every G step (DUO_ACC's upper bound lifted) instead of running the prompt terms on a drifting base.
If it is level or better, hour 12 was noise and the schedule stands.

**Hour 13: level with hour 12, and case 1 of the rule.** Paired against hour 12 at the same preset (NCOL 0.8):
pixel +0.010 [-0.017, +0.038], SigLIP +0.014 [-0.011, +0.040], named stats -0.030 [-0.061, -0.000], R@1 +0.016
[-0.031, +0.062]; absolute 0.635 / 0.674 / R@1 0.891, CLIP draw - real -0.0052 [-0.0126, +0.0018]. So hour 12 was
not the start of a drift and the weights carry on. The critics: SigLIP ~0.92 and trained on 2% of steps, the pixel
critic 0.75-0.91 and trained on 12%; on the 8 logged direction samples `cos_ps` +0.07, `cos_sm` +0.00, `cos_pm` -0.05
(each sample spans -0.29 to +0.08). The pulls are near-orthogonal, neither fighting nor helping, and neither critic is
caught. That is case 1: nothing closes by waiting, so the pull goes up. Hour 14 was stopped six minutes in and
restarted from hour 13 at W_SIG = W_PIX = 1.0 (adaptive weight fixes each term's gradient norm at w x MSE's, so this is
3.3x the pull), with the prompt terms each moved back an hour (W_TXT from 15, W_MAT from 16) so each change is read
alone. Yardstick: hour 14 against hour 13, both critics' AUCs paired, and the live accuracies falling under 0.8.

**Hour 14 at 3.3x the pull: level again.** Paired against hour 13: pixel +0.008 [-0.021, +0.040], SigLIP -0.014
[-0.040, +0.012], named +0.020 [-0.008, +0.047], R@1 +0.031 [-0.008, +0.078]; absolute 0.651 / 0.660 / R@1 0.922, CLIP
draw - real -0.0051 [-0.0124, +0.0017]. The live critics moved the way case 1 wanted but not far: SigLIP's accuracy
0.92 -> 0.88 and trained on 7% of steps (2%), the pixel critic 0.83 on 12%, neither under 0.8. So the bigger pull
neither hurt (orphans flat at 0.10 against the reals' 0.063) nor closed either judge by more than ~0.04 AUC, the bound
on both diffs. The schedule goes on unchanged: W_TXT from hour 15, W_MAT from 16.

**Text in the draws, the baseline before the prompt terms** (`probes/draw_text.py`, RapidOCR boxes as in
objects_text, on the 128 bench prompts, none of which quotes text). The reals carry legible text in 20/128 [0.098,
0.231]; hour 13's draws in 9/128, hour 14's in 6/128, paired draw - real -0.109 [-0.180, -0.039]. CLIP draw - real on
hour 14's 122 text-free draws is -0.0052 [-0.0123, +0.0016], the same as on all 128. So today the generator writes
*less* text than the data, and none of its prompt alignment comes from lettering. The gaming read for hours 15-16 is
the draws' text rate climbing past the reals' 16%, or CLIP on text-free draws falling behind CLIP on all of them.

**Hour 15, W_TXT on: level, and no lettering.** Against hour 14: pixel +0.003 [-0.025, +0.030], SigLIP +0.015
[-0.005, +0.035], named +0.030 [+0.005, +0.057], R@1 -0.008 [-0.039, +0.016]; absolute 0.670 / 0.675 / R@1 0.914.
CLIP draw - real -0.0041 [-0.0112, +0.0027], CLIP R@1 0.555 (hour 14 0.461, unpaired). Text in 8/128 draws (reals
20/128), CLIP on the 120 text-free -0.0027, so the hinge bought nothing through lettering. `txt_gap` averaged -0.004:
the fakes were already level with their reals on most steps, which is why the hinge (zero once level) moved little.

**Hour 16, W_MAT on: the first gain since hour 11.** Against hour 15: pixel -0.003 [-0.037, +0.033], **SigLIP -0.035
[-0.061, -0.011]**, **named -0.042 [-0.071, -0.014]**, R@1 -0.008 [-0.047, +0.023]; absolute 0.639 / 0.640 / R@1 0.906,
the lowest SigLIP AUC of the run beside hour 11's 0.632. CLIP draw - real -0.0022 [-0.0094, +0.0049], R@1 0.562; text
in 9/128, CLIP on the 119 text-free -0.0007. The matching critic sat at 0.55 accuracy and trained on every step it was
offered (its acc never reached DUO_ACC's 0.8), `mat_r` 0.86. Why a prompt critic moves the text-blind SigLIP judge is
not settled: the likeliest reading is that a draw has to look like *its* subject's reals, which are narrower than the
corpus SigLIP compares against. The dither-following rho fell 0.273 -> 0.099, about 1.5 standard errors at n = 128
(rho's SE ~0.09), so it is watched, not acted on. Hours 18-21 follow 17 with every term on (driver12).

**Hour 17 gave back hour 16's gain.** Absolute 0.628 / 0.616, CLIP draw - real -0.0046 and R@1 0.555. Against hour 15,
SigLIP -0.059 [-0.093, -0.027]; against hour 11, -0.015 [-0.052, +0.024], so it is level with the start of the critic
run. Pixel has no trend over hours 11-17. Text shows up in 11/128 draws against 20/128 reals, so nothing is gamed
through lettering.

**Colour twins are merged in `finish()` at dE 3 (TWIN, deployed 2026-11-01).** k-means leaves palette entries closer
than dE 3 (CIELAB). They draw thin contour networks across flat areas (qual17's zoom sheet). Merging each complete-linkage
cluster into its commonest member invents no colour. Re-finishing hour 17's draws, paired against the unmerged ones:

| dE | pixel | SigLIP | named | median colours |
|---|---|---|---|---|
| 3 | -0.012 [-0.052, +0.027] | **-0.009 [-0.017, -0.002]** | **-0.076 [-0.118, -0.039]** | 48.5 -> 26 |
| 2 | +0.003 [-0.030, +0.036] | -0.004 [-0.009, +0.002] | **-0.047 [-0.072, -0.023]** | 48.5 -> 28.5 |
| 2, dither prompts held | +0.013 [-0.025, +0.048] | -0.004 [-0.010, +0.001] | **-0.044 [-0.068, -0.022]** | |

Reals have a median of 34.5 colours. The bench's dither rho fell 0.247 [0.064, 0.411] -> 0.091 [-0.089, 0.273], and
the cause is not lost dither. Dither the prompt asked for rose (mean 0.0106 -> 0.0190 against the reals' 0.0588). So
did unasked dither (0.0031 -> 0.0147 against the reals' 0.0042): the drawings' dark backgrounds already carry checkers
of near-identical shades, and once merged they count as exact checkers. A zoom shows no change by eye. Holding dither
prompts out of the merge took rho to -0.004, so the hold is not deployed. The excess unasked texture is the drawing's,
not the merge's.

The merge is the last step of `finish()`, so the hourly draw and `rollout_deploy` (which scores `ps.finish` through
a straight-through estimator) both see it. Both critics judge the finished image. Draws from hour 18 on are therefore
compared against `s128_duo_17h_twin3`, not plain hour 17.

**Hour 18: level unmerged, worse merged.** Hour 18 still trained without the merge. Unmerged against hour 17: pixel
+0.001 [-0.045, +0.044], SigLIP +0.001 [-0.025, +0.028], named -0.019 [-0.048, +0.010]. Both re-finished at TWIN 3
(`s128_duo_18h_twin3` vs `s128_duo_17h_twin3`): **pixel +0.046 [+0.008, +0.085]**, SigLIP -0.000 [-0.025, +0.026]. So
the merge's pixel effect is not stable across checkpoints: -0.012 on hour 17's draws, about +0.033 on hour 18's.
Hours 19-21 are the first to train with the merge in the critics' view, and they read against merged draws. Text
shows in 9/128 draws against 20/128 reals. Hour 19's first run crashed on a three-argument `ps.finish` call from an
uncommitted dither-hold edit, which was live when it started. duo3.sh's fallback then set MAT_FROM=99, so **hours
19-21 run without W_MAT**, a with/without read against hours 16-18.

Throughput: about 180 steps an hour since hour 11 (~20 s a step), so ~90 generator updates an hour at ADT_G 2.
Each step pays a full deploy draw (25 DPM++ steps x 3 guidance forwards, ~16 s of a deploy draw's time), but only
every second step uses it for the generator.

### Contradicting short and long prompts: retrieval, not the captioner (2026-11-01)

A bench prompt is a title plus a description, and the description is a retrieved neighbour's florence2 caption
(`plan_prompts.py retrieve`). On `scene128_retr`, 90/128 descriptions name a noun the title contradicts
(`caption_conflict.agrees`). Pooled over hours 15-17, R@1 on those prompts is -0.095 [-0.175, -0.013] against the
agreeing ones. 14 of hour 17's 16 misses are conflicts, and each draws the description: pigeon/penguin, crystal tree/
rocks, robots/Mario, tennis at night/sunset, dragon/night sky, skeleton/cave. The model follows the long prompt.

Better Qwen3-VL captions would not fix this. The conflict exists because the description belongs to a *different
image*. A perfect caption of the neighbour still describes the neighbour. Training captions are already gated the
same way: since DUO hour 5 the plan uses florence2 only where it agrees with the title, else noun tags. Re-captioning
the corpus with Qwen's long descriptions costs ~4 h of card, and an invention-rate check has to come first. It buys
nothing against this failure. At deploy the fix is the planner: agree retrieval (`scene128_retr_agree`, AGREE=20,
which on hour 12's draws scored R@1 0.878 against 0.844 on the 90 conflict prompts), or a title-only or LLM-written
description. It costs no card, so training continues.

### A prompt term, and what prompt following already is (2026-10-31)

Neither critic sees the prompt, so MSE was the only term tying a draw to it, and a fully adversarial run (the owner's
question) would be free to ignore prompts. The cheap prompt term reuses what DUO already runs: SigLIP2's image tower,
plus its base text tower on the title (on the CPU, ~0.1 s a G step), scored as cosine.

Before choosing its form, the gap was measured with two judges, each as draw - real for the same title:

| | SigLIP2 (bench, pixel_nouns text) | CLIP B/32 (`probes/prompt_clip.py`, independent) |
|---|---|---|
| hour 11 | -0.0051 [-0.0118, +0.0013] | -0.0034 [-0.0105, +0.0036] |
| hour 10 | -0.0041 [-0.0108, +0.0024] | -0.0053 [-0.0124, +0.0015] |
| hours 3-8 | -0.0043 to -0.0061, every CI across 0 | |

On average the draws already match their titles as well as the reals do, within ~0.012 of SigLIP cosine. That is a
thirteenth of the spread between an image's own title (0.168) and another prompt's (0.013). So the term's work is
the tail, the individual misses (Buzz Lightyear, the pigeon), not the mean.

The form is therefore a **hinge to the prompt's own real**, the same shape as orph and near: the loss is
cos(real, title) - cos(fake, title) while the fake trails, and nothing once it is level (`W_TXT`, 0.3 x MSE's gradient
like the other terms). The alternative was plain CLIP guidance (maximise the cosine). That is frozen and unbounded,
and its known game is writing the subject's name into the image. SigLIP reads text, and glyph soup is already hour 11's
commonest tell, so the uncapped form would pay for exactly that failure. With the hinge, a draw gains nothing by
being more on-prompt than its real.

The bench's R@1 and cos read the same image tower, so they could score that game as prompt following. The hourly bench
now adds CLIP B/32's draw - real (it shares neither tower). The check is that prompt-following gains show on CLIP as
well as on SigLIP. A SigLIP gain with CLIP flat is the game. Checked on the CPU: the text vectors equal
`embed.query_text`'s (cos 1.000), 12 reals score 0.168 against their own titles and 0.013 against the others (R@1 0.83),
and the gradient reaches the drawing.

On from hour 14 (`scratchpad/duo3.sh` TXT_FROM), so hour 13 stays a clean read of the critics' gradient directions.

### A critic that reads the prompt, from hour 15 (2026-10-31)

The owner asked for the retraining version now rather than after the hint term: a fixed scorer can be gamed, and a
critic that is retrained on the fakes stops paying for whatever game it is shown. `W_MAT` is a projection discriminator
(Miyato & Koyama 2018, the conditioning StyleGAN-T's and GigaGAN's discriminators use). It has two small heads: one on
SigLIP2's pooled image vector, which comes out of the SigLIP critic's own forward pass, and one on the generator's own
text states for the caption, averaged over tokens and layers. Those are the vectors the generator is conditioned on,
already encoded every chunk, so the text costs nothing and has no 64-token limit. The logit is relative,
d = s(x, t) - s(x, t'), with t' a random other caption from the chunk:

- **No text-blind tells.** Any part of the score that ignores the caption cancels, so this critic cannot relearn the
  SigLIP critic's tells, and its pull on the generator is alignment only.
- **It must read the caption.** A real reads real only if it beats a wrong caption. That is GAN-INT-CLS's
  mismatched-real negative without a third class. `mat_r` in the log is the share of reals that do.
- **No pull while draws align.** The DUO_ACC controller gates it like the other two critics. Draws that align as well
  as reals hold it at chance, and then it pulls nothing.

It has its own optimiser and checkpoint key, so resuming the other critics is unchanged. A run that dies with it on
reruns the same hour without it (`duo3.sh` MAT_FROM). It needs a second backward through SigLIP on each G step, which
W_TXT already pays.

It is read on the same yardsticks as W_TXT: CLIP B/32's draw - real, and R@1, on hours 15 and 16 against hour 14.
The log shows whether it learns the caption at all (`mat_r` well above 0.5) and whether it catches fakes (`acc_mat`).
If `mat_r` stays near 0.5, pooled vectors are too coarse. The next step is then cross-attention from the caption's
tokens to SigLIP's patch tokens, which can see where things are ("on the left").
