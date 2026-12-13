# 185. Discriminator guidance on the deploy sampler's noisy state, then distilled into the LoRA

* **Status quo** - the one-critic run's 56h EMA at c3s6 (s128_full56_retr_c3s6) is the baseline. 51h read DINO C2ST
  0.916, SigLIP 0.815, R@1 0.445 (todo/180's figure; prompt_clip quoted the reals' line for every bench before a27180b,
  so treat it as unverified), live-critic held-out sig 0.913 / pix 0.965 / full 0.960. Every route that moves the
  LoRA by a critic has stalled: the pull's gradient is a surrogate (todo/180), and the owner notes that best-image
  preference tuning (DPO-style) already failed, so arm A of 180 was not run.
* **Improvement** - DG (Kim et al. 2023, arXiv 2211.17091) adds grad logit d_t(x_t) of a real-vs-sampler classifier to
  every solver step. For an optimal d that is exactly the missing score, and nothing differentiates the sampler. In
  Iris's velocity it is v - w t/(1-t) grad logit (`pad.gen.dg`). Gate: per-step 5-fold AUC of real-noised against the
  sampler's x_t, on 128 training captions (`probes/dg_noisy_gate.py`). Yardstick: the same three benches as the
  baseline on scene128_retr. The live-critic held-out AUC and DINO C2ST must fall, with a CI, and R@1 must not drop.
  If it works, distil it DDO-style: regress the LoRA toward the guided velocity, refit the heads, repeat.
* **Code ready** - yes for the draw. `pad.gen.dg` (feats at trunk blocks 4/8, a logistic head per step, the `Guide`
  hook), `draw.dg` / `draw.dg_w` in deploy.toml, `tests/test_gen_dg.py`. Distillation: no.
* **Time** - ~5 h of card, queued behind the baseline draw (`scratchpad/dg.sh`). It runs the gate, then deploy draws
  with the traj heads and the fwd heads, then CPU benches beside them.

## Why the theory should hold here, and where it may not

* DG's Theorem 1: d/(1-d) = p_data_t / p_model_t, so grad log p_data_t = s_model + grad logit d. On x_t = (1-t) x0 + t
  eps,
  v = -(x + t s)/(1-t), so a score correction c is a velocity correction of -t/(1-t) c. The same mapping is in Feng et
  al.
  2025 (arXiv 2502.02150), Remark A.2. t = 1 is skipped, because the factor is infinite there and both densities are the
  same Gaussian.
* **Which fakes.** The theorem's p_model_t is the forward-noised finished fakes (fwd). Our sampler projects x0 onto a
  grid and palette and runs CFG, so its own states (traj) need not share that marginal. The gate fits both kinds and
  scores fwd heads on traj, and the chain draws both.
* **Gradient quality.** Verine et al. (arXiv 2503.16117) show that an overfit discriminator's value can be right while
  its gradient is wrong. Here a ridge-penalised linear head sits on smooth trunk features (FGM, arXiv 2410.19310:
  shallow
  flow-model tokens discriminate best). Their gradient-matching term is the next lever if the plain head moves logits
  but
  not the critics.
* **Pooling.** Mean and std over tokens may miss local texture, which is the pixel critic's tell. If pix stays at 0.96
  while sig falls, add a local statistic.

## Pixel art: the projection stays, and what it leaves DG to do

* **The sampler projects x0 at every step** (`pad.gen.solver`): onto the k grid (avg_pool, then NEAREST up) from t = 1,
  and onto a nearest-colour palette from t_fit 0.5, which Lloyd steps move until t_freeze 0.1. DG changes v, so it
  changes x0 = x - t v by +w t^2/(1-t) grad logit, *before* the projection. Nothing about this fights the theorem. A
  real x0 is grid-exact with its budget of colours, so the projection's image contains the data's support, and the
  grid half is the orthogonal projection onto it: the gradient's within-cell part is the part the data cannot have.
* **What DG can still move.** The cut sets how much it can move at each stage, so the expected effect is stage by stage:
  * Above 0.5, everything the grid keeps: layout, shapes, colour fields (x0 factor 0.5-2+).
  * From 0.5 to 0.1, the colour choice and, through the Lloyd mean, the palette itself.
  * Below 0.1 the palette is frozen and the x0 factor is under 0.011. DG then acts only by flipping pixels that sit
    on a boundary between two palette colours.
  So pixel-level tells set late (dither texture, isolated pixels) are mostly out of its reach. A pix AUC that does not
  move while sig falls reads this way, before it reads as pooling.
* **So snapping stays.** A linear head on pooled tokens is a distribution-level push and cannot make a draw
  palette-exact. The colour count is the prompt's budget (`palette.budget`), not something any score correction can
  change. A no-projection arm would ask DG to do the snap's job and confound every number with the baseline's. When
  the LoRA learns the guided velocity later, the projection stays at deploy as it does now.
* **The gate compares like with like.** The reals are snapped to `ncol_cap` as the trainer's are, upscaled NEAREST
  to the display grid, and noised with iid Gaussian noise. The trajectory's x_t is alpha * (projected x0) + t * z for
  the initial z, so the noise is iid as well. Iris's tokens cannot separate on noise statistics, only on the image
  under the noise.
* **Calibration is the adaptation that was missing.** 128 rows in 10,240 features separate perfectly, so a raw head's
  logit is overconfident, and at t near 1 (factor t/(1-t) ~ 100) it is fitted noise. `probes/dg_noisy_gate.py` now
  Platt-scales each head on its out-of-fold scores, so its logit estimates the log density ratio as the theorem needs.
  It also zeroes any step whose out-of-fold AUC interval reaches 0.5.

## Results

**Baseline, 56h EMA at c3s6** (s128_full56_retr_c3s6): DINO C2ST 0.925 [0.891, 0.954], R@1 0.375 (cos 0.2932;
the 0.539 first quoted here was the reals' own line), held-out critics
sig 0.857 / pix 0.958 / full 0.955 / col 0.496.

**Gate** (`probes/dg_noisy_gate.py`, 128 training captions, 5-fold by image, `logs/pad-job-dg.log`). A linear head on
trunk features separates reals from the sampler at every one of the 24 guided steps, so no head was zeroed:

| t | real / traj | real / fwd | fwd head on traj |
|---|---|---|---|
| 0.989 | 0.832 [0.781, 0.878] | 0.613 [0.545, 0.682] | 0.451 [0.380, 0.522] |
| 0.894 | 0.910 [0.872, 0.944] | 0.860 [0.813, 0.903] | 0.763 [0.703, 0.817] |
| 0.692 | 0.939 [0.910, 0.964] | 0.903 [0.864, 0.937] | 0.851 [0.803, 0.895] |
| 0.500 | 0.963 [0.941, 0.979] | 0.926 [0.892, 0.952] | 0.879 [0.836, 0.915] |
| 0.143 | 0.950 [0.924, 0.973] | 0.947 [0.919, 0.970] | 0.882 [0.839, 0.920] |

The traj head at t 0.99 is 0.83, which the theorem's fwd construction cannot be (re-noised finished fakes are 0.61
there): it is reading the sampler's own off-manifold states, the layout gap `probes/dg_gate.py` could not see on
finished draws (0.63 at t 0.9). The fwd head scores the sampler's states at 0.76-0.88 from t 0.9 down, so what tells a
finished fake is already present mid-trajectory - the direction DG needs. Platt slopes 0.35-0.85 (traj) and
0.15-0.70 (fwd): both heads are shrunk most at high t, where t/(1-t) is largest.

**w = 1 does nothing.** The logit gain per step is about w dt t/(1-t) |g|^2 with |g|^2 ~ 0.2, under one logit over a
whole draw against a gap of ~8. The theorem's w = 1 assumes an optimal classifier; a linear head is far from one.

**Strength sweep, 16 prompts** (`scratchpad/dg56/sweep_critics.txt`; held-out critics, held>draws AUC):

| arm | sig | pix | full | images |
|---|---|---|---|---|
| none | 0.833 | 0.913 | 0.904 | |
| traj w4 | 0.731 | 0.965 | 0.913 | speckled |
| traj w16 | 0.584 | 0.958 | 0.831 | wrecked |
| traj w64 | 0.652 | 0.958 | 0.935 | wrecked |
| fwd w16 | 0.653 | 0.928 | 0.893 | coherent |

The traj head is beaten by noise texture: at large w its gradient is an adversarial example against a fixed linear
map, off the states it was fitted on. **The SigLIP critic is fooled by the wrecked images too** (traj w16 0.584), so
no arm is judged on SigLIP or the DG head alone.

**fwd w16 on the 128-prompt bench** (s128_full56_dg_fwd_w16): DINO 0.934 [0.903, 0.963] (baseline 0.925), sig 0.720
(0.857), pix 0.951 (0.958), full 0.940 (0.955), R@1 0.250 (0.375), cos 0.2741, paired cos -0.0191
[-0.0245, -0.0138] against the baseline. Per draw (`critic_scores.npz`, now written by `probes/critic_heldout.py`)
the SigLIP critic's logit rose on 88% of prompts (+0.14) and the pixel critic's fell on 55% (-0.17). Looked at
(real | base | fwd16 for the largest SigLIP gains), the gain is the prompt being dropped: a skeleton on a whale, a
horned warrior, a house at night and a cave pool all became generic game-screen layouts - letterbox bands, platform
strips, hard black fields. The head is caption-agnostic, so its gradient points at the reals' commonest look, which
the SigLIP critic also scores as real. Verdict: DG at this head does not pass - SigLIP fell by buying prompt loss,
DINO and pix did not move.

**Next: round 1 with matching-aware negatives.** Reals under the next caption join the fwd head's fakes (Reed et al.
2016, arXiv 1605.05396), so p(real | x, c) has to read the caption; the fakes are the union of round 0's and the
fwd16-guided round 1's draws (`scratchpad/dg56r1`). The report adds the head's real/mismatched AUC.

**Round 1 (GAN-CLS negatives, fakes = round 0 + fwd16 draws, `scratchpad/dg56r1`).** The fwd head now reads the
caption - real/mismatched AUC 0.53-0.83 from t 0.98 down (0.44 at t 0.99) - and pays for it in separation: real/fwd+mis
0.48-0.79 against round 0's 0.86-0.93, and it no longer separates the guided round-0 draws (0.44-0.56 on traj). Platt
slopes fell to 0.00-0.29, so the same w pushes several times less hard.

**fwd w16 under the round-1 head** (s128_full56_dgr1_fwd_w16): DINO 0.899 [0.860, 0.935] (baseline 0.925), sig 0.843
(0.857), pix 0.962 (0.958), full 0.951 (0.955), R@1 0.352 (0.375), cos 0.2933 (0.2932). A null on every critic; the
draws are near-copies of the baseline's and keep their prompt content (house, horned warrior, cave pool, skeleton
island), which fwd16 had swapped for generic game screens.

**Verdict on this entry's route.** Three heads, five strengths: the pixel critic sits at 0.95-0.97 in every arm. A
linear
head on pooled features either buys SigLIP by dropping the prompt (caption-agnostic) or is too weak to move anything
(caption-aware). What the pixel critic reads is local, and a pooled head's gradient cannot aim at it; the next step is
to look at where the pixel critic fires before choosing patch-level guidance, a finish fix, or a structural renderer.

**What the pixel critic reads: mostly our own finish** (2026-11-07, `probes/finish_tell_*.py`, 56h critic, 128 bench).
Its sliding-crop heatmap is near-uniform per image - no edge, face or dither lights up alone (`finish_tell_pixheat`).
Draws use 0.71 of their palette per 64 px crop against the reals' 0.40, but cutting that does not move it: stray pixels
cleaned 0.951, regional palettes down to 12 and 9 colours/crop (reals 13.7) 0.949 and 0.945. Draws make fewer 1 px runs
(0.494 of runs against 0.604). Then the finish itself (Potts, chroma 0.8, twins), scored both ways:

| critic AUC held>X | finished draws | held reals, finished | draws, unfinished (`raw_pal`) |
|---|---|---|---|
| pix  | 0.958 | 0.801 | 0.317 |
| full | 0.955 | 0.808 | 0.351 |
| sig  | 0.857 | 0.591 | 0.704 |

The finish changes 90% of a real's pixels and the critics catch it on reals at 0.80; it also takes reals' 1 px runs from
0.604 to 0.549, half the draws' deficit. The critics trained only on finished fakes, so the unfinished draws' 0.32 is
their blind spot, not a pass. **DUO's live critics were largely a detector of a step the generator cannot undo**, which
fits their freezing above 0.8 and every guidance arm failing to move pix. The fair judge disagrees on scale, though:
DINO C2ST unfinished 0.913 [0.876, 0.944] against finished 0.925, R@1 0.398 against 0.375 - the composition-level gap
is the generator's, and the finish neither makes nor hides it.

Next: critics retrained on unfinished fakes (and finished reals as a control), scoring both arms; the guidance-as-tell
sweep (the chroma 0.8 exists because CFG 3 oversaturates).

### A fresh critic does not lean on the finish (2026-11-07)

`probes/bench.py` (fresh 5-seed pixel_ens CNN) on the 56h fullonly draws, finished against their own raw_pal:

| | pixel | siglip | kid | named | R@1 |
|---|---|---|---|---|---|
| finished c3s6 | 0.651 | 0.636 | 0.012 | 0.804 | 0.875 |
| raw (no finish) | 0.588 | 0.704 | 0.015 | 0.896 | 0.883 |

`--diff` raw - finished: pixel_ens +0.035 [-0.051, +0.125], siglip **+0.068 [+0.048, +0.091]**, kid +0.005
[+0.003, +0.007], named +0.093 [+0.042, +0.145]. The live critics' 0.96 was their memory of our finish; a critic trained
fresh finds no pixel difference inside +-0.1 (a fifth of the 0.5-chance-to-1.0 scale) and the finish is worth 0.07 of
SigLIP. So dropping the finish is not the fix, and the two 3 h DUO arms that trained without it (scratchpad/nofin.sh)
were
held: the pull under them is todo/180's surrogate, which could not lower a frozen critic. Guidance distillation
(pad/gen/distill.py, scratchpad/distill.sh) replaces the arm that was to "learn not to need guidance".

### Guidance is monotone up to deploy's 3 / 6 (2026-11-07)

The 56h fullonly LoRA, the same 128 prompt x seed jobs, fresh critics (`probes/bench.py`; DINO C2ST; prompt R@1 among
128):

| cfg / style | pixel | siglip | kid | recall | named | DINO | R@1 |
|---|---|---|---|---|---|---|---|
| 3 / 6 (deploy) | 0.651 | 0.636 | 0.012 | 0.681 | 0.875 | 0.925 | 0.375 |
| 2 / 3 | 0.750 | 0.769 | 0.018 | 0.605 | 0.852 | 0.931 | 0.406 |
| 1.5 / 1.5 | 0.840 | 0.888 | 0.037 | 0.483 | 0.789 | 0.967 | 0.336 |
| 1 / 1, unfinished | 0.886 | 0.957 | 0.076 | 0.328 | 0.672 | 0.988 | 0.281 |
| 4 / 8 | 0.715 | 0.750 | 0.020 | 0.665 | 0.867 | 0.946 | 0.367 |

(the first five columns are bench.py's, `named` its own prompt-match rate; DINO and R@1 are dino_c2st and prompt_clip,
all on finished draws.) `--diff` against 3/6: 2/3 is pixel_ens +0.129 [+0.072, +0.190] and siglip +0.133 [+0.073,
+0.190] worse; 1.5/1.5 +0.205 and +0.252. Every realism axis is worse at every lower guidance, recall included, so
guidance is not trading diversity for fidelity here: an unguided Iris LoRA draws mush. Prompt following is the one
exception at 2/3 - bench's R@1 -0.023 [-0.086, +0.047], prompt_clip 0.406 against 0.375 - and falls only below it. The
distilled student
(scratchpad/distill.sh) is therefore aimed at 3/6. Above it the curve has turned: 4/8 (scratchpad/cfghi.sh) is worse
than
3/6 on every axis, so 3/6 is a peak from both sides. 3/9 is docs/generation/rereading-the-last-results.md's row.
