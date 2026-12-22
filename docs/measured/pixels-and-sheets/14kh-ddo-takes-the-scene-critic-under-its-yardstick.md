# § 14kh. One hour of DDO takes the scene critic under its yardstick (2026-10-24)

Run: `probes/iris_caption.py` with `DDO=scratchpad/ddo_scene` (512 training scene captions over 65 sizes, scene128
held out, sampled guidance-free from tmu1 with the `snap` arm), `DDO_TAU 1e-3`, `DDO_ALPHA 4`, EMA 0.999, `T_MU 1`,
3600 s at K 2, warm from `scratchpad/iris_scene_k2_tmu1/last.pt`, which is also the frozen reference. It was
host-OOM-killed at 2,226 s (`chain_scene8.sh`, 50 GB anon against the scope's 48 GB) and resumed from its 1,800 s
`last.pt` with `MALLOC_ARENA_MAX=2` (`chain_scene8b.sh`). The resume held 35 GB anon flat to the end. The kill was at
step 2,048, `CHUNK`'s boundary, which round 2 hit too (step 2,017, 2,588 s): there the trainer parks the 3B model on the
host and encodes the next 4,096 captions while the last chunk's text states were still referenced. `iris_caption` now
drops them first (8b3c6f0). Scored by
the deploy sampler on `scratchpad/scene128` (`scratchpad/iris_palsample/s128_k2_ddo`). The critic was read with
`probes/scene_critic.py` and the step and worm shares with `probes/scene_post.steps` and `probes/unworm.shares`
(medians).

| scene128, deploy | pixel | SigLIP | named | recall | precision | R@1 | dither |
|---|---|---|---|---|---|---|---|
| ceiling (§ 14ke) | 0.430 | 0.475 | - | 0.816 | 0.844 | 0.906 | 1.000 |
| tmu1 | 0.690 | 0.923 [0.891, 0.950] | 0.893 | 0.612 | 0.773 | 0.883 | 0.286 |
| tmu1 + 1 h STEP (§ 14kf) | 0.637 | 0.900 [0.860, 0.936] | 0.847 | 0.632 | 0.812 | 0.906 | 0.148 |
| **tmu1 + 1 h DDO** | **0.609** [0.537, 0.675] | **0.882** [0.839, 0.922] | 0.849 | **0.674** | **0.844** | **0.922** | 0.257 |

| medians | 0.06-0.1 | 0.1-0.15 | 0.15-0.25 | 0.25-0.4 | > 0.4 | isolated | 3-colour transitions | colours |
|---|---|---|---|---|---|---|---|---|
| reals | 0.023 | 0.023 | 0.025 | 0.017 | 0.016 | 0.031 | 0.073 | 34.5 |
| tmu1 | 0.140 | 0.029 | 0.019 | 0.009 | 0.002 | 0.066 | 0.168 | 45 |
| STEP | 0.107 | 0.024 | 0.021 | 0.016 | 0.009 | 0.057 | 0.137 | 48.5 |
| DDO | 0.114 | 0.029 | 0.019 | 0.010 | 0.007 | 0.050 | 0.126 | 46.5 |

Critic read: the mean SigLIP shift from the reals is 0.128 (tmu1 0.167, STEP 0.136). The pref axis alone separates
at 0.625 (tmu1 0.726, STEP 0.602), and projecting it out leaves the critic at 0.867. The phrases the fakes match
more are still "noisy image" 0.646, "3d render" 0.634, "blurry image" 0.626 and "photograph" 0.621. The ones they
match less are "lots of small details" (0.389) and "detailed pixel art" (0.399). Held-out flow loss is unmoved
(t 0.5: 0.0403 against tmu1's 0.0411).

**Reading.** This is the first scene arm whose SigLIP point estimate is under the 0.89 yardstick. It is also
the best of every arm on pixel, recall, precision and R@1, which matches the reals' ceiling of 0.844 on
precision and passes it on R@1. Its interval still overlaps tmu1's. It keeps dither, which STEP cost, and it
moves the step table less than STEP did while moving the critic more. So the step shares are part of what the
critic reads, not all of it. DDO grades the model's own guidance-free samples against reals, which is where
§ 14ke put the gap.

d_fake ran -4 to -25 through the hour on 512 fixed fakes, against d_real's -2 to +2. That is past-ddo.md's
memorising sign. Round 2 (`chain_ddo2.sh`) therefore moves both the reference and the fakes to this model, as the
paper's self-play rounds do, and draws 1,024 fakes.

**Round 2 bought nothing, as on sprites, and closes DDO self-play for scenes.** `chain_ddo2.sh` (resumed as
`chain-ddo2b` after the OOM): WARM and reference = r1, 1,024 r1 fakes (SEEDS 2, `snap`, CFG 1), 3600 s.

| scene128, deploy | pixel | SigLIP | named | R@1 | dither |
|---|---|---|---|---|---|
| r1 | 0.609 [0.537, 0.675] | 0.882 [0.839, 0.922] | 0.849 | 0.922 | 0.257 |
| r2 | 0.637 [0.568, 0.704] | 0.902 [0.863, 0.937] | 0.880 | 0.906 | 0.121 |

Every column moved the wrong way, each inside its interval, and dither halved. d_fake was fresh-reference at the
start of the round and still ran to a median -7.6 (p10 -16.0) against r1's -6.0 (p10 -19.5), with d_real at
-1.6. That is past-ddo.md's sprite round 2 again: the fake term saturates because the fakes are separable, so
after a few hundred steps the round is MSE on reals tethered to r1. **The scene LoRA stays r1.**

