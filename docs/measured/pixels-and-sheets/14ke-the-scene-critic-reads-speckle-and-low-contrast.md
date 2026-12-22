# § 14ke. The scene SigLIP critic is not an embedding-path artifact and not the pref axis: it reads speckle and low contrast, over 8-16 directions (2026-10-23)

Probe: `probes/scene_critic.py` on `scratchpad/iris_palsample/s128_k2_tmu1` (arm `pal`, deploy sampler),
`BENCH=scratchpad/scene128`, CPU. The ceiling row comes from `probes/bench.py` on `scratchpad/pathctl_scene128`.
That is the bench's own 128 reals (data.pkl, composited RGB) saved and scored as if they were a sample.

**Why it was asked.** Every scene intervention left the SigLIP critic at 0.92-0.95: `T_MU 1`, the edge term
off, 4 h, SHIFT 6 and CFG 3/3. The untrained W already read 0.927. The bench takes its reals' vectors from
`emb_image`, written by the pipeline from the files with `convert("RGB")`. Its fakes are fresh embeds of saved
PNGs. A path difference would give exactly that flat line.

**The path is cleared.** The reals re-embedded the fakes' way have cos p50 0.9959 to their own stored vectors
(min 0.901). The path shifts the mean vector by 0.020, against tmu1's 0.167 (12%), at cos 0.10 to it.
Scored as a sample, they put the critic at 0.092 [0.059, 0.129]. That is below 0.5 because each "fake" has
its twin among the reals and cross-validation inverts on twins. So a path offset large enough for the probe
to use is not there. The same run gives the bench's ceilings:

| reals as a sample | pixel | SigLIP | recall | precision | R@1 |
|---|---|---|---|---|---|
| scene128 | 0.406 | 0.092 | 0.816 | 0.844 | 0.906 |
| drawn128 | 0.334 | 0.093 | 0.837 | 0.836 | 0.867 |

So R@1 0.883-0.914 on scenes is at the reals' own level. The recall a perfect sample reaches is 0.82, not 1.

**The pref axis is a part, not the whole.** A ridge from SigLIP vectors to the 8,484 owner pref cards
(`pref.data`, inverse-frequency weights) scores the fakes at p50 3.54 against the reals' 3.82. On its own it
separates them at AUC 0.726 (printed 0.274 with the sign of fakes-higher). Projecting it out of both sides
takes the critic from 0.923 to 0.910. On sprites the same projection took it to chance (0.838 -> 0.474, § 14jx).

**It needs 8-16 directions.** The critic restricted to the top k principal components of the pooled vectors:

| k | 1 | 2 | 4 | 8 | 16 | 32 | 64 | all |
|---|---|---|---|---|---|---|---|---|
| AUC | 0.423 | 0.740 | 0.766 | 0.856 | 0.892 | 0.906 | 0.912 | 0.923 |

**What it reads, in SigLIP's own words.** Each of 41 phrases, through SigLIP2's text tower, is used as a
scorer on the unit image vectors. AUC > 0.5 means the fakes match the phrase more.

| fakes more | AUC | fakes less | AUC |
|---|---|---|---|
| noisy image | 0.729 | anime style | 0.367 |
| grainy texture | 0.698 | flat vector illustration | 0.375 |
| speckled noise | 0.690 | professional artwork | 0.386 |
| low contrast | 0.672 | bright colorful scene | 0.389 |
| blurry image | 0.667 | detailed pixel art | 0.390 |
| photograph | 0.666 | lots of small details | 0.392 |
| 3d render | 0.638 | no outlines | 0.413 |

"pixel art" reads 0.466 and "dithering" 0.584. The two ends match the named statistics measured on the same
samples (current-recipe.md):
- speckle: isolated pixels 0.090 against 0.031-0.038, runs 3.5-4.5 px against 5.3-8.5;
- low contrast: big-scene lightness range 0.589 against 0.809.

The direction is the opposite of the sprites'. There, "flat vector illustration" was the surest fake.

**What "noisy and low contrast" is in pixels, and that no post-process reaches it** (`probes/scene_post.py`).
Neighbour Oklab steps by size, as the share of all 4-neighbour pairs:

| step | 0.06-0.1 | 0.1-0.15 | 0.15-0.25 | 0.25-0.4 | > 0.4 | median lightness step at an edge |
|---|---|---|---|---|---|---|
| tmu1 | 0.138 | 0.048 | 0.038 | 0.025 | 0.009 | 0.120 |
| reals | 0.035 | 0.035 | 0.035 | 0.027 | 0.032 | 0.194 |

The fakes have 4x the reals' small steps and under a third of their big ones. Forcing one statistic at a time
to the reals' level leaves SigLIP where it was:
- Potts 0.012 / 0.024 / 0.048 (isolated pixels 0.047 / 0.035 / 0.023 against the reals' 0.031) reads 0.930 / 0.935 /
  0.939;
- a lightness stretch x1.2 (Lrange 0.77 against 0.79) reads 0.924;
- merging shades within 0.08 / 0.12 / 0.16 Oklab reads 0.919 / 0.929 / 0.939.

The pixel critic moves inside its interval, 0.646-0.712 against 0.690. The critic reads where the drawing puts its
steps, not the colour values.
