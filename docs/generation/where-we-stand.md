# Where the generator stands: what was tried, what is missing, why, and the way on (2026-10-23)

The goal is a generator whose scenes neither critic can tell from the dataset (pixel CNN and SigLIP
C2ST at the real-vs-real floor), on the exact grid and palette, dithered when asked, crisp unless asked
otherwise, and following its prompt. This page reads every run so far against that bar. The recipe is
[current-recipe.md](current-recipe.md), the small model is [student-architecture.md](student-architecture.md),
and the new measurements here are § 14ke.

## The bar, and the distance to it

The ceiling row is new. It is scene128's own reals pushed through the fakes' path (`scratchpad/pathctl_scene128`,
scored by `probes/bench.py` as if they were a sample), so each column has a number a perfect generator would get.

| scene128 | pixel | SigLIP | named | recall | precision | R@1 | dither |
|---|---|---|---|---|---|---|---|
| **ceiling** (reals as a sample; C2ST floor at n = 256) | 0.430 | 0.475 | - | 0.816 | 0.844 | 0.906 | 1.000 |
| Iris + scene LoRA `tmu1`, deploy sampler | 0.690 | **0.923** | 0.893 | 0.612 | 0.773 | 0.883 | 0.286 |
| same, SHIFT 6 | 0.684 | 0.924 | 0.899 | 0.585 | 0.766 | 0.914 | 0.233 |
| same, CFG 3 / style 3 | 0.742 | 0.926 | 0.907 | 0.577 | 0.773 | 0.914 | 0.306 |
| tmu1 + 1 h of the rollout step-size loss (`STEP`, § 14kf) | **0.637** | **0.900** | **0.847** | **0.632** | **0.812** | **0.906** | 0.148 |
| tmu1 + 2 h of `STEP` (plateau) | 0.673 | 0.904 | 0.866 | 0.612 | 0.820 | 0.875 | 0.377 |
| **tmu1 + 1 h DDO** (§ 14kh) | **0.609** | **0.882** | 0.849 | **0.674** | **0.844** | **0.922** | 0.257 |
| student C, 1 h, no KD (`all_kd`) | 0.806 | 1.000 | 1.000 | 0.004 | - | 0.039 | - |
| student C, 1 h, Iris KD (`all_kd2`) | 0.774 | 1.000 | 1.000 | 0.000 | 0.117 | 0.031 | -0.027 |

On sprites (drawn128) W reads pixel 0.579, SigLIP 0.813, named 0.777, recall 0.701 and R@1 0.938.

**Already at the bar.** The grid is exact, from native-grid training and x K NEAREST. The palette is exact
at the requested count, from the fit and the snap. Edges are crisp, from Potts. And prompts are followed:
R@1 0.88-0.91 against the reals' own 0.906. The reals' R@1 had not been measured before, and it shows that
prompt following is done on scenes.

**Not at the bar.** In order of distance:
- SigLIP: 0.92 against 0.475. This is the main gap.
- Dither: 0.29 against 1.0.
- Recall: 0.61 against 0.82.
- Pixel: 0.69 against 0.43.
- Named statistics: 0.89.

## What was tried

| | intervention | moved | did not move |
|---|---|---|---|
| sprites | caption MSE LoRA (stage 1) | grid, palette, prompt | detail, SigLIP |
| sprites | per-window edge-map loss on x0 (stage 2, § 14jx) | pixel 0.63 -> 0.51, SigLIP 0.84 -> 0.69 at 64 matched | - |
| sprites | DDO round (stage 3) | SigLIP, named | more rounds |
| sprites | ADT on DINO; a critic on Iris tokens; frozen DINO / CLIP rewards; guidance interval; autoguidance; epsilon scaling | nothing | all |
| sprites | LoRA scale x1.3 / x1.6 | speckle (worse) | detail |
| sprites | best of 4 seeds by SigLIP itself | 0.813 -> 0.754 | the gap is in every seed |
| both | Potts, chroma x0.8, palette twin merge | softness, saturation, named | pixel, recall |
| scenes | K 2 over K 1 | every column | - |
| scenes | 1 h at K 2 | pixel 0.91 -> 0.71 (the grid) | SigLIP 0.93 -> 0.95, recall, Lrange |
| scenes | 4 h at K 2 | small-scene Lrange | big-scene Lrange, speckle (worse), SigLIP 0.94 |
| scenes | `T_MU 1` (high-t training) | recall 0.56 -> 0.61, colours, hf | SigLIP, pixel, big-scene Lrange |
| scenes | edge term off (MSE only) | a quarter of the excess edges | isolated pixels, critics |
| scenes | SHIFT 6; CFG 3/3 | R@1 +0.03 | SigLIP, pixel, recall |
| student | C from scratch, 1 h on all data | the grid, a palette (with the finish) | content: SigLIP 1.0, recall 0.004 |

On scenes, SigLIP has sat at 0.92-0.95 through every change to the training and the sampler, and the
untrained W was already at 0.927. Nothing tried on scenes has acted on the main gap.

## What the scene critic reads (§ 14ke)

The flat line looked like a measurement fault, so that came first. **It is not.** bench's reals are `emb_image`
rows written by the pipeline. Its fakes are fresh CPU embeds of composited PNGs. The same 128 reals embedded the
fakes' way land at cos 0.996 (median) to their stored vectors. The path shifts the mean vector by 0.020,
against tmu1's 0.167 (12%), and nearly orthogonally to it (cos 0.10).

**On scenes, the gap is not the quality axis alone, which is unlike sprites.** The owner's taste model,
refitted as a ridge on SigLIP vectors, does score scene fakes lower: 3.54 against 3.82, and AUC 0.726 on its
own. But projecting that axis out moves the critic only from 0.923 to 0.910. On sprites the same projection
took it from 0.838 to 0.474 (§ 14jx). The critic needs 8-16 principal directions: 0.856 on 8, 0.892 on 16,
0.912 on 64.

**What those directions are, read from SigLIP's text tower** (each phrase's text vector used as a scorer;
AUC > 0.5 means the fakes match it more):
- Fakes match these more: "noisy image" 0.729, "grainy texture" 0.698, "speckled noise" 0.690,
  "low contrast" 0.672, "blurry image" 0.667, "photograph" 0.666, "3d render" 0.638.
- Fakes match these less: "anime style" 0.367, "flat vector illustration" 0.375, "professional artwork" 0.386,
  "detailed pixel art" 0.390, "lots of small details" 0.392.
- Neither: "pixel art" 0.466, "dithering" 0.584.

This is the named stats' story in SigLIP's own words:
- **speckle**: isolated pixels 2x the reals', runs 3.5-4.5 px against 5.3-8.5;
- **low contrast**: big-scene lightness range 0.59 against 0.81.

It is the opposite of the sprite failure. Sprites read as too clean and flat ("flat vector illustration" was
their surest fake). Scenes read as noisy and washed out.

## Why

**The fakes draw grain where the reals draw clusters.** Neighbour colour steps by size in Oklab, as the share
of all neighbour pairs (128 samples each):

| step | 0.06-0.1 | 0.1-0.15 | 0.15-0.25 | 0.25-0.4 | > 0.4 | median lightness step at an edge |
|---|---|---|---|---|---|---|
| tmu1 | **0.138** | 0.048 | 0.038 | 0.025 | **0.009** | 0.120 |
| reals | 0.035 | 0.035 | 0.035 | 0.027 | 0.032 | 0.194 |

The reals spread their steps evenly over sizes. They put a third of them past 0.4, the outlines and the
contrast, and fill between with flat clusters. The fakes have 4x the reals' small steps and under a third of their big
ones. That is "noisy" and "low contrast" at once: smooth shading quantised into adjacent shades, with grain
where the bands meet. It is Iris's low-level prior, a smoothly rendered illustration, put through a palette
snap. This is the domain gap the owner named when Iris was chosen as the teacher.

**It is in the drawing, not in the colours, so no post-process reaches it.** Arms run on tmu1's own samples
(`probes/scene_post.py`, which also prints the step table):

| arm | pixel | SigLIP | named | recall | isolated | runs (px) | Lrange |
|---|---|---|---|---|---|---|---|
| deploy (Potts 0.006) | 0.690 | 0.923 | 0.893 | 0.612 | 0.065 | 3.55 | 0.66 |
| Potts 0.012 | 0.692 | 0.930 | 0.897 | 0.562 | 0.047 | 3.72 | 0.66 |
| Potts 0.024 | 0.700 | 0.935 | 0.919 | 0.557 | 0.035 | 3.96 | 0.66 |
| Potts 0.048 | 0.699 | 0.939 | 0.935 | 0.539 | 0.023 | 4.20 | 0.66 |
| lightness x1.2 | 0.712 | 0.924 | 0.861 | 0.603 | 0.065 | 3.58 | 0.77 |
| Potts 0.024 + lightness x1.2 | 0.683 | 0.937 | 0.891 | 0.540 | | | |
| shades within 0.08 merged | 0.675 | 0.919 | 0.901 | 0.576 | | | |
| shades within 0.12 merged | 0.690 | 0.929 | 0.916 | 0.540 | | | |
| shades within 0.16 merged | 0.646 | 0.939 | 0.937 | 0.526 | | | |
| reals | | | | | 0.031 | 5.32 | 0.79 |

Potts 0.024 takes isolated pixels to the reals' level, the stretch takes Lrange there, and the merge spaces
the palette the way an artist's ramp is spaced. SigLIP moves with none of them (0.919-0.939). Each statistic can be
forced to match, and the critic still sees the same drawing. Speckle
is a symptom of where the grain sits, not the thing read. The speckle also grew with training (isolated pixels
0.106 -> 0.154 mid-size from 1 h to 4 h): the MSE target is the conditional mean, and where an edge's position
is uncertain the mean is a ramp, which the snap turns into grain.

**And the loss that was meant to fix it cannot see it.** tmu1 already trains with the per-window edge-map
term (`DETAIL=map EDGE=0.5`), and edges stayed at 2x. That term grades the x0 predicted from a noised *real*
below t 0.5, and there the network is already right (the sprites' x0 edge gap closed to -0.0009 by t 0.02,
§ 14jx). The grain appears along the model's own sampling trajectory, which no term in stage 1 or 2 ever
sees. DDO is the one coded loss that grades the model's own samples.

**The low contrast is Iris's prior at big canvases, and a rank-64 LoRA at under one epoch does not move it.**
The untrained W is already flat on big scenes, and training adds only ~0.02. `T_MU 1` put a quarter of the steps
into a big scene's layout window and the big bin still did not move (0.581 / 0.590 / 0.589 at 1 h / 4 h / `T_MU 1`).
SHIFT 6 did not move it either. Global tone is decided at high t, and that is the part of the model a LoRA
reaches least.

**Recall and dither are guidance.** CFG 3 and style 6 pull each sample toward its caption's typical drawing.
CFG 2 drew the reals' dither raw (TODO 169), but lower guidance cost detail on sprites. A model that needs less
guidance is the real fix, and it waits on the two above.

**The student is short on data, not on design.** One hour of a 94M model from scratch on 77k images draws the
grid and no content. That was the expected baseline. Two things follow for the plan:
- **KD alone cannot take the student past Iris on SigLIP.** KD's weight is largest at high t, where it hands
  the student exactly the layout and tone prior that the critic flags.
- **The way past is the real corpus plus an adversarial term on real data.** The corpus is 1.1M decoded rows.
  The adversarial term is DMD2's GAN, which its paper credits with letting the student beat the teacher.

## The way on, best value per hour first

1. ~~Scene-strength post-process~~: closed, see the arms above.
2. **DDO at K 2 on tmu1 - done, and it is the first scene arm under the 0.89 yardstick** (§ 14kh). One hour
   from tmu1: SigLIP 0.882 [0.839, 0.922], pixel 0.609, recall 0.674, precision 0.844, R@1 0.922, with dither
   kept. **Round 2** (reference and 1,024 fakes moved to r1) came out worse on every column inside the
   intervals (SigLIP 0.902, pixel 0.637, dither 0.121): the fake term saturates, as it did on sprites, so
   self-play is closed and r1 is the scene LoRA. Two sampler-side sweeps on r1 follow: deploy guidance
   (`chain_cfg.sh`, CFG/STYLE_CFG 1.5/3, 2/4, 4.5/9 against 3/6, since DDO trains the guidance-free model) and
   an unpaired SDEdit sweep (`chain_sded.sh`, t0 0.3-0.9 from a training real), which says which half of the
   trajectory the   remaining gap is laid down in.
3. **A step-size loss on the model's own rollout - done, and it is the first scene term that moved
   SigLIP** (§ 14kf). `STEP=0.5` matches global shares of Oklab neighbour steps on ADT's rollout against the
   real's (global, because a rollout from near t = 1 does not keep the real's layout). One hour: SigLIP 0.900,
   pixel 0.637, recall 0.632, R@1 0.906, the > 0.4 step share 0.009 -> 0.024. The 2 h continuation
   plateaued (SigLIP 0.904, pixel 0.673, inside the first hour's intervals), so `s1h.pt` is the model to
   build on.
4. ~~More data with a quality token~~: the arithmetic rules it out. The 128-512 px set at pref >= 4 is 51,058
   scenes; >= 3.5 is 101,791 (21 GB of pixels, past the job's 48 GB with the rest). An hour at batch 1 sees
   1,700 (`STEP`) to 7,000 (MSE) images, so no scene run has finished one epoch of what it has, and doubling it
   changes nothing a run sees. And the token adds nothing without the lower rows, since every row is >= 4. After
   `STEP` the pref axis alone separates at 0.602 (printed 0.398), against tmu1's 0.726.
5. **Capacity at high t** (rank 256, a separate high-t LoRA, or the final blocks unfrozen; TODO 164). This is
   for contrast, if items 2 and 3 leave the big scenes flat.
6. **Student.** kd2 (Iris KD on 24k cached draws) left every column where the no-KD hour had it
   (student-architecture.md), so the corpus pretrain is next, with REPA to DINOv3-B (§ 14kd). Then DMD2 with a pixel and
   a SigLIP discriminator on our reals. The
   student's bar stays Iris tmu1's row above.
