# § 14kf. A step-size loss on the sampler's own rollout moves every scene column the right way, in one hour (2026-10-24)

Run: `probes/iris_caption.py` with `STEP=0.5 ADT_K=1`, warm from `scratchpad/iris_scene_k2_tmu1/last.pt`, `T_MU 1`,
EMA 0.999, 3600 s at K 2 on the 128-512 px scenes (scene128 held out). Scored by the deploy sampler on
`scratchpad/scene128` (`scratchpad/iris_palsample/s128_k2_step`). Step table from `probes/scene_post.steps`,
critic read from `probes/scene_critic.py`, both on the `pal` arm.

**Why it was asked.** § 14ke found the scene critic reading grain: tmu1's fakes have 4x the reals' small Oklab
steps between neighbours and 1/3.5 of their big ones, and no post-process moved SigLIP. The edge term grades the
x0 predicted from a teacher-forced x_t, which the sampler never visits. So the term here grades the end of ADT's
rollout from a noised real (start t >= 0.3 on the 20-step shift-4 grid, one random step keeping its gradient):
the share of 4-neighbour steps over 0.06 / 0.1 / 0.15 / 0.25 / 0.4 in Oklab, at the native scale and 2x, against
the same real's, at 0.5 x MSE's gradient norm on the LoRA.

| scene128, deploy | pixel | SigLIP | named | recall | precision | R@1 | dither |
|---|---|---|---|---|---|---|---|
| ceiling (§ 14ke) | 0.430 | 0.475 | - | 0.816 | 0.844 | 0.906 | 1.000 |
| tmu1 | 0.690 | 0.923 [0.891, 0.950] | 0.893 | 0.612 | 0.773 | 0.883 | 0.286 |
| tmu1 + 1 h STEP | **0.637** [0.568, 0.708] | **0.900** [0.860, 0.936] | **0.847** | **0.632** | **0.812** | **0.906** | 0.148 |
| tmu1 + 2 h STEP | 0.673 | 0.904 | 0.866 | 0.612 | 0.820 | 0.875 | 0.377 |

| neighbour step shares | 0.06-0.1 | 0.1-0.15 | 0.15-0.25 | 0.25-0.4 | > 0.4 | median dL |
|---|---|---|---|---|---|---|
| reals | 0.035 | 0.035 | 0.035 | 0.027 | 0.032 | 0.194 |
| tmu1 | 0.138 | 0.048 | 0.038 | 0.025 | 0.009 | 0.120 |
| tmu1 + STEP | 0.114 | 0.039 | 0.034 | 0.029 | 0.024 | 0.152 |

The critic's phrases moved with it: "noisy image" 0.729 -> 0.657 and "low contrast" 0.672 -> 0.623, and
"grainy", "speckled" and "blurry" left the top of the list. The fakes' mean SigLIP shift from the reals went
0.167 -> 0.136. The critic on the top 16 PCs went 0.856 -> 0.840.

**What it does and does not say.** No single column's interval clears tmu1's on its own at n = 128. Every column
but dither moved the same way, though, along with the step table and the critic's own phrases, and none of the
14 sampler and post-process arms before it moved SigLIP at all. The big-step share went 0.009 -> 0.024 of the
reals' 0.032. The small-step excess fell by a quarter. The held-out flow loss did not move (t 0.5: 0.0411 ->
0.0409), so this costs nothing on the denoising objective. Dither's correlation fell 0.286 -> 0.148. The term
counts a checker's steps as small grain, so this needs watching. The run took 1,703 steps (2.1 s a step, four
times MSE's) with no OOM. The yardstick stays SigLIP under 0.89.

**The second hour plateaued** (`chain_scene10.sh`, resumed from the 1 h `last.pt`, `s128_k2_step2h`). SigLIP
0.900 -> 0.904 and pixel 0.637 -> 0.673 are inside the first hour's intervals, and recall and R@1 gave back
what they gained. Dither came back to 0.377. So the term bought its move in the first hour and stops there.
The scene model to build on is the 1 h EMA, `scratchpad/iris_scene_k2_step/s1h.pt`.
