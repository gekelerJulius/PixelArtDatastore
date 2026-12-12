# Student DUO: Iris's working adversarial recipe on the 97M student

2026-11-01. The target is Iris DUO hour 18 (`scratchpad/iris_scene_k2_duo/h18_last.pt`,
benched `s128_duo_18h_twin3`: pixel_ens 0.695, siglip 0.607, kid 0.009, named
0.726, recall 0.733, R@1 0.898 on scene128). Iris was stopped there. The question is how
small, how few steps and how many generator updates can still reach it.

The first run errs on the side of fast. Any part that fails is then ablated
back towards Iris's choice, one at a time.

## What differs from Iris DUO, and the ablation each implies

| | Iris DUO h18 | Student DUO (moonshot) | Ablation if it fails |
|---|---|---|---|
| Trained weights | LoRA on 3B (106M), int8 base | full 97M student (w3, step 416,954) | none: this is the point |
| Optimiser, LR | AdamW 1e-4 | Muon 1e-4 + flow loss on the reals | LR 3e-5 |
| Rollout | DPM++ 25 steps from noise | guided Euler, `DUO_STEPS=8` from noise | 16, 25 |
| Grad through rollout | 2 kept steps | 1 kept step (`unroll`) | 2 |
| Guidance | CFG 3 + style 6 | CFG 3 (`ADV_CFG`) | none: the student has no style branch |
| Palette | in-solver `pal` | k-means snap to `ps.budget(caption)` after the draw | none: the deploy finish follows either way |
| Finish | Potts, chroma, twins, straight-through | same, straight-through | n/a |
| Fakes per G step | 1 | up to 4 (`DUO_TOKENS`) | 1 |
| G cadence | every 2nd step | every step | every 2nd |
| Critics | SigLIP2 heads (8, 16, 24) + resnet18 Up4 pixel, R1 0.1 | same modules and LRs | n/a |
| Controller | DUO_ACC (0.6, 0.8), replay 512, adaptive weight | same | n/a |
| Critic reals | random train rows | replay of the batch's own reals, snapped to 64 colours | n/a |
| Extra terms | W_TXT 0.3, W_NEAR 0.3 (W_MAT off after h19) | none | `DUO_TXT` (W_TXT's hinge, batched over the sub-batch) if prompts regress |
| Critic warm-up | — | 200 critic-only steps (`DUO_DWARM`) | n/a |
| Data | scene rows | corpus, `MIN_SIDE=128` (~64k rows) | n/a |

Bench: `STEPS=8 FINISH=1 probes/student_swap.py`, then `bench.py` on scene128
with `--diff` against w3 and against `s128_duo_18h_twin3`.

## Runs

* Smoke (`duo_smoke`): the first launch died on the compiled backward's
  donated buffers, because each adversarial term backs through with
  `retain_graph` to weigh its own norm. `donated_buffer=False` fixed it.
* **sduo1** (the moonshot as tabulated, 1 h, 1,442 G steps at 2.2 s/step, card 100%): **collapsed**. Every
  scene128 prompt drew the same black field with a faint grid and one blue blob; bench pixel 1.000, siglip 1.000,
  kid 0.588, R@1 0.000. The 8-step sampler is not the cause: w3 drawn the same way (`w3_fin8`) is a set of
  recognisable scenes. Three readings of the logs:
  - The flow loss on the reals did not move (eval 0.1353 -> 0.1355). The generator changed only how it behaves on its
    own 8-step path, which that loss never visits, so it is no anchor for a rollout.
  - Fresh critics passed DUO_ACC's 0.8 ceiling within ~20 steps on w3's raw draws, and the controller froze them
    (`n_sig = n_pix = 0` for the whole hour). A frozen critic is a fixed target: SigLIP's climbed to 0.997 while the
    pixel critic fell to 0.86, fooled by near-black 64 px crops, of which dark reals have plenty.
  - Its 1,442 full-magnitude Muon steps on the whole net, each with an adversarial pull as large as the flow gradient,
    are about as many generator updates as Iris made in all 18 hours.
* **w3_fin8** (the start, scored): pixel 0.881, siglip 0.999, kid 0.266, named 0.822, recall 0.123, R@1 0.406,
  against Iris h18's 0.695 / 0.607 / 0.009 / 0.726 / 0.733 / 0.898. Iris's critics polished a draw that was already
  close; these start on one
  every critic separates outright, and the gap is the layout (TODO 174: Iris's layout finished by w3 is KID 0.049).
* **sduo2** (sduo1 + `DUO_FLOOR=1`, the critics never freeze): also collapses, later. The rollouts (`fakes/`) are
  varied scenes to ~150 G steps; from ~200 they turn into tiled grid textures (bricks, a magenta lattice, white rules)
  while both critics reach 1.0. Freezing was not the cause. A critic at 1.0 hands the generator an
  adversarial-example gradient, and the generator follows it into texture.
* **sduo3** (`DUO_FLOOR=1 DUO_W=0.1,0.1`, 25 min, ~540 G steps): no texture collapse, but against w3_fin8 it trades
  the prompt for realism: KID -0.039 [-0.071, -0.018], pixel -0.031 [-0.093, +0.033] (a tie), named +0.099
  [+0.040, +0.157], **R@1 -0.242 [-0.336, -0.148]** (0.406 -> 0.164; PRDC recall 0.123 -> 0.039), prompt cos -0.030
  [-0.037, -0.023]. Both
  critics are unconditional, so "look real" is satisfied by dropping what the caption asked for. Iris kept its
  prompts because a LoRA on a strong text-conditioned base barely moves; the full student has no such brake.
* **sduo4** (`DUO_FLOOR=1 DUO_DWARM=100 LR=1e-5`, full `DUO_W=1,1`, 25 min, ~540 G steps): **the first arm to beat w3
  without losing the prompt.** Bench pixel 0.562, siglip 0.990, kid 0.149, named 0.761, recall 0.162, R@1 0.406; against
  w3_fin8 pixel **-0.325 [-0.383,
  -0.269]** (past Iris h18's 0.695), siglip -0.009 [-0.016, -0.003], KID **-0.117 [-0.144, -0.099]**, named -0.060
  [-0.111, -0.014], R@1 +0.000 [-0.094, +0.094], prompt cos +0.004 [-0.000, +0.009]. Side by side the layouts are
  w3's, drawn crisper. The brake sduo3 lacked was the step size, not the critic weight: a tenth of the LR keeps the
  student near the prompt-following flow it was trained into while the critics still polish texture. One draw grew a
  transparency-style checkerboard; watch for it. Continued hourly as `sduo4c` (chain_sduo.sh, same env).
  - hour 1: pixel 0.586, siglip 0.989, kid 0.143, recall 0.209, R@1 0.406. Against Iris h18: pixel -0.085 [-0.164,
    -0.002] (ahead), siglip +0.382 [+0.312, +0.454], kid +0.134 [+0.115, +0.151], **R@1 -0.492 [-0.586, -0.406]**,
    prompt cos -0.047 [-0.055, -0.039]. Prompt following is as large a gap as SigLIP's, and the critics never ask for
    it.
  - hour 2: pixel 0.625, siglip 0.979, kid **0.116**, R@1 0.375. Against w3_fin8 KID -0.150 [-0.182, -0.126], siglip
    -0.019 [-0.034, -0.008], prompt cos -0.003 [-0.009, +0.002]. Against Iris: kid +0.107 [+0.092, +0.119], siglip
    +0.372
    [+0.303, +0.445], R@1 -0.523 [-0.609, -0.438]. The chain was branched here into sduo6.
* sduo5 (sduo3 + `DUO_TXT=0.3`) was stopped unrun once sduo4 landed: it tests the hinge on the LR that was wrong.
  `DUO_TXT` stays for when SigLIP's score stalls with the prompt drifting.
* **sduo6** (sduo4 hour 2 + `DUO_TXT=0.3`, 1 h): pixel 0.711, siglip 0.978, kid 0.121, R@1 0.414. Against sduo4 hour 2:
  pixel +0.052 [+0.007, +0.096] (worse), siglip -0.002 [-0.014, +0.010], kid +0.005 [-0.003, +0.015], R@1 +0.039
  [-0.039, +0.117], cos -0.002 [-0.005, +0.002]. The hinge went to 0 within the hour: the fakes already match their
  titles as well as the reals do, so it has nothing to pull. Both critics sat at 0.98-1.00 throughout. **Stopped: the
  student DUO line is on a plateau** at KID ~0.12 / siglip ~0.98, three hours in.

### Why it plateaus, and what that rules in

The student's own layout is what the critics separate, and DUO's gradient only polishes the finished image. That is the
same finding as TODO 174 from the other side: Iris's layout finished by w3 is KID 0.049, and KD targets, double depth
and the 4B encoder all failed to put layout into the student (time-budget.md). Of the differences tabulated above, the
step count, the G cadence and the critic set are not the limit; the 97M body's composition is, and nothing in a
critic-on-the-finish objective reaches it. The pixel half did transfer: the DUO student beats Iris on the pixel critic.

The layout stage that did work is SANA-0.6B with a 4 h corpus LoRA (ft8615: R@1 0.875, KID 0.102 finished by w3 +
palette). So the next gate keeps the student as the finisher and gives it SANA's layout: first the DUO-tuned
checkpoints finishing ft8615's scene128 draws as they stand (`scratchpad/hyb_duo.sh`), then DUO trained on that path.

### The hybrid gate: SANA's layout, the DUO student's finish (`hyb_duo.sh`)

ft8615's scene128 draws renoised to t 0.6 and finished in 8 steps + deploy finish (no palette):

| finisher | pixel | siglip | kid | named | R@1 |
|---|---|---|---|---|---|
| w3 (`hyb_w3`) | 0.710 | 0.989 | 0.118 | 0.809 | 0.898 |
| sduo4 hour 2 (`hyb_sduo4h2`) | **0.574** | **0.942** | **0.061** | 0.854 | **0.914** |
| sduo6 hour 1 (`hyb_sduo6h1`) | 0.582 | 0.949 | 0.063 | 0.847 | 0.898 |
| Iris DUO h18 | 0.695 | 0.607 | 0.009 | 0.726 | 0.898 |

* The DUO polish transfers to SANA's layouts: sduo4 h2 against hyb_w3 is pixel -0.174 [-0.266, -0.082], siglip -0.047
  [-0.070, -0.027], KID -0.057 [-0.071, -0.046], R@1 +0.016 [-0.023, +0.055], named +0.044 [+0.004, +0.082].
* Against Iris h18 sduo4 h2 ties on R@1 (+0.016 [-0.039, +0.070]) and on pixel (-0.086 [-0.170, +0.001]); the gap
  left is siglip +0.335 [+0.264, +0.407] and KID +0.052 [+0.042, +0.063]. hyb_w3 is siglip +0.382, KID +0.109.
* sduo6 h1 adds nothing over sduo4 h2 (DUO_TXT already rejected above).

So the layout gap is closed by SANA and the student's job is the finish. Next: **sstart1**, DUO trained on the hybrid
path itself (`DUO_START`, `scratchpad/chain_sstart.sh`): 3,000 random train rows (`DUMP_ROWS`) drawn by ft8615
(`LAYOUT_PROMPTS`), the rollout entering at t 0.6 from those layouts, from sduo4 h2, LR 1e-5, `DUO_FLOOR=1
DUO_DWARM=100`. Yardstick: siglip and KID toward Iris with R@1 ~0.9 held, benched hourly on the hybrid path.

#### sstart1 hour 1

pixel 0.590, siglip 0.920, kid 0.055, named 0.903, recall 0.480, R@1 0.828. Against hyb_w3: pixel -0.177 [-0.276,
-0.075], siglip -0.069 [-0.100, -0.042], KID -0.063 [-0.079, -0.049], **R@1 -0.070 [-0.117, -0.023]**, prompt cos
-0.007 [-0.010, -0.005]. Against Iris h18: siglip +0.313 [+0.245, +0.387], KID +0.046 [+0.036, +0.056], R@1 -0.070
[-0.141, +0.000]. Against hyb_sduo4h2 it loses R@1 on 12 prompts and gains 1, all on the same SANA layouts.

Side by side (`probes/qual_sheet.py`, 12 prompts: 6 R@1 losses, 6 fixed picks) the numbers are bought with **texture
in the flat areas**. A plain sky becomes cloud noise, a dark backdrop becomes moss, a blank banner grows creatures,
and a bare hill grows grass. Every critic reads SANA's flat fills as fake, and noise is the cheapest fill. That is
less crisp, not more, and it is where R@1 goes, because the added detail is not what the caption asked for. The
layout survives the t 0.6 renoise almost unchanged in all three hybrid finishers. Next to Iris, the larger gap is
the layout itself: SANA's are cruder (a cropped giant cap, the skull missing under the helicopter, line art for a
facade), and Iris's are full, lit scenes. So R@1 parity with Iris understates what the layout stage still lacks.

### Layout measured on its own: the student's is Iris's, its objects are not (`probes/layout_metrics.py`)

Every draw is reduced to Oklab block means on a grid 16 blocks across its long side, so rendering is taken out.
The scores are SigLIP AUC against each prompt's real (auc8, the earlier pool8; 0.5 = indistinguishable), KID of the
grid images against 1,024 grid reals from the training pool (the bench's own reals 0.0022), and lr1, R@1 of the grid
alone against the prompts (reals 0.227). Six model-free composition statistics (comp) read 0.47-0.57 on every arm
and decide nothing.

| arm | auc8 | layout KID | lr1 |
|---|---|---|---|
| retrieved pool reals, unfinished | 0.548 | 0.0032 | 0.227 |
| Iris h18 (twin3) | 0.701 | 0.0058 | 0.352 |
| Iris h6 / h3 / h1 | 0.717 / 0.741 / 0.775 | 0.0053 / 0.0087 / 0.0177 | |
| w3_r (student, 50 steps from noise) | 0.745 | 0.0098 | 0.266 |
| self_w3 (w3_r renoised to t 0.6, w3 finishes) | 0.696 | 0.0065 | 0.203 |
| self_sduo4h2 (w3_r renoised to t 0.6, sduo4 h2 finishes) | 0.723 | 0.0059 | 0.203 |
| hyb_sduo4h2 (SANA ft8615 to t 0.6) | 0.710 | 0.0136 | |
| ft8615 raw / untuned SANA | 0.787 / 0.904 | 0.0249 / 0.0294 | |
| retrieved reals renoised to t 0.6 / 0.8 / 0.9, w3 finishes | 0.670 / 0.705 / 0.745 | 0.0278 / 0.0371 / 0.0424 | |

* **Iris's layout stopped improving by hour 6** (h18 against h6 KID -0.0004; h15 against h18 within ±0.005).
* **The student's layout is Iris's within the bench's noise**: w3_r against h18 is KID +0.0040 [-0.0032, +0.0117],
  auc8 +0.044 [-0.039, +0.129]. SANA's is the worst measured (ft8615 KID +0.0191 [+0.0086, +0.0329]).
* The 8-step restart keeps the student's own layout (self_* 0.006) but not a real's: from a retrieved real it
  flattens block contrast (edge -0.18 to -0.26 of the reals' spread) to KID 0.028-0.042. The student finishes its own
  t 0.6 states, not the reals'.

**And yet the layout source decides everything** (full-resolution bench, same sduo4 h2 finisher, t 0.6, 8 steps):

| arm | pixel | siglip | kid | R@1 |
|---|---|---|---|---|
| hyb_sduo4h2 (SANA's start) | 0.574 | 0.942 | 0.061 | 0.914 |
| self_sduo4h2 (the student's own start) | 0.823 | 0.994 | 0.144 | 0.508 |
| self_w3 | 0.740 | 0.998 | 0.176 | 0.500 |
| retr_w3_0.6 (a prompt-matched real's start) | 0.713 | 0.964 | 0.100 | 0.789 |

self_sduo4h2 against hyb_sduo4h2 is R@1 **-0.406 [-0.500, -0.320]**, KID +0.083 [+0.070, +0.096], pixel +0.249
[+0.176, +0.328], on starts whose coarse layout is the better of the two. What SANA's t 0.6 state carries and the
student's does not is finer than 16 blocks: the objects themselves. So the hybrid gate's "layout" was object
identity, and the remaining gap is that, not composition. Even a real's own t 0.6 state is degraded by the finish
(R@1 0.953 → 0.789, KID 0.005 → 0.100). The earlier reading above, that the layout survives the renoise "almost
unchanged", holds at the coarse scale only.
