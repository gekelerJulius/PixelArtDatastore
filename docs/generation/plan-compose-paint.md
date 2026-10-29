# Plan, compose, paint: the review before it is built (2026-10-28)

The owner proposed an LLM that turns a terse prompt into a dense description (content, layout, tone), with a
generator trained to follow it and a detail stage trained on our data. The design that came out of that:

1. **Plan.** A text model expands the user's prompt into a dense description in the corpus's own caption
   distribution.
2. **Compose.** Iris, with a LoRA that has seen dense captions, draws the scene. It owns the layout and tone.
3. **Paint.** A native palette-index painter, trained on reals, redraws every pixel from the composer's draft.
   It owns the palette, the grid, dithering and fine detail.

This page checks that design against the data before the expensive parts are built. It covers whether the
theory holds, what the alternatives are, what the implementation checks found, and what each experiment's
likely outcomes mean for the next step.

## Why the split

`probes/handoff_level.py` abstracts the deploy draws (`s128_ddo_cfg4.5`) and their prompts' reals the same way,
then asks SigLIP to tell them apart. Each draw shares a fold with its own prompt's real, so an identical pair
reads 0.5.

| level | ident | pool2 | pool4 | pool8 | km8 | km4 |
|---|---|---|---|---|---|---|
| AUC | 0.915 | 0.903 | 0.853 | 0.790 | 0.891 | 0.866 |

**No hand-off level is safe.** Even at 8x8 Oklab blocks, where palette, dithering and detail are gone, the
draws are told apart 79% of the time. What remains at pool8 is composition: the draws are simple centred
subjects, and the reals are busy scenes. So a painter trained on abstract(real) -> real would see test inputs
unlike its training inputs at every level, and could not repair composition however good it was.

That splits the job:

* **Composition** is decided before the first pixel, by what the composer is asked for and how it samples.
  The planner works here.
* **Rendering** is the painter's job. It is trained on drafts the composer actually makes, not on abstracted
  reals (below).

## Is composition a prompt problem?

The claim is that a ~29-word prompt does not ask for a busy scene, so the composer draws the prompt's most
typical image. Three measurements test it.

**1. Text retrieval shows the same bias with no generator at all.** For each scene128 prompt,
`probes/plan_prompts.py retrieve` takes the nearest training-pool image by text search (pixel_nouns text tower,
exact search over the 45,450 pool rows that have a florence2 caption). It excludes the real itself, its
dupe_edges neighbours and anything at image cos >= 0.9 to it. Those picks are reals, so the ladder scores them
against the targets without drawing:

| picks vs targets | ident | pool8 | pool4 |
|---|---|---|---|
| nearest from the whole corpus (HNSW) | 0.857 | 0.818 | |
| nearest from the training pool | 0.659 [0.589, 0.723] | 0.549 [0.476, 0.614] | 0.602 [0.530, 0.672] |
| sampled from the pool's top 20 | 0.689 [0.623, 0.749] | 0.560 [0.491, 0.630] | 0.583 [0.513, 0.650] |

Each pick is centre-cropped to its target's aspect and NEAREST-resized to its canvas (`handoff_level.fit`, the
same path the image plan uses). A first pass scored picks at their native size and read pool8 0.682 / ident
0.554: a 512 px pick's 8x8 blocks are four times finer than a 128 px target's, so that ladder measured size,
not layout.

The corpus row is a population artefact: the bench's reals were drawn from the LoRA's curated pool, and the
corpus at large is not that population. Everything below retrieves from the pool.

The pool rows rule out the mode-seeking reading for retrieval. Reals chosen only for matching the prompt best
are at chance at 8x8 (0.549, top-20 0.560) against the reals the prompts were written for: **a retrieved
pool real has a target-like composition**. What is left at ident (0.66) is the crop and resize, not layout.
So a retrieved plan carries the right composition, and whether it reaches the draw depends on the channel:
the florence2 text of that pick (below: it did not move pool8), or the pick's pixels (the image plan).

**2. Guidance strength.** If mode-seeking under a terse prompt is the cause, pool8 should rise with CFG.

| arm | CFG / style | ident | pool8 |
|---|---|---|---|
| s128_ddo_cfg1.5 | 1.5 | 0.958 [0.935, 0.977] | 0.827 [0.776, 0.875] |
| s128_ddo_cfg2 | 2 | 0.944 [0.917, 0.967] | 0.844 [0.795, 0.887] |
| s128_ddo_cfg3_s9 | 3 / 9 | 0.920 [0.886, 0.951] | 0.780 [0.721, 0.835] |
| s128_ddo_cfg4.5 (deploy) | 4.5 / 9 | 0.915 | 0.790 |
| s128_ddo_cfg6_s9 | 6 / 9 | 0.903 [0.862, 0.937] | 0.787 [0.727, 0.840] |

**Guidance is not the cause.** pool8 falls from 0.844 at CFG 2 to 0.780 at 3 and stays at 0.78-0.79 through
6. Weak guidance loses structure, a different tell, and strong guidance does not simplify further. The coarse
tell is set by what the composer is asked for and how it reads it, not by the guidance scale.

**3. The oracle plan.** `plan_prompts.py oracle` replaces each prompt's first paragraph with the target real's
own florence2 description (merged where there is none) and keeps the style paragraphs. That is a perfect
planner's ceiling. Drawn with the deploy recipe:

| arm | pixel | SigLIP | KID | R@1 |
|---|---|---|---|---|
| deploy (terse) | 0.558 | 0.869 | 0.033 | 0.930 |
| oracle dense | 0.691 | 0.829 | 0.031 | 0.719 |
| oracle, paired diff | +0.173 [+0.107, +0.246] | -0.040 [-0.082, -0.001] | -0.002 [-0.008, +0.006] | |
| retrieval plan, prompt kept (argmax pool) | 0.689 | **0.802** | **0.024** | 0.875 |
| retrieval, paired diff | +0.161 [+0.095, +0.231] | **-0.067 [-0.113, -0.026]** | **-0.010 [-0.016, -0.002]** | |

And the abstraction ladder of each arm:

| arm | ident | pool4 | pool8 |
|---|---|---|---|
| deploy (terse) | 0.915 | 0.853 | 0.790 |
| oracle dense | 0.894 [0.852, 0.931] | 0.842 [0.790, 0.886] | 0.788 [0.729, 0.843] |
| retrieval plan, prompt kept | 0.851 [0.802, 0.893] | 0.825 [0.773, 0.872] | 0.815 [0.758, 0.863] |

**A text plan improves rendering and leaves layout alone.** The retrieval plan is the best scene SigLIP Iris
has drawn (0.802, KID 0.024), and its full-resolution tell falls 0.064. But pool8 does not move under either
plan, not even under the target's own description. The contact sheet (`scratchpad/retr_sheet.png`, real /
deploy / retrieval) shows where the gain comes from: the planned draws carry skies, ground and backgrounds
where deploy draws a subject on a flat field. It also shows the cost. The plan describes *another* image, so
it sometimes changes the subject (a crystal tree drawn as a campfire, an orange cat as a grey one), which is
the R@1 drop from 0.930 to 0.875. A planner conditioned on the prompt keeps the subject.

The plans do carry layout: 98.9% of the pool's florence2 descriptions name a position (left, top, foreground,
behind...), 3.2 per caption, against 15.1% and 0.19 for qwen3-vl's (20,000 pool rows). So the layout is in the
text, and the deploy LoRA, which has only seen qwen3-vl's captions, does not act on it. That makes the composer
retrained on plan captions (below) the experiment that decides whether text can carry composition.

The oracle is a **lower bound** on what dense plans can do, for two reasons:

* The LoRA was trained on qwen3-vl terse captions (median 44 tokens). Dense prompts (median 139) are outside
  its distribution, which the pixel critic shows (+0.13). Iris's text encoder reads them in full: the longest
  is 265 tokens, under the 295 budget.
* The oracle *replaces* the user's sentence. R@1 is scored against that sentence, so part of the drop to 0.719
  is the prompt being gone. A deployed planner keeps the prompt and appends the plan, which is what the
  retrieval arm does.

**4. The image plan.** The same retrieved pick, handed over as pixels: cut to the target's aspect, NEAREST to
its canvas, pooled to 8x8 Oklab blocks (`SDEDIT_FROM=scratchpad/scene128_retr/picks.json`), and denoised from
SDEdit strength t with the terse prompt and the deploy recipe.

| arm | pixel | SigLIP | KID | ident | pool4 | pool8 |
|---|---|---|---|---|---|---|
| deploy (terse) | 0.558 | 0.869 | 0.033 | 0.915 | 0.853 | 0.790 |
| image plan, t 0.7 | 0.920 | 0.969 | 0.138 | 0.971 [0.953, 0.986] | 0.818 | **0.699 [0.631, 0.763]** |
| t 0.7, paired diff | +0.384 [+0.307, +0.466] | +0.100 [+0.059, +0.146] | +0.105 [+0.079, +0.129] | | | |
| image plan, t 0.85 | | | | 0.907 [0.872, 0.941] | 0.761 | **0.689 [0.625, 0.753]** |
| t 0.85, paired diff | +0.305 [+0.221, +0.392] | +0.010 [-0.040, +0.060] | +0.012 [+0.001, +0.021] | | | |
| blurred plan, t 0.7 | 0.944 | 0.968 | 0.168 | 0.975 [0.959, 0.988] | 0.892 | 0.794 [0.736, 0.850] |
| blurred, paired diff | +0.409 [+0.336, +0.487] | +0.099 [+0.057, +0.142] | +0.135 [+0.105, +0.164] | | | |

**Pixels carry the composition that text did not.** Both strengths take pool8 from 0.790 to ~0.69, the first
arm of any kind to move it, and at t 0.85 SigLIP holds. At t 0.7 the flat 8 px blocks survive into the draw (a
castle's sky drawn as squares; the sheet is `imgplan07.png` in the session scratchpad), which is the whole
ident and pixel cost. Where the model rewrote the blocks (a throne room, a night road, a cave) the draws are
scene pixel art with the plan's layout. The blocks' hard edges are an SDEdit artefact of the plan's format, not
of the idea, so the next arm hands over a Gaussian low-pass of the pick instead (`SDEDIT_BLUR=1`, sigma 4).
pool8 stays ~0.1 above the picks' own 0.549: SDEdit at t >= 0.7 keeps only part of the layout.

**The low-pass plan is worse on every column** and loses the layout gain (pool8 0.794). A smooth start at t 0.7
is not re-rendered as pixel art: the draws keep the gradient, and a soft field reads as off-distribution even
pooled. The blocks were at least flat colour areas, which the medium has. So the image plan's format must
already be pixel art, which points at a start drawn by a pixel-art model (the two-pass arm below), not at a
filtered photo of a layout.

**5. The composer retrained on plan captions.** The deploy LoRA warm-started for 1 h with `PLAN=0.5` (half the
training rows' first paragraph swapped for the image's own florence2 description, 39,084 of 43,695 carry one;
`scratchpad/iris_scene_k2_plan`). Held-out flow loss at t 0.5 moved 0.0403 -> 0.0395.

| arm | pixel | SigLIP | KID | R@1 | ident | pool8 |
|---|---|---|---|---|---|---|
| deploy (terse) | 0.558 | 0.869 | 0.033 | 0.930 | 0.915 | 0.790 |
| PLAN, terse | 0.607 | 0.849 | 0.029 | 0.938 | 0.903 [0.864, 0.938] | 0.753 [0.692, 0.810] |
| paired diff | +0.096 [+0.039, +0.155] | -0.020 [-0.048, +0.005] | -0.005 [-0.009, -0.000] | | | |
| PLAN, retrieval plan | 0.741 | **0.696** | **0.012** | 0.938 | 0.792 [0.735, 0.844] | 0.732 [0.666, 0.792] |
| paired diff | +0.202 [+0.138, +0.276] | -0.173 [-0.224, -0.124] | -0.021 [-0.027, -0.016] | | | |
| PLAN, oracle | 0.739 | 0.739 | 0.018 | 0.727 | 0.846 [0.796, 0.892] | 0.712 [0.645, 0.773] |
| paired diff | +0.192 [+0.124, +0.269] | -0.130 [-0.182, -0.082] | -0.015 [-0.020, -0.008] | | | |

**Training on plans is the biggest SigLIP gain yet, and it costs pixel format.** The retrieval arm passes the
kill gate on SigLIP (0.696, 0.173 under deploy, KID 0.012) with R@1 intact (the oracle's 0.727 is the replaced
sentence, as before). pool8 moves 0.06-0.08, inside its interval: text now carries some layout, less than the
image plan. But the pixel critic rises everywhere, +0.10 even on terse prompts, which no plan truncates (the
295-token overflow hits 2% of PLAN rows, all long), so it is the caption shift itself loosening the format
after one hour. Content and format pull apart in one LoRA: the next arms keep the deploy painter's format and
take the content from elsewhere (image plan with a blurred pick; or the PLAN draw as the SDEdit start for the
deploy LoRA, which re-renders format at low t).

**6. Two passes, the SDEdit control, and guidance.** Two-pass: the PLAN retrieval draws (seed 0) as the SDEdit
start for the deploy LoRA with the terse prompt (`SDEDIT_FROM=<arm>/samples.npz`). Control: SDEdit at t 0.5 from
a training real of the same size (`SDEDIT_FROM=other`), which asks what the SDEdit path costs when its start is
already pixel art (its R@1 of 0.016 is the unrelated start's content surviving t 0.5). Guidance: the PLAN LoRA on retrieval plans at lower CFG / STYLE_CFG than deploy's 4.5 / 9.

| arm | pixel | SigLIP | KID | R@1 | dither | ident | pool8 |
|---|---|---|---|---|---|---|---|
| PLAN, retrieval, 4.5 / 9 (§ 5) | 0.741 | 0.696 | 0.012 | 0.938 | 0.230 | 0.792 | 0.732 |
| two-pass, t 0.5 | 0.855 | 0.717 | 0.013 | 0.938 | 0.143 | 0.805 | 0.737 |
| paired diff | +0.325 [+0.259, +0.394] | -0.152 [-0.203, -0.103] | -0.020 [-0.026, -0.015] | | | | |
| two-pass, t 0.3 | 0.816 | 0.702 | 0.013 | 0.930 | 0.050 | 0.801 | 0.733 |
| paired diff | +0.304 [+0.240, +0.372] | -0.167 [-0.219, -0.117] | -0.020 [-0.026, -0.015] | | | | |
| control: SDEdit t 0.5 from a real | 0.629 | 0.803 | 0.018 | 0.016 | 0.199 | | |
| paired diff | +0.097 [+0.005, +0.183] | -0.066 [-0.135, -0.003] | -0.015 [-0.024, -0.005] | | | | |
| PLAN, retrieval, 3 / 6 | 0.612 | **0.651** | **0.010** | 0.867 | 0.154 | 0.774 [0.712, 0.830] | **0.697 [0.630, 0.757]** |
| paired diff | +0.122 [+0.062, +0.182] | -0.217 [-0.271, -0.164] | -0.023 [-0.029, -0.018] | | | | |
| PLAN, retrieval, 4.5 / 4.5 | 0.717 | 0.688 | 0.012 | 0.930 | 0.280 | | |
| paired diff | +0.217 [+0.152, +0.287] | -0.181 [-0.233, -0.133] | -0.021 [-0.027, -0.016] | | | | |
| PLAN, retrieval, 3 / 4 | 0.645 | 0.671 | 0.010 | 0.891 | 0.115 | | |
| paired diff | +0.114 [+0.049, +0.184] | -0.198 [-0.249, -0.148] | -0.023 [-0.029, -0.018] | | | | |
| PLAN, retrieval, 2 / 4 | 0.710 | 0.786 | 0.018 | 0.875 | 0.206 | | |
| paired diff | +0.195 [+0.109, +0.275] | -0.083 [-0.138, -0.026] | -0.015 [-0.022, -0.009] | | | | |
| PLAN, retrieval, 2 / 6 | 0.730 | 0.765 | 0.017 | 0.883 | 0.249 | | |
| paired diff | +0.184 [+0.100, +0.267] | -0.104 [-0.163, -0.048] | -0.016 [-0.024, -0.010] | | | | |

**A second pass does not repaint format; lower guidance does.** Two-pass keeps the PLAN picture (SigLIP and the
ladder unchanged) and is worse on pixel than its own start: at t 0.5 the deploy LoRA speckles flat areas and
smooths dither rather than re-rendering. The control explains part of it: SDEdit from a pixel-art real costs
+0.10 pixel, so the path itself loosens format, and every SDEdit arm in §§ 4-6 pays that before its plan does.
Lower guidance instead fixes most of the PLAN LoRA's pixel cost (0.741 -> 0.612) and improves SigLIP further
(0.651, KID 0.010) at an R@1 cost (0.938 -> 0.867, the prompt read less firmly): the over-dithering at 4.5 / 9 was guidance overshoot on long prompts, not the caption
shift alone. The PLAN LoRA without SDEdit is the candidate; the remaining +0.12 pixel is what the next
guidance points and more PLAN training are measured on.

**Text guidance 3 is the optimum, and style guidance sets the dither.** CFG is the knob: 4.5 overshoots on long
prompts at any STYLE_CFG (4.5 / 4.5 is 0.717 pixel with dither 0.280), and 2 under-commits on both critics
(0.71-0.73 pixel, SigLIP 0.77-0.79). At CFG 3, STYLE_CFG 4 gives deploy's dither share (0.115 against 0.119)
and R@1 0.891; 6 gives the best SigLIP (0.651) and pool8 0.697, as low as the image plan reached with none of
its SDEdit cost. Every CFG-3 arm keeps +0.11-0.12 pixel against deploy, so the remaining gap is not guidance;
more PLAN training at CFG 3 is the next test (`scratchpad/plantrain2.sh`, 1 h -> 3 h).

**7. Two more hours of PLAN training.** Resumed 1 h -> 3 h (held-out flow loss at t 0.5 0.0395 -> 0.0388), drawn
at CFG 3 / STYLE 6 on retrieval plans:

| arm | pixel | SigLIP | KID | R@1 | dither | ident | pool8 |
|---|---|---|---|---|---|---|---|
| PLAN 1 h, 3 / 6 | 0.612 | 0.651 | 0.010 | 0.867 | 0.154 | 0.774 | 0.697 |
| PLAN 3 h, 3 / 6 | 0.681 | 0.704 | 0.012 | 0.922 | 0.200 | 0.796 [0.743, 0.849] | 0.721 [0.656, 0.784] |
| vs deploy | +0.133 [+0.048, +0.215] | -0.165 [-0.227, -0.106] | -0.021 [-0.028, -0.015] | | | | |
| vs PLAN 1 h | +0.011 [-0.061, +0.081] | +0.053 [-0.003, +0.107] | +0.002 [-0.001, +0.007] | | | | |

**More flow training reads the prompt better and nothing else.** Named-stat accuracy (+0.057 [+0.025, +0.091])
and R@1 (0.867 -> 0.922) rise; pixel is flat within +-0.07 (about half the +0.12 gap to deploy, so a halving of the
gap would have shown) and SigLIP drifts back by up to 0.11. The flow loss has no term that knows the format, and
deploy's format came from DDO (tmu1 pixel 0.690 -> 0.609, § 14kh), which plain flow on new captions erodes. So
the PLAN LoRA gets its own DDO round against guidance-free draws on PLAN-mixed prompts (`scratchpad/planddo.sh`,
fakes' prompts from `scratchpad/ddo_prompts_plan.py`: ddo_scene's 512 with 235 carrying a plan).

**8. DDO on the PLAN LoRA.** One hour from PLAN 3 h against 512 of its own CFG-1 draws, deploy's recipe with
PLAN 0.5 the one change (d_real -0.6 to -2.6, d_fake -1.8 to -8.7 late; held-out flow loss at t 0.5 unchanged at 0.0388):

| arm | pixel | SigLIP | KID | R@1 | dither | ident | pool8 |
|---|---|---|---|---|---|---|---|
| PLAN+DDO, 3 / 6 | 0.775 | 0.703 | 0.012 | 0.891 | 0.312 | 0.789 | 0.769 |
| PLAN+DDO, 3 / 4 | 0.717 | 0.702 | 0.012 | 0.896 | 0.327 | 0.800 | 0.765 |
| 3 / 6 vs deploy | +0.232 [+0.159, +0.308] | -0.166 [-0.220, -0.110] | -0.021 | | | | |
| 3 / 6 vs PLAN 1 h | +0.110 [+0.042, +0.181] | +0.051 [+0.003, +0.100] | +0.002 | | | | |
| 3 / 4 vs PLAN 1 h, 3 / 4 | +0.098 [+0.033, +0.167] | +0.031 [-0.013, +0.073] | +0.001 | | | | |

**DDO made the format worse, and should have been expected to.** Pixel rose +0.10-0.11 against PLAN 1 h, dither
share doubled (0.15 -> 0.31) and pool8 went back to 0.769. The PLAN LoRA was warmed from deploy, which is DDO round 1,
so this was round 2 on that lineage, and round 2 is closed: the fake term saturates at any tau once the fakes are
separable from the reals (past-ddo.md). The miss was reading "DDO gave deploy its format" without that history.
Since the format erodes as the weights leave deploy (PLAN 1 h 0.612, 3 h 0.681, +DDO 0.775) while the content gain
arrives in the first hour, the next test needs no training: deploy and PLAN 1 h mixed exactly in weight space
(`probes/lora_mix.py`, ranks stacked so the update is a*deploy + (1-a)*PLAN), a = 0.3 / 0.5 / 0.7 at 3 / 6
(`scratchpad/loramix.sh`).

**9. The weight mix, read before the numbers arrive.** PLAN 1 h was warmed from deploy, so the mix is deploy plus
(1-a) of the PLAN fine-tune's task vector, and the line runs from a = 0 (PLAN 1 h, measured: pixel 0.612, SigLIP
0.651, R@1 0.867, pool8 0.697) to a = 1. The a = 1 end at 3 / 6 on retrieval plans had never been drawn (deploy's
row is terse prompts at 4.5 / 9, and deploy on retrieval plans at 4.5 / 9 was pixel 0.689), so it is queued behind
the sweep (`scratchpad/loramix_w1.sh`): without it, a mix's pixel cannot be split between the weights and the
long prompt. Noise: a paired pixel diff is about +-0.07 wide, SigLIP +-0.05.

| outcome | what it looks like | reading | next |
|---|---|---|---|
| **A. win** | some a has pixel within deploy's CI (diff vs deploy includes 0, point <= 0.60), SigLIP <= 0.75 (diff vs deploy < -0.10 with CI), R@1 >= 0.88 | the content and the format sit in separable directions; the PLAN delta's first fraction carries the content | new best. Refine a by +-0.1 around it, CFG 3 / 3.5 x STYLE 4 / 6, contact sheet for crispness and prompt following, then deploy it (the rank-128 file loads as is) |
| **B. better than PLAN 1 h, short of A** | pixel below 0.612 with CI (diff vs PLAN < 0), SigLIP still well under deploy, gap to deploy's pixel open | partly separable | the mix is the new candidate; go to the time split (below) starting from it |
| **C. a straight trade** | pixel and SigLIP move together along the line, every a between the endpoints on both | the content gain and the format loss are the same direction in weight space; no single weight set holds both | the time split: PLAN weights and the plan prompt for the noisy steps, deploy weights and the terse prompt for the clean ones |
| **D. the prompt is the cost** | a = 1 at 3 / 6 is itself near 0.65-0.69 pixel | deploy's format does not survive the long prompt, so the mix's pixel is the prompt's | the time split again, and it is the direct answer: deploy keeps its terse prompt for the steps that make the format |
| **E. worse than both ends** | a mix loses both critics against both endpoints | not a property of a task-vector line from a warm start; suspect the rank-128 load | check w = 0 against PLAN 1 h draw-for-draw on two prompts before reading anything |

**The time split** is the fallback for B to D and needs no training. Layout is coarse and is fixed in the
noisy steps (the ladder's pool8), while the format is fine and is made in the clean ones, so one trajectory switches
weights and prompt at t = 0.5 (and 0.3): PLAN on the retrieval plan above it, deploy on the terse prompt below.
Unlike § 6's two-pass, it never decodes and re-noises, which the SDEdit control alone put at +0.10 pixel. It
is a weight swap inside the sampler loop (both are rank 64; a rank-128 mix takes deploy padded by `lora_mix.py deploy deploy 1`) plus a second conditioning: `SPLIT=t:LORA:PROMPTS[:CFG:STYLE]` in `iris_palsample.py`, queued by `scratchpad/tsplit.sh EARLY NAME t...` with deploy at its own 4.5 / 9 below t. Kill gate: pixel within
deploy's CI and SigLIP <= 0.75 at either switch point. If it fails, the format is not made late, and
the next question is whether it can be trained in at all on plan captions (PLAN training with deploy's own outputs on
the terse half as a distillation anchor, instead of flow loss on reals that erodes the DDO format).

**The result: D, the prompt is the cost.** All at 3 / 6 on retrieval plans; a is deploy's share:

| a | pixel | SigLIP | KID | R@1 | dither | ident | pool8 |
|---|---|---|---|---|---|---|---|
| 0 (PLAN 1 h) | 0.612 | **0.651** | 0.010 | 0.867 | 0.154 | 0.774 | **0.697** |
| 0.3 | 0.589 | 0.692 | 0.011 | 0.867 | 0.373 | 0.789 | 0.740 |
| 0.5 | 0.585 | 0.719 | 0.014 | 0.914 | 0.339 | 0.808 | 0.745 |
| 0.7 | 0.654 | 0.736 | 0.016 | 0.906 | 0.290 | 0.811 | 0.773 |
| 1 (deploy) | 0.623 | 0.768 | 0.020 | 0.852 | 0.246 | 0.830 | 0.784 |

| paired diff | pixel vs deploy (terse, 4.5 / 9) | SigLIP vs deploy | pixel vs PLAN 1 h | SigLIP vs PLAN 1 h |
|---|---|---|---|---|
| a = 0.3 | +0.082 [+0.014, +0.150] | -0.177 [-0.225, -0.131] | -0.040 [-0.082, +0.002] | +0.040 [+0.007, +0.075] |
| a = 0.5 | +0.081 [+0.014, +0.150] | -0.150 [-0.197, -0.105] | -0.041 [-0.077, -0.004] | +0.068 [+0.027, +0.109] |
| a = 0.7 | +0.101 [+0.027, +0.175] | -0.133 [-0.182, -0.088] | -0.022 [-0.071, +0.030] | +0.084 [+0.038, +0.134] |
| a = 1 | +0.084 [+0.012, +0.157] | -0.101 [-0.152, -0.057] | -0.038 [-0.089, +0.015] | +0.116 [+0.067, +0.167] |

**Deploy's own weights lose the same +0.08 pixel on a long prompt.** The pixel gap is flat along the whole line
(+0.08 to +0.10 against terse deploy, every CI clear of 0), so it belongs to the prompt and guidance, not to
which weights draw. SigLIP and pool8 then rise monotonically with deploy's share, so on this prompt PLAN 1 h
dominates the line: same pixel within +-0.05, SigLIP -0.116 and pool8 -0.087 against deploy's weights. What
PLAN training did was not to cost the format; the plan prompt costs it for any weights. The mixes' dither
share (0.29-0.37) is above both ends (0.15, 0.25), an interpolation artefact with nothing to recommend it. So
the time split is the direct test: the format half gets deploy's terse prompt back
(`scratchpad/tsplit.sh scratchpad/iris_scene_k2_plan/s1h.pt plan1h 0.5 0.3`).

**The time split fails its gate, and it fails by doing nothing.** PLAN 1 h on retrieval plans at 3 / 6
above t, then deploy on terse prompts at 4.5 / 9 below it:

| switch | pixel | SigLIP | R@1 | dither | ident | pool8 | pixel vs deploy | SigLIP vs deploy | pixel vs PLAN 1 h | SigLIP vs PLAN 1 h |
|---|---|---|---|---|---|---|---|---|---|---|
| t = 0.5 | 0.621 | 0.667 | 0.872 | 0.276 | 0.794 | 0.700 | +0.137 [+0.068, +0.205] | -0.202 [-0.251, -0.151] | +0.015 [-0.019, +0.052] | +0.015 [-0.003, +0.036] |
| t = 0.3 | 0.654 | 0.663 | 0.888 | 0.171 | 0.790 | 0.698 | +0.129 [+0.065, +0.196] | -0.206 [-0.257, -0.155] | +0.007 [-0.024, +0.039] | +0.011 [-0.005, +0.027] |
| t = 0.9 | 0.656 | 0.787 | 0.914 | 0.220 | | | | | | |

Against PLAN 1 h alone, both switch points are equivalent on pixel within +-0.052, which is two-fifths of the
+0.13 gap to deploy, and on SigLIP within +0.036. So the clean half of the run, even with half the noise range
on deploy's weights, prompt and guidance, does not move what the pixel critic reads. It does move dither
(0.28 at t = 0.5 against PLAN's 0.15), so the late steps act, just not on the critic's verdict. This refutes
the premise above that the format is made in the clean steps. Whatever separates a PLAN draw from a real for
the pixel critic is already fixed above t = 0.5, where the composition is. Switches at t = 0.9, 0.8 and 0.7
locate it (t = 1 is terse deploy at 0.558). **t = 0.9 was the only one drawn and it settles the question
the wrong way:** with only the first tenth of the noise range on PLAN, pixel is 0.656, worse than both ends
(PLAN 0.612, deploy 0.558), and SigLIP is 0.787, so the split loses PLAN's SigLIP without returning deploy's
pixel. There is no switch point that keeps both, and the 0.8 / 0.7 arms were dropped when the owner asked for
bigger bets ([moonshots.md](moonshots.md)). Sampler splits are closed.

## Is the design sound?

**Planner.** It is sound if the plan comes from the same distribution as the captions the composer trained
on, and if it samples rather than taking the mode. Retrieved picks sit at pool8 0.549 against the targets, so
even argmax planning keeps the composition; the open question is whether a text plan can transmit it. The parts:

* **Distribution.** Florence2 and qwen3-vl both captioned 1,060,954 corpus images, and 45,450 of the 51,048
  pool rows have a florence2 caption. So (terse -> dense) pairs exist at scale. A small text LLM fine-tuned on
  them learns p(dense | terse) in the corpus's own words. Prompt engineering alone would write in the LLM's
  words, which is another distribution shift for the composer.
* **Diversity.** Fine-tuned planners mode-collapse too. Sample at temperature 1, and gate on plan diversity:
  a text-embedding two-sample test of planned descriptions against held-out real florence2 captions for the
  same terse prompts, with the real-vs-real floor beside it.
* **Faithfulness.** The plan must not contradict the prompt. Keep the prompt as the first paragraph, and score
  R@1 against it, which bench already does.

**Composer.** The LoRA must learn to read dense captions without losing terse ones. Retrain on the pool with
captions mixed: terse alone, dense alone, and terse + dense in the planner's format. Then one checkpoint serves
both, and terse-only stays a fallback. The pool's captions are already stored, so this costs a LoRA run (about
2 h), not a captioning pass.

**Painter.** Training it on abstract(real) -> real leaves a gap at every level (ladder above). Train it
instead on composer(noise(real, t)) -> real: renoise a pool real to t, let the composer finish it, and pair
that draft with the real. The draft keeps the real's layout and carries the composer's rendering, which is
exactly what the painter sees at test time. The gap is closed by construction, and the painter's job is
rendering only. Two earlier findings bound it:

* A CE-only renderer restates its condition (gate 2, paradigm.md), and no reward on a small renderer reached
  SigLIP's tell (§ 14km). That tell is lost fine detail, which starts at SANA's VAE (§ 14kl). Iris composes at
  full resolution through a different VAE, so the painter's input is not the input that killed gate 2. That
  has to be re-measured on Iris drafts before the painter is built: the recon ceiling, reals -> Iris x0 at
  t -> snapped to the real palette, through siglip_why.
* The palette is the pixel critic's lever (gate 2's 0.526 against 0.657). The painter predicts the palette
  from the draft, and its eval reports the real-palette ceiling beside it.

## Alternatives

| alternative | what it buys | status |
|---|---|---|
| **retrieval plan, sampled** (top-k from the pool) | a planner with no training; distribution-matched by construction | picks at pool8 0.560, no better than argmax (0.549): sampling is not needed for layout |
| **planner LLM, fine-tuned** on (qwen3-vl, florence2) pairs | samples p(dense \| terse) in corpus words | next, if a plan moves pool8 |
| **plan as an image**: SDEdit from a retrieved pool real's pool8 | layout fixed exactly, no text to misread | pool8 0.790 -> 0.69 at t 0.7 and 0.85 (§ 4); blocks survive at 0.7, blurred plan next |
| **re-caption the pool with layout words** (Qwen3-VL, "where is what") | denser plans than florence2 | only if florence2 plans move pool8 and still leave a gap |
| **SigLIP(plan, image) best-of-N** | a selector that reads the plan, not a loss | after the composer reads plans |
| CADS, APG, interval CFG, FDG | guidance diversity | already run, small effects (why-guidance-works.md) |
| more CFG tuning | | swept above |

The image plan is the sharpest test of the composition claim. If drawing from a retrieved real's 8x8 layout
takes pool8 to chance and SigLIP down, then layout is the whole coarse tell, and a text plan is only one way to
supply it.

## Implementation checks

Found and fixed while preparing this:

* **Wrong bench.** `palgate`'s scene arms were scored against drawn128's reals, because BENCH was left at its
  default. `bench.score` now refuses an arm whose draws are not at the bench's sizes. Re-scored on scene128, all
  three palette arms are worse than deploy on pixel: r128 +0.046 [+0.001, +0.094], r256 +0.060 [+0.021, +0.098],
  dhold +0.026 [+0.000, +0.054] (dhold also +0.009 SigLIP).
* **Stale vector cache.** `bench.fake_vecs` cached vectors by arm name. The pool picks went to the same
  directory as the corpus picks, so they would have been scored with the old images' vectors. The cache is now
  keyed by the pixels as well (`tests/test_probe_bench.py`).
* **Florence2 writes blank lines.** Prompts are split on "\n\n" (style paragraph last, for STYLE_CFG), so an
  unnormalised description would have moved part of itself into the style row. `plan_prompts.desc` joins on
  whitespace.
* **Text-encoder OOM.** plan_prompts loaded the text tower onto a card a draw was using; it runs with
  PAD_DEVICE=cpu.
* **Leakage.** Retrieval excludes the target, its dupe_edges neighbours and image cos >= 0.9. Copies, recolours
  and frames sit at p50 0.990 (duplicates.md § 13).
* **Token budget.** Longest plan prompt 265 tokens, under 295; none truncated, so no style paragraph is lost.

Known limits, not bugs:

* 15 of the 128 bench reals have dupe_edges neighbours in the training pool. That is a small leak in the
  composer's favour, and it is the same for every arm.
* n = 128 pairs. A ladder AUC has a 95% interval of about ±0.05, so an arm must move pool8 by more than that to
  count. The paired diffs from `scores.npz` are tighter.

## What each result means

**Retrieval plan arm** (prompt + argmax pool plan, deploy recipe):

* *pool8 and SigLIP both drop beyond their intervals, R@1 holds:* plans work even with the LoRA outside its
  caption distribution. Retrain the LoRA on mixed captions, then build the planner.
* *No movement:* either the LoRA ignores the appended text, or argmax plans carry the bias. The corrected
  ladder (picks at pool8 0.549) rules the second out: the plan's composition is right, the text channel is not. The oracle
  tells them apart: if the oracle moved pool8 and retrieval did not, the plan's content is the problem, so test
  the top-k plan; if neither moved, the LoRA is not reading plans, so retrain on mixed captions before anything
  else.
* *Worse on pixel or R@1:* out-of-distribution text is costing more than it buys. Retrain on mixed captions
  first.

**Oracle ladder:**

* *pool8 well under 0.790:* dense text fixes composition even out of distribution. The idea stands, and the
  composer retrain is the next card job.
* *pool8 unchanged while SigLIP dropped to 0.829:* the gain is in rendering, not layout (the description names
  colours and textures). Composition then needs the image plan.

**Composer retrained on mixed captions** (kill gate): the oracle arm must reach SigLIP 0.05 under deploy's
0.869, with R@1 within 0.03 of 0.930 on prompt + oracle plan. If not, dense text is not the lever, and the
image plan is next.

**Painter** (only after the composer passes): first the Iris recon ceiling on CPU. If snapped Iris x0 already
reads near the floor, the painter's job is the palette and grid only, and it is a small model.
