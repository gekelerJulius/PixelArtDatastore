# Why guidance works here, what the literature says, and what it changes (2026-10-24)

The deploy sampler spends three forwards per step on guidance: null u, the caption less its style paragraph n,
and the full caption c, mixed as `g = u + CFG (n - u) + STYLE_CFG (c - n)`. Raising both knobs along their 1:2
ratio is the largest single gain the scene model has had since its training loss. This page explains why, using
our own measurements and twelve papers read from the PDF (`papers/README.md`). It then re-ranks the queue. The
sweep's numbers are § 14kk.

## What we measured

| DDO r1, scene128 | pixel | SigLIP | named | recall | precision | R@1 | dither |
|---|---|---|---|---|---|---|---|
| ceiling (reals as a sample) | 0.430 | 0.475 | - | 0.816 | 0.844 | 0.906 | 1.000 |
| CFG 1.5 / style 3 | 0.831 | 0.948 | 0.942 | 0.470 | 0.836 | 0.805 | 0.213 |
| CFG 2 / style 4 | 0.741 | 0.916 | 0.901 | 0.589 | 0.828 | 0.859 | 0.383 |
| CFG 3 / style 6 (deploy) | 0.609 | 0.882 | 0.849 | 0.674 | 0.844 | 0.922 | 0.257 |
| CFG 4.5 / style 9 | 0.515 [0.449, 0.583] | 0.869 [0.824, 0.911] | 0.884 | 0.691 | 0.836 | 0.930 | 0.282 |
| CFG 6 / style 12 | 0.681 [0.615, 0.745] | 0.868 [0.824, 0.913] | 0.921 | 0.728 | 0.836 | 0.922 | 0.247 |
| 4.5 / 9, APG eta 0, CHROMA 1 | 0.597 [0.525, 0.665] | 0.863 [0.820, 0.907] | 0.878 | 0.695 | 0.820 | 0.922 | 0.291 |
| 4.5 / 9, APG eta 0 (CHROMA 0.8) | 0.699 [0.635, 0.762] | 0.860 [0.814, 0.903] | 0.857 | 0.696 | 0.836 | 0.930 | - |
| 4.5 / 9, FDG 0.7 / 1.3 / 1 (CHROMA 0.8) | 0.598 [0.529, 0.669] | 0.847 [0.799, 0.893] | 0.840 | 0.686 | 0.852 | 0.930 | - |

Chroma against the reals' 0.068: 0.055 at 1.5/3, 0.063 at 2/4, 0.079 at 4.5/9 *after* `CHROMA 0.8` (about 0.099
before it), 0.085 at 6/12, and 0.092 under APG eta 0 with no chroma scale. **APG removed about 7% of the excess
and none of the problem**: chroma is still 1.35x the reals', the pixel critic is worse (0.597 against 0.515, the
intervals overlap) and the edge share rises 0.185 -> 0.206. So on this model the over-colouring is mostly not the
parallel component of the guidance delta in x0 space. The `apg0c` arm (APG with `CHROMA 0.8`) asks whether APG
costs anything once the chroma is matched; FDG asks whether the excess sits in the low band instead.

**Both answered no.** APG at the deploy chroma is the worst arm at the peak (pixel 0.699, its interval clear of
4.5/9's), so APG is closed. FDG trims chroma only 0.079 -> 0.075 and edges get worse (0.210), with pixel worse
and SigLIP better, both inside the intervals: a trade, not a fix. APG scored 0.597 with the patch off and 0.699 with it
on, which
suggested the x0.8 scale itself costs pixel. **It does not.** On plain 4.5/9's own samples, undoing it costs
+0.154 pixel_ens paired, and 0.7 costs +0.121: 0.8 is a sharp optimum, and APG, having already removed some
chroma, undershoots under it (§ 14kk). The paired re-read also put the remaining knobs (4.5/6, CFG_T, the
flatten, CHROMA 0.9) at +0.05, the size of a fresh noise draw, so **the sampler is tuned out at 4.5/9,
CHROMA 0.8**. SigLIP stayed within 0.02 of 0.87 on every arm: the gap left is the model's.

The earlier runs (detail-without-a-fight.md, past-ddo.md) found four more things:

* **Unguided samples are not pixel art.** At CFG 1 they are washed out (L range 0.39 against the reals' 0.60) and
  speckled (fg run 2.37 against 3.38), and they miss the prompt (R@1 0.64).
* **Guidance cannot be dropped at high noise.** Every interval that switched it off for t > 0.7 or t > 0.84 lost
  contrast.
* **Guidance cleans edges.** The fakes' edge share falls 0.239 -> 0.213 -> 0.185 as guidance rises, with the
  reals at 0.130.
* **It also over-colours.** CFG 3 draws 1.4-1.5x the reals' chroma, which `CHROMA 0.8` scales back after the
  fact. Luminance high frequency stays short: 0.109 against 0.143.

## Why: guidance removes outliers, and pixel art has more of them than photos

**CFG is not sampling the "sharpened" distribution.** p(x|c)^w p(x)^(1-w) is the usual reading, and it is wrong
for any w other than 1. Bradley & Nakkiran (2408.09000) show that in the SDE limit CFG is a DDIM predictor plus a
Langevin corrector on a sharpened distribution. Chidambaram et al. (2409.13074) show, on mixtures, that guidance
pushes samples toward the edge of the condition's support that lies farthest from the other conditions. They
also show that any score error combined with a large w eventually leaves the support. There is a sweet spot: the
largest w whose trajectory still moves monotonically.

**The useful part is the weak model's mistakes.** Karras et al. (Autoguidance, 2406.02507) separate the two
things CFG does. One is prompt alignment, from the conditional/unconditional difference. The other is quality,
which comes from the unconditional model being a *worse fit*: its density is more spread out, so the ratio
p1/p0 points inward toward the data manifold. The guided step is then an adaptive truncation that drops
samples the conditional model only half believes. Their fix guides with a deliberately weaker version of the
*same* model, either trained less (T/16) or one size smaller. That gives FID 1.34 against CFG's 2.23 on EDM2-S.
For text-to-image they still combine it with CFG, because the weak model gives quality and not alignment.

**On pixel art the truncation matters more than on photos.** Pixel art is not convex. The average of two valid
drawings is mush: low contrast, with stray off-grid speckle where two edge placements disagree. An
under-confident flow model at 25 steps lands between modes, and the only thing pulling it back is the
guidance's inward direction. That explains three of our numbers that would be odd on ImageNet:

* the optimum sits far above ImageNet's 1.4-2;
* recall *rises* with guidance (0.47 -> 0.69), because the unguided samples are off the support and so are not
  "diverse" in any useful sense;
* edge speckle falls as guidance rises.

It also says which guidance does the work. Iris's null branch is the base model's own unconditional, the most
spread-out density in the system. That is a large, strong correction.

**The style term is medium guidance.** n is the same caption with the style paragraph removed, so (c - n) points
from "this subject" to "this subject drawn as pixel art in this style". It pushes toward the most stylised
extreme of the medium. That is why it buys crisp edges and fewer colours, and also why it overshoots on chroma.

**The over-colouring has a known cause.** Sadat et al. (APG, 2410.02416) split the guidance delta in x0 space
into a part parallel to the conditional x0 and a part orthogonal to it. The parallel part acts as a gain on the
image itself: saturation and contrast. The orthogonal part carries the quality. Dropping the parallel part
(eta 0) keeps the FID gain at high scales without oversaturation. Their ablation puts most of the FID gain in
the other two pieces, rescaling (7.93 without it) and reverse momentum (6.85 without it, 6.49 with all three).
Our 1.4x chroma is that parallel gain, and `CHROMA 0.8` is a global patch on its symptom. FDG (2506.19713)
says the same thing in frequency terms. The low band of the guidance carries structure and alignment, and it
also causes oversaturation and lost diversity. The high band carries fidelity. They recommend a lower weight on
the low band than on the high band.

**What the literature says that we have already contradicted.**

* **Guidance intervals.** Kynkäänniemi et al. (2404.07724) find guidance harmful at high noise. On our model,
  dropping it there loses contrast every time (above). Their finding is about ImageNet classes, where the
  unconditional is still a decent fit at high t. Ours has to choose the palette and the value structure in
  those first steps, and the unguided choice is grey. Autoguidance's paper also found an interval reduced its
  gain.
* **CFG-Zero\*** (2503.18886) zeroes the first step and rescales by s* = <v_c, v_u>/|v_u|^2. It helps flow
  models that are under-fitted early in training. Zeroing the first step is the high-t drop again, so it is not
  run.
* **Schedulers** (2404.13040) favour w rising as t falls on SD-type models, which is the interval's direction.
  Same objection.

## How to do better

The levers, ranked by expected value per hour:

1. **Find the top of the CFG ratio** (chain-cfg2, running). The curve turns between 4.5/9 and 6/12, as
   Chidambaram's sweet spot predicts. Pixel goes 0.515 -> 0.681 (the intervals do not overlap) and named
   0.884 -> 0.921, while SigLIP holds at 0.868. Recall still rises to 0.728, so past the peak the cost is texture
   and not mode collapse. The pixel critic sees it first. 4.5/9 is the best ratio and the guide chain runs there.
   The two arms that take the knobs apart move from 6 to the peak (4.5/6 and 3/9), to see which term pays, and
   8/16 was stopped. Cost: about 45 min of card an arm.
2. **APG eta 0 at the best ratio, with `CHROMA 1`** (`APG=0`, added 2026-10-24, default off). This fixes the cause
   of the over-colouring in place of the x0.8 patch. If APG holds the pixel score with chroma at the reals' level,
   it may also let a higher ratio pay. One arm. If eta 0 alone helps, rescaling and reverse momentum are worth
   porting next, measured as RMS since our canvases change size. The rescale threshold depends on image size.
3. **FDG on scenes** (`FDG=lo,hi,sigma`, coded and run on sprites but never scored). One arm at 0.7, 1.3, 1.
   Running both 2 and 3 tells us whether the gain is "less low band" or "less parallel gain"; they overlap.
4. **No guidance below t 0.2** (`CFG_T=0.2,1`). The interval paper's *low*-noise half is untested here. If it
   is neutral, it saves the last fifth of the guided forwards. One arm.
5. **Bake guidance into the weights.** Model-guidance (2502.12154) trains the LoRA on u' = u + w sg(u_ema(c) -
   u_ema(null)) with condition dropout, and reaches FID 1.34 with one forward and no CFG. GFT (2501.15420)
   turns a CFG model guidance-free in about 2% of its epochs. Either one cuts sampling to a third, which is
   the point of a deploy model. Guidance distillation (2210.03142) is the classic version. Not before the best
   guidance is known, because the bake would copy whatever guidance it is given.
6. **Autoguidance on top of CFG.** It needs a weak model that makes the *same* errors, more of them. AutoLoRA
   (2410.03941) uses the base model under its LoRA. Our cheapest equivalent is an early checkpoint of the scene
   LoRA. Our one AG run (sprites, weight 2, *no* CFG) washed out, which the paper predicts: AG alone has no
   alignment term. A fourth forward per step means AG is worth a run only as AG + CFG at a lower CFG.

**What it changes elsewhere.**

* **The student's KD target is the guided Iris at the deploy setting** (`KD_CFG` / `KD_STYLE_CFG` in
  `probes/iris_kd_cache.py`, default 1 / 1 so the old cache still reads; three forwards per draw). An unguided teacher
  hands over the
  spread-out density that guidance exists to correct. The student itself keeps condition dropout (`DROP 0.1`)
  so that it can be guided too.
* **Any future DDO needs guided, unsnapped, online fakes** (§ 14kj). Its fakes were CFG 1, which this page says
  is a different and worse distribution than anything deploy draws.
* **The bench row for "deploy" moves with the ratio.** current-recipe.md's sampler line changes once cfg2 and
  the guide chain land, not before: a queued job reads `PRESET=deploy`.

## What each step bin says the guidance does

Oklab neighbour-step shares on 4.5/9's samples against the reals (`scratchpad/critic_noise/steps.py`):

| arm | 0.06-0.1 | 0.1-0.15 | 0.15-0.25 | 0.25-0.4 | > 0.4 | L range | chroma | isolated | edge |
|---|---|---|---|---|---|---|---|---|---|
| 1.5 / 3 | 0.163 | 0.051 | 0.034 | 0.015 | 0.006 | 0.592 | 0.055 | 0.062 | 0.239 |
| 2 / 4 | 0.140 | 0.045 | 0.029 | 0.015 | 0.008 | 0.653 | 0.063 | 0.058 | 0.213 |
| 4.5 / 9 | 0.098 | 0.036 | 0.034 | 0.022 | 0.023 | 0.855 | 0.079 | 0.044 | 0.185 |
| 6 / 12 | 0.094 | 0.034 | 0.031 | 0.023 | 0.032 | 0.906 | 0.085 | 0.051 | 0.190 |
| APG eta 0 | 0.116 | 0.036 | 0.035 | 0.022 | 0.022 | 0.807 | 0.092 | 0.049 | 0.206 |
| FDG | 0.111 | 0.041 | 0.034 | 0.029 | 0.029 | 0.838 | 0.075 | 0.058 | 0.210 |
| reals | 0.034 | 0.035 | 0.035 | 0.027 | 0.032 | 0.790 | 0.068 | - | - |

Three hypotheses, each tied to a column:

* **Guidance commits edges.** Small steps fall and big steps rise monotonically toward the reals' shares: guidance
  removes the conditional-mean ramp grain, the "between two drawings" average the truncation argument predicts.
  The small-step share saturates at about 0.094, still 2.8x the reals'. **Guidance alone cannot remove the
  remaining grain**; the local flatten (§ 14ki) takes the same bin 0.114 -> 0.013. The two are complements,
  not alternatives.
* **Past 4.5/9 it overshoots value.** L range is 0.855 at 4.5/9 and 0.906 at 6/12, against the reals' 0.790,
  and isolated pixels rise again. That is Chidambaram's leaving-the-support regime, and it is where the pixel
  critic turns.
* **APG fails because its parallel component is the value structure too.** It cuts L range 0.855 -> 0.807 and
  keeps chroma at 0.092. On big scenes the parallel gain is contrast that the reals have, and the chroma excess
  sits mostly in the orthogonal part. FDG's 1.3 on the high band adds edges and isolated pixels.

## Methods: what the last days' comparisons were worth, and what changed

**The critic's seed was as large as the effects.** On identical 4.5/9 samples the pixel critic read 0.515,
0.582, 0.515, 0.525 and 0.555 across seeds 0-4: mean 0.538, SD about 0.03. Every arm trained one critic on one
seed and was compared by two unpaired intervals that both carried that noise. So these conclusions from the
last days were within one critic seed and are not results until re-read: STEP's second hour, DDO round 2, the
simple recipe, FDG against 4.5/9, and the 0.515 -> 0.597 APG gap. The large gaps stand: 6/12 against 4.5/9
(0.17), 1.5/3 against 4.5/9 (0.32), and apg0c's 0.18.

Four changes, all in `probes/bench.py` and `probes/iris_palsample.py` (92061ab):

1. **`pixel_ens`**: the pixel AUC of a 5-seed critic ensemble (`CRITIC_SEEDS`), reported next to the old
   single critic.
2. **`bench.py --diff BASE DIR...`**: a paired bootstrap on the stored per-sample scores (`scores.npz`). Fakes
   and reals are resampled with the same indices for both arms, so what they share cancels. It pairs by
   prompt, and the arms share prompts and noise.
3. **A reseed of the best arm is the null.** 4.5/9 at seed 1 (`chain_guide2.sh`) measures how far a fresh noise
   draw alone moves every column. An arm whose `--diff` gap is inside that gap is not different.
4. **Finish arms run on the CPU.** `samples.npz` stores `raw_<arm>`, the image before Potts and CHROMA, so a
   post-process arm (CHROMA, Potts, flatten) is a CPU job on stored samples and no longer a 45-minute
   re-draw. The CHROMA 1 control was moved off the card this way (`chroma_scale.py` x1.25 on 4.5/9). It is
   approximate, since Potts ran before the patch.

Two smaller lessons. A waiter that watches a log line hangs forever once its writer is stopped, so the chains
now wait on output files. The palsample job uses about eight cores on 0-19 while the card is full, which slows
CPU scoring on 8-19; scoring now runs serially in one script.

## What it changes for the student

* **The KD target is the guided Iris**, at the best ratio (KD_CFG 4.5, KD_STYLE_CFG 9), rebuilt with the DDO r1
  LoRA before the KD stage. DMD2 (2405.14867) does the same: its real score is the teacher *with* CFG (1.75 on
  SD1.5, 8 on SDXL) at a fixed scale, and it names variable guidance as future work. A fixed scale is what we
  have.
* **The student's adversarial stage is DMD2's GAN on reals** (weight 1e-3 to 3e-3, stage 2 at a lower LR). The
  critic is trained online on the student's own output, so it does not have DDO's problem (§ 14kj).
* **The flatten belongs in the finish, not in the target.** Guidance leaves the small-step grain at 2.8x the
  reals', so the KD target carries it. Either the student learns it and the finish removes it, or the KD
  cache stores flattened targets. The second bakes a post-process into the weights. It is the cheaper
  deploy, and it is only worth trying once the flatten's `--diff` against 4.5/9 is clear.
* **Guidance baking** (model-guidance, GFT) moves to the student: it was to cut Iris's three forwards, and the
  student distils a guided target, which makes it guidance-free already.

## Queue after this reading

1. chain-cfg2: stopped after 6/12 (past the peak).
2. chain-guide (running): 4.5/9, APG eta 0 at both CHROMA values, FDG and CFG_T are done; the knob-apart arms
   4.5/6 and 3/9 finish it.
3. On the CPU, beside it: CHROMA 1 and 0.9 on 4.5/9's samples, the flatten at 4.5/9, and `pixel_ens` plus
   `scores.npz` for every guidance arm (`scratchpad/cpu_guide.sh`). Then `--diff` against 4.5/9.
4. `chain_guide2.sh`: the 4.5/9 reseed (about 45 min of card). It replaced the CHROMA 1 GPU arm, which the CPU
   now answers. It is the null for every gap above.
5. The corpus student pretrain (`chain_corpus.sh`, 48 h), unchanged. It trains on reals with REPA, so nothing
   above moves it.
6. Before the KD stage: rebuild the KD cache at KD_CFG 4.5 / KD_STYLE_CFG 9 with the DDO r1 LoRA, and set
   deploy to the winner of step 3.
7. The sded2 diagnostic, below the corpus run.
