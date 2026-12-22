# Coarse to fine, part 2: G10 to G10f: flow on the 2 px map (2026-11-11 - 11-12)

part 1 of [Coarse to fine, part 2: G10 to G10f: flow on the 2 px map (2026-11-11 - 11-12)](../2-g10-to-g10f.md) · next:
[Coarse to fine, part 2: G10 to G10f: flow on the 2 px map (2026-11-11 - 11-12), part
2](02-coarse-to-fine-part-2-g10-to-g10f-flow-on-the-2-px.md)

**G10, ready behind it** (`scratchpad/g10_flow.py`, `scratchpad/g10.sh`, out `scratchpad/g10/`): the 2 px
two-token map drawn whole by flow matching (a 64x64 DiT, patch 2, about 20M, caption and palette in, one in ten
unconditioned for guidance), each token as analog bits (band as a scalar, two slot bits, a uniform flag for b),
snapped to the palette; G9's last hop finishes it. The case for it: G9 draws the detail from a real 2 px map and
fails only to invent structure; Iris invents structure and fails at 2 px on speckle. Expect the 2 px mixed share
within 0.05 of the reals' 0.377 and DINO under Iris's 0.895; under 0.85 makes it the line. Speckle again (mixed
above 0.45) says snapping a continuous draw is the fault and the flag needs a sharper decoder or a discrete
last few steps; objects garbled says the 2 px map is no easier to draw whole than by hops.

**G10 result** (90 min, 15.3M, held-out flow loss 0.417 / 0.338 / 0.314 at 10 / 40 / 90 min, still falling): **no
objects at all.** The 2 px maps are colour fields and texture in the real's palette (`scratchpad/g10/sheet.png`), and
guidance barely moves them. Suite (probes/gen_metrics.py), cfg 1 / 2 / 3: FD32 55.7 / 53.7 / 50.5 (floor 7.9, Iris +
G9 9.1), recall 0.00 / 0.04 / 0.00, `cap_r1` 0.03 / 0.02 / 0.02 against the reals' 0.45 (chance 0.008), `cap_cos`
-0.075 at every scale, mixed share 0.32-0.34 against the reals' 0.41. The caption is nearly unused and the layout
is not formed. That is the state of a flow model early in training, so one checkpoint does not kill it (the
stop rule above): **G10 long** resumes its weights for 3 h more with the cheap suite every 30 min
(`scratchpad/queue1.sh`, out `scratchpad/g10long/`). Expect FD32 to fall to 30-40 and `cap_r1` past 0.05 by its end;
keep going overnight if FD32 falls more than 5% an eval, stop on two flat evals, and if `cap_cos` stays at -0.075
the conditioning path is the fault (pooled text added to every token is weak; cross-attention next).

**G9 best-of-8** (todo 195's gate, `scratchpad/g9_bon.py`, G9 from the real 4 px map at T 0.9, a DINO critic
cross-fitted on the other half of the bench): DINO AUC 0.985 for draw 0, **0.972** for the critic's pick, 0.995 for its
worst; the named stats 0.441 / 0.448 / 0.416, flat. The critic's score varies within one real's eight draws by a third
as much as across reals (0.325). So the critic does rank draws, and its pick is not reward hacking: the stats it never
saw stay put. But eight draws buy only 0.013 of AUC from 0.985, so a policy gradient at small KL would move G9 from 4
px about as little by that yardstick. **Graded, it is more** (suite, CPU): FD32 16.0 -> **11.6** for the pick, 20.1 for
the worst, margin 9.8 -> 9.2, with `stat_gap` 0.066 / 0.069, `cooc_tv` 0.035 / 0.037 and `cap_r1` 0.24 / 0.25 flat. FD32
is DINO's space, as the critic is, so this is not yet independent evidence; the pixel judge on the pick is the check
that is. A 28% FD32 cut from selection alone says the critic's direction is worth a policy gradient once a whole-draw
model (G10b) exists to apply it to.

**Weak-point checks** (2026-11-11, `scratchpad/weak_checks.py`, CPU):
* **The crop loses a third of the caption, and G10's right-angle turns lose another third.** SigLIP R@1 of the
  caption among the 128 bench scenes: whole scene 0.688, centre 128 crop 0.477, random 128 crop 0.484, that crop turned
  0.297 (cos 0.172 / 0.155 / 0.149 / 0.132). A turn is inside the medium for a local model, but three in four of G10's
  training scenes had their sky on a side, so it learned that a layout points any way.
* **G10 does not read the caption at all.** Held-out flow loss on 64 crops: caption 0.2521, *another scene's* caption
  0.2522, no condition 0.2546 (turned crops 0.2548 / 0.2548 / 0.2572). The whole condition gain is the palette's
  presence vector; the caption's is 0.0001, a twenty-fifth of it.
* **A token carries little colour.** The mean resultant length of one token's hue across scenes (chromatic colours,
  pals.npy) is median 0.357, where 1 is one hue and 0 any hue. "Slot 1 at band 9" is not a colour, so neither the
  caption nor the model can tie "red" to a token, while each scene's real Oklab per token sits unused in `pals.npy`.

**G10b** (owner's picks, `scratchpad/g10b_flow.py`, `scratchpad/queue2.sh`, out `scratchpad/g10b/`; G10 long stopped at
~25 min for it): every fault above, fixed at once. Upright crops (mirror only). A 256 canvas, which holds the whole of
74% of scenes; a smaller scene sits top-left under an un-noised "inside" channel, and the loss reads only inside (69%
of held-out cells). Cross-attention to SigLIP's 64 word states and to the 64 palette tokens with their real Oklab. Each
cell drawn as colour - (L, a, b) of a and of b, a and b x4, plus the uniform flag - and snapped to the nearest palette
colour, which round-trips real maps exactly. Patch 4 keeps G10's 1,024 tokens; 20.5M params; batch 32, because 64 needs
12.3 GB. Bench: the drawn map's centre 64 cells inside the scene through G9's last hop, so the suite reads it beside
every row above. Each eval prints the held-out loss with a shuffled caption beside it, G10's blind spot.
Expect: a shuffled-caption gap above 0.002 at the first eval and growing (if it stays at 0, the text path is broken,
not weak); `cap_r1` past 0.05 and FD32 under 40 by 3 h. If the caption is read but layout still does not form, the next
step is longer training at this setup; if it is not read, check caption-row alignment before anything else.

G10b's first eval (10 min): held-out 0.2917, shuffled caption 0.2923, a gap of 0.0006 - six times G10's at 90 min,
under the 0.002 expected. Its captions are aligned (128 random training scenes filled from `pals.npy`: own-caption
R@1 0.664, shifted by one 0.000, as the bench's whole scenes' 0.688), so the path is weak early, not broken. FD32
60.9, `cap_r1` 0.016: no layout yet, as G10 at 10 min.
40 min: held-out 0.2115 (shuffled 0.2119), FD32 52.8 (G10 needed 90 min for ~55), `cooc_tv` 0.222, `cap_r1` 0.016,
`stat_gap` 1.14 with `edge` the worst stat. Faster to the same no-layout state; the caption still moves nothing.
70 min: held-out 0.2052 (shuffled 0.2056), FD32 49.3 (-7%), named AUC 0.861, `cap_r1` 0.031 (twice 40 min's, the
reals' 0.453), `edge` still the worst stat at 1.10.
100 min: held-out 0.1795 (shuffled 0.1802), `stat_gap` 1.10 -> **0.41** (worst now `soft`), named AUC 0.766, but FD32
48.3 (-2%) and `cap_r1` 0.031 flat. Local statistics are being learned, layout and caption are not. If the bench at
cfg 2 keeps `cap_r1` near 0.03, layout from the caption alone is out of reach at 50k scenes and this budget, and the
layout should come from Iris (FD32 9.1, the only whole draw with objects) with G10b-style local finishing.
130 min: held-out 0.1714 (shuffled 0.1719), FD32 46.2, `stat_gap` 0.45 (`edge`), named 0.771, `cooc_tv` 0.248,
`cap_r1` 0.039. FD32 creeps (-4%), the caption gap stays 0.0005 of the loss.
160 min: held-out 0.1701 (shuffled 0.1706), FD32 46.8, `stat_gap` 1.19 (`edge`, back from 0.45), named 0.858,
`cooc_tv` 0.218 (best yet), `cap_r1` 0.047. The loss still falls while the sample metrics swing either way between
evals: raw-weight noise, the case for the EMA below. Still improving, a different part each
eval, so (owner) a 6 h continuation was queued, then dropped for G10c below once a read of G10b against DiT's recipe
found four structural faults worth more than three more hours of the same design.
180 min (end): held-out 0.1698 (shuffled 0.1703), FD32 48.0. Bench, 128 scenes, best.pt (raw weights):

| cfg | FD32 | stat_gap (worst) | named | cooc_tv | cap_r1 | DINO / SigLIP / pixel AUC | precision | recall | coverage |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 48.0 | 0.89 (edge) | 0.815 | 0.228 | 0.031 | 1.000 / 1.000 / 0.999 | 0.609 | 0.156 | 0.203 |
| 2 | 43.2 | 0.87 (edge) | 0.837 | 0.197 | 0.062 | 1.000 / 0.999 / 0.999 | 0.547 | 0.086 | 0.203 |

Guidance helps every distance (FD32 -10%, `cooc_tv` -14%, `cap_r1` twice) at half the recall, the usual trade. It
does not close anything: every judge still separates draws from reals near perfectly, and the plateau since 130 min
(46.2 -> 48.0) is what G10c's fixes are meant to break.

**Iris's layout, G10b's detail** (owner, 2026-11-12; `scratchpad/g10b_sdedit.py`, `scratchpad/queue3.sh` after G10b's
bench): layout from scratch at 50k scenes and ~1.3M samples seen is expected to fail - GANs and diffusion models learn
local statistics first and objects last, and DiT reaches objects on ImageNet after ~100M samples - so the full corpus
is the later lever. First, SDEdit: each Iris bench draw's 2 px map in its own palette, noised to flow time T0 (1, 0.9,
0.8, 0.6, 0.4) and carried to 1 by G10b under its caption, then G9's last hop on the centre 128. T0 1 is the control
(should repeat Iris + G9: FD32 9.1, named 0.73, `cooc_tv` 0.217, pixel 0.93). Expect T0 0.8-0.9 to keep FD32 near 9-12
while `cooc_tv`, named AUC and the pixel judge fall, and T0 0.4 to drift toward G10b's own FD32 (~45). If a T0 cuts
the local tells at flat FD32, Iris + G10b is the new best whole draw, and the next step is G10b trained as a refiner
(noise only up to that T0) and then on the full corpus. If no T0 cuts them, G10b's local statistics are no better than
Iris's in Iris's layouts, and the full corpus comes first.

**G10c: G10b with its structural faults fixed** (owner, 2026-11-12; `scratchpad/g10c_flow.py`, `scratchpad/queue5.sh`
after the Iris SDEdit on G10b). Read against DiT, G10b had four faults:
* **It almost never trained where layout is decided.** A flat 128x128-cell canvas keeps its layout visible under most
  of the noise: a 16x16-cell block average reads it from t ~0.06 (data fraction), where G10b's logit-normal sampling
  put 0.3% of its steps and its 50-step sampler 3 steps. SD3's resolution shift (3) puts 4.8% there; the sampler's grid
  is shifted alike. This fits local stats learned and layout not.
* **The caption was mostly padding, and one sentence.** G10b read only qwen3-vl's title: median 10 SigLIP tokens
  (p90 16), padded to 64 and unmasked; absent palette slots were zeros that still took attention. Now masked, with a
  learned null token as the one key a dropped condition attends to. And the whole caption (owner): Iris's
  `pad.gen.captions.parts`. That is the title, qwen3-vl's view/colour line, florence2's description where it agrees
  with the title, the noun head's tags ("It shows sky, mountain, sunset, ..."), and the author's title. Each part is
  dropped per visit at Iris's rates. Every part raised retrieval of its own image (§ 14kp), and florence2 is the one
  that names where things are ("in the foreground", "on the left"). Each part is its own 64-token SigLIP window, as
  SigLIP was trained; florence2 (median 494 characters) is split at a sentence into two. The bench reads every part
  with no drops: 5.0 parts a scene, against 2.8 a training visit.
* **The noise level reached the network once, at its input.** Now DiT's adaLN-Zero blocks (DiT's ablation: FID 43
  against 54 cross-attention, 70 in-context), cross-attention between attention and MLP as PixArt has it.
* **Nothing taught object structure.** REPA (Yu et al. 2024, 17.5x faster to DiT's FID): block 3's tokens through an
  MLP, 2x2 pooled, aligned by cosine to DINOv3 ViT-B/16's patch features of the clean canvas (each token in its scene's
  own Oklab, outside mid grey), weight 0.5, full on the noisy half of t and fading to 0 at the clean end (owner:
  layout is decided under noise; near the end the input already shows the clean scene). Under shift 3, 86% of
  steps are at t <= 0.5 already, so the mean weight is 0.97: the weighting takes alignment off the clean end and
  changes little else. DINOv3-B and not the suite's DINOv2-S, so the model is not trained in the
  feature space that grades it; v3-B/16 reads the 256 canvas as 16x16 patches with no resize.

27.9M params (G10b 20.5M; adaLN is the difference), plus a 2.2M training-only projector. EMA 0.9999 and constant LR from
the start. 3 h on G10b's clock, so every eval row compares at equal train time; each logs raw and EMA.
Expect: FD32 well under G10b's at equal time (G10b 52.8 / 46.2 at 40 / 130 min) - if layout is what the four
fixes unlock, under 35 by 3 h; the shuffled-caption gap above G10b's 0.0005 and `cap_r1` above its 0.04; local stats
(stat_gap, cooc_tv) no worse. If FD32 falls and the caption still does not count, the caption cannot steer a
layout even whole, and the next lever is the corpus; if FD32 does not fall either, the limit is
data (50k scenes) and the full corpus comes first. Then the Iris SDEdit sweep reruns on G10c.
Rate: 2.45 steps/s against G10b's 3.9 (~26k steps in 3 h, not 42k). py-spy puts 26% of a step in the SigLIP text
tower (bf16 already) on ~3 caption windows a scene, the rest in adaLN and REPA's DINO forward. A cache of the
encoded windows (~14 GB on disk at their unpadded length) would take that quarter back; it is built only if the
caption earns its place. Held-out flow loss is not comparable with G10b's: the shift weights it to noisier t.
10 min (raw): FD32 55.9 (G10b 60.9 at 10 min), `cap_r1` 0.016. EMA 0.9999 is still mostly the init at 2k steps.
40 min: raw FD32 48.9 (G10b 52.8 at 40 min, 48.0 at its 180 min end), `cap_r1` 0.047 (G10b 0.016), the
shuffled-caption gap 0.0017 (G10b 0.0004): ahead on all three, and the caption counts four times as much. EMA:
FD32 58.2, useless - 0.9999 is a 10k-step horizon and still 55% the init at 6k steps, 7% at the run's end. So the
bench and SDEdit read the raw weights (`weights()`), and the next run's EMA warms up (decay min(0.9999,
(1 + n) / (10 + n))) or uses 0.999.
70 min (raw): FD32 45.4 (G10b 49.3 at 70 min; below G10b's best, 46.2), `cap_r1` 0.031, shuffled gap 0.0015,
`stat_gap` 1.27 (`edge`). 55.9 -> 48.9 -> 45.4 per doubling-ish of time is ~8% a step: on that line 3 h ends near
41, short of the 35 that would say layout unlocked. If so, the fixes are a constant ~10% over G10b and not a new
regime, and the next levers are data (the corpus) and Iris's layout (the SDEdit sweeps behind this run).
100 min (raw): FD32 49.5, back up from 45.4, while held-out loss fell 0.2383 -> 0.2270: raw weights swing ~3
FD32 between evals, so G10c sits in a 45-50 band, the plateau G10b reached later.
130 min (raw): **FD32 38.0** (G10b 46.2 at 130 min), `stat_gap` 0.43 with `run_px` now the worst stat (edge is
no longer), named 0.789, `cooc_tv` 0.212, `cap_r1` 0.016. Eight below the 45-50 band, more than the ~3 the raw
weights swing: the first eval of either run under 45, and on the "under 35 by 3 h" line if it holds.
160 min (raw): FD32 44.8 - it did not hold. Held-out loss rose with it (0.2157 -> 0.2221) on a fixed eval set and
fixed noise, so the raw weights themselves wander: at a constant 3e-4 they swing ~0.007 in loss and ~7 FD32 between
evals, and 38.0 was the low end of that swing, not a step. The shuffled gap is the widest yet (0.0025). best.pt is
chosen on the EMA's loss, so the 130-min raw weights were overwritten at 160. The next run either decays the LR
over its last fifth or has an EMA that works at this length (warmup, or 0.999), and selects on the weights it
benches.
180 min (end): raw FD32 46.1, held-out 0.2137 (best of the run, shuffled 0.2157); EMA 49.8. Bench, raw weights:

| cfg | FD32 | stat_gap (worst) | named | cooc_tv | cap_r1 | DINO / SigLIP / pixel AUC | precision | recall | coverage |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 46.2 | 0.99 (edge) | 0.881 | 0.224 | 0.047 | 1.000 / 1.000 / 1.000 | 0.469 | 0.117 | 0.211 |
| 2 | 43.1 | 1.13 (edge) | 0.906 | 0.234 | 0.039 | 1.000 / 1.000 / 1.000 | 0.406 | 0.055 | 0.203 |

On the numbers G10c ties G10b (43.1 against 43.2 at cfg 2), and the "under 35" expectation failed. The sheet
(`scratchpad/g10c/sheet.png`) says more than the numbers: G10c draws a coarse layout G10b did not - a horizon with a
sky band over dark ground, a figure-shaped mass in the middle of the pigeon's frame, upright masses in the throne
room - and fills it with speckle, where G10b drew flat colour fields. Layout has begun; the texture inside it is
now the tell, and FD32 reads the texture.
The in-between gate (TODO 196) agrees: G10c's in-between tones 0.0580 (cfg 1) and 0.0634 (cfg 2) against the reals'
0.0471; the excess at cfg 2 is +0.0163 [+0.0048, +0.0263], +35% of the reals' rate with the lower bound above 0,
and at cfg 1 +0.0109 [-0.0018, +0.0221]. As the flow learned to put structure in, its MSE mean between colours
started to show, and guidance makes it worse - the head's case, now booked.
Waiting behind G10c: the palette-probability head (TODO 196). Its gate on G10b's bench (`probes/inbetween.py`):
in-between tones 0.0506 against the reals' 0.0471, excess +0.0035 [-0.0088, +0.0140], at most +30% of the reals'
rate. The snap is not what keeps the judges at 1.0; the gate reruns on G10c's bench.
What the judges see (`scratchpad/g10b/sheet.png`, cfg 1 and 2 under 8 reals): each draw has its scene's palette
and roughly its colour masses (warm sky over dark ground, a green field), and nothing else - no object, no contour,
no flat region with a clean edge, and the 4x4-cell patch grid shows as streaks. This is not a fine-detail gap that
a better snap or a better finish closes; the draws are texture fields in the right colours, which is why every
judge sits at 1.0 while the colour statistics are near. Layout is the whole gap, and 3 h of a 20-28M flow over
16k cells does not reach it; Iris (25 h) does.

**Iris SDEdit through G10c** (`FLOW=g10c_flow scratchpad/g10b_sdedit.py`, raw weights, G10c's shifted grid from T0):

| T0 | FD32 | stat_gap (worst) | named | cooc_tv | cap_r1 | DINO / SigLIP / pixel AUC | recall | coverage |
|---|---|---|---|---|---|---|---|---|
| 1.0 (control) | 9.13 | 0.35 (run_px) | 0.716 | 0.212 | 0.414 | 0.937 / 0.850 / 0.934 | 0.883 | 0.898 |
| 0.9 | 9.36 | 1.00 (soft) | 0.848 | 0.238 | 0.422 | 0.952 / 0.907 / 0.957 | 0.898 | 0.898 |
| 0.8 | 11.17 | 1.04 (soft) | 0.883 | 0.250 | 0.414 | 0.987 / 0.968 / 0.982 | 0.820 | 0.875 |
| 0.6 | 18.99 | 0.84 (soft) | 0.874 | 0.259 | 0.266 | 0.999 / 0.996 / 0.996 | 0.672 | 0.602 |
| 0.4 | 29.51 | 0.80 (soft) | 0.885 | 0.253 | 0.164 | 1.000 / 1.000 / 0.999 | 0.320 | 0.547 |

The control repeats Iris + G9 (9.13 against 9.1), so the placement is right. Every T0 below it is worse on every
judge, monotonically, and the expectation (local tells fall at T0 0.8-0.9) failed: the first 10% of G10c's path
already lifts the named judge 0.72 -> 0.85 and puts `soft` (anti-aliased-looking edges) at the top of the stat gap.
G10c's local statistics are worse than Iris's, not better, so it cannot be Iris's finisher; it adds its in-between
tones (TODO 196) where Iris had none. Iris + G9 stays the best whole draw. The same sweep on G10b was stopped at its
first T0: G10b's
local statistics are no closer than G10c's, so it could not change the next step.

**G10d: G10c with the palette-probability head** (TODO 196; `HEAD=1 EMA=0.999 BATCH=24 scratchpad/g10c_flow.py`,
`scratchpad/queue7.sh`). Each cell's output is logits over its scene's present slots for a and over slots + U for b,
trained by cross-entropy inside the scene; the sampler's velocity is (E[x1] - x) / (1 - t), and the last step (t > 0.9)
takes the argmax's own colour, so nothing is snapped from a mean. EMA 0.999 replaces 0.9999 (7% init at 3 h) and is
what bench draws from. Batch 24, not 32: the logits are 129 a cell, and 32 peaked 11.5 GB beside the suite (24: 9.7).
3 h on G10c's clock. Expect the in-between rate to fall to the reals' (excess CI covering 0 at cfg 2) and `soft` to
leave the top of the stat gap; FD32 under G10c's 43.1 at cfg 2 if the speckle is the in-between tones, flat if the
speckle is wrong-but-real colours placed at random. Next: if FD32 falls, G10d is the base for the corpus run (all live
scenes, not 50k) and for longer training; if only the gate moves, the texture is placement, and the levers are data
and length, not the output.


G10d at 10 min (step 1,950): raw FD32 79.7 (stat_gap 1.56, cooc_tv 0.415), held-out CE 1.895 against 1.912 under a
shuffled caption; EMA FD32 69.6. G10c at 10 min was 55.9 raw, so the head starts behind. Owner's call: no long run on
it before the review below is fixed; G10d is stopped for G10e once G10e's data is built.

**What could still stop G10d learning the data** (a read of the whole run, 2026-11-12; owner kept the constant LR, and
the palette floor, the whole-scene bench and the G9 hop for later):

1. *The head's slots are not colours.* A slot is "the n-th commonest hue at this lightness band", and one slot's hue
   has a mean resultant length of 0.357 across scenes: the out layer's row for slot k means a different colour in
   every scene, so the trunk has to look up where this scene keeps its green before it can say "green".
2. *One Linear writes each 4x4 patch alone.* Neighbouring patches never see each other's output, and both G10c's and
   G10b's sheets show the patch grid as streaks.
3. *Every step guesses x1 from scratch.* Nothing carries the previous step's estimate, so the 50-step sampler re-derives
   the layout at each one.
4. *A window does not know where it is.* 42% of the training scenes are over 256 a side and 31% of their pixels are
   never in one window. A random window was trained under the whole scene's caption with no say which part it was.
5. *51k scenes.* At taste >= 3.0 the same gates give 146k.

**G10e** (`scratchpad/g10e_flow.py`, `scratchpad/queue8.sh`) answers each one:

1. A pointer head: each cell gives a 64-d query for a and one for b, dotted with its scene's own palette entries (the
   embedding cross-attention already reads, through an MLP), plus a U logit.
2. Two 3x3 convs, residual and zero-init, over the unpatchified cells before the pointer.
3. Self-conditioning (Bit Diffusion; Chen et al. 2023): on half the steps a no-grad first pass's E[x1] is the input's
   seven extra channels, and the sampler feeds each step's own. The held-out loss is read self-conditioned.
4. SDXL's crop conditioning: the window's top and left as shares of the scene and the scene's h and w over 512,
   Fourier features into a zero-init Linear added to adaLN's condition. The bench asks for the centre window.
5. 145,945 scenes at taste >= 3.0 (`scratchpad/g10e_data.py`), the taste score a fifth condition, the bench drawn at
   each row's own score.
