# 180. DUO: the scene LoRA against two live critics, trained while its hourly benches improve

* **Status quo** - hour 11 (2026-10-31, step 6,063): pixel C2ST 0.598 (+0.003 [-0.045, +0.050] against DDO r1),
  SigLIP 0.632 (-0.136 [-0.184, -0.090]), R@1 0.898, DINO 0.951. Hour 12 on is ADT_DEPLOY: the rollout is deploy's
  own draw, at ~25 s/step (~145 steps/h against 240), so hours are compared by step. No overfitting: draws are no
  nearer the training set than held-out reals (+0.005 [-0.003, +0.013], duo_memo), and no critic separates training
  from held-out reals (AUC <= ~0.63, duo_critfit). The open problem is that **both critics sit above DUO_ACC's 0.8
  and stay frozen**: SigLIP's heads are bit-identical across 5-7 h and 10-11 h, and the generator does not catch
  them up. Next: a frozen-critic sample test (~200 G steps; does accuracy on fresh draws fall?) to tell a weak pull
  from a blocked path. Also queued: NCOL_SCALE 0.8 / RICH 128 against hour 12 (draws fill 60% of budgets exactly).
  Hour 12 (first ADT_DEPLOY hour): acc_pix 0.829, the lowest segment but mostly in its first 40 steps when the fakes changed, acc_sig 0.871 in range. The frozen-critic test was dropped as the live run's own (no step over 0.8, full pull); the owner reads a flat SigLIP as possibly sequential (pixel tells first), so from hour 13 the log carries the critics' gradient directions (cos_ps, cos_sm, cos_pm) and the three-case rule in past-ddo.md decides between waiting and W_SIG.
  Prompt term W_TXT from hour 14: a hinge to the real's SigLIP2 image-title cosine (draws already sit level on average: -0.005 SigLIP, -0.003 CLIP B/32, CIs across 0), checked by CLIP B/32 in the hourly bench. Prompt-aware critic W_MAT from hour 15 (projection D on SigLIP pooled x the generator's caption states, relative to a wrong caption; log mat_r / acc_mat).
  Owner, 2026-10-31: no controller change (a lower ceiling, down-weighted live critics or a forced refresh are
  all patches); keep training and let the generator learn to beat the critics, with the frozen-critic test as the
  check that it can. Watch sheets (failure 2) hour to hour before deciding to skip or split them. The bench's
  neighbour-pairing gives 0.696 of its prompts a description with another subject (pigeon -> penguin), while
  training's PLAN has dropped those since hour 5; hour 12 on `scene128_retr_agree` measures how much of failure 3
  is the bench's prompts. The fresh qwen3-vl long descriptions (~4 h of card) remain the lever for what is left.
  Details are in past-ddo.md, hours 9-11.
  Hours 17/18/19 (resumed from h18, 2026-11-02): pixel 0.628/0.636/0.647, SigLIP 0.616/0.617/0.614, KID 0.009
  flat, named 0.801/0.782/0.733 (h19 vs DDO -0.127 [-0.176, -0.081]): realism flat since ~h15, prompt naming
  slipping. Tell census on h19 (`probes/tell_census.py`, linear/MLP AUC vs DDO's): colour 0.69/0.77 (0.83), lum
  0.65 (0.77), stats 0.66 (0.76), SigLIP 0.77 (0.91); unscored DINO 0.934. The colour tell is usage, not hue:
  reals give their top colour 0.295 of pixels (median) against h19's 0.202 and DDO's 0.144, and top-k shares plus
  entropy alone are 0.71 where the count alone is 0.59; saturation, luminance and contrast tie. Merging harder
  after the draw (TWIN 5 / 8 on h19's finished draws) ties both critics paired (pixel +0.007 [-0.029, +0.044] /
  -0.007 [-0.051, +0.036], SigLIP -0.006 [-0.013, +0.001]) and TWIN 8 halves dither prompt-following (rho 0.111 ->
  0.068), so the finish is not the lever; deploy keeps TWIN 3.
  Hour 20 paired against 19: pixel -0.008 [-0.049, +0.033], SigLIP +0.009 [-0.013, +0.031], named +0.002, R@1
  -0.008: flat within +-0.04 for a second hour (its absolute pixel 0.560 is the bench's resampling, not a gain).
  Dither prompt-following falls hour on hour, rho 0.247/0.222/0.111/0.011 over 17-20. So from hour 21 the run carries
  PixelDiT's critic review (`W_COL`, `W_FULL`, `PULL_CROPS`, `NCOL_CAP` 128; `scratchpad/iris_crit.sh`), read
  against hour 20.
* **Improvement** - SigLIP and pixel C2ST both inside the floor (bench256: pixel 0.430, SigLIP 0.475, +-0.05), DINO
  and orphan share held out as the gaming check, prompt cos not below deploy. Yardstick per hour: the bench row
  against deploy and against the previous hour. Keep training while it improves; if pixel holds flat through
  hours 3-4 with no skips, the pixel term's weight (lam_pix ~0.01-0.06 of MSE's gradient) is the next knob.
  Parity is read off the bench's fresh C2ST, never the live critics; `probes/duo_cycle.py` after each bench checks
  for forgotten tells (a later critic > 0.05 under an earlier one on that hour's fakes).
* **Code ready** - yes: `probes/iris_caption.py` `DUO=1 QUANT=int8`, driver `scratchpad/duo3.sh` (hourly draw +
  CPU bench, stops on `scratchpad/duo.stop`).
* **Time** - card: an hour per step plus a 38 min bf16 draw; running since 2026-10-30.

Write-up: docs/generation/past-ddo.md, "DUO's first two hours, and Iris's base in int8".

**Why dither-on-request faded (h17 -> h20, `probes/iris_dither_by_hour.py`).** Not lost dither -
uniform dither. Reals' dither share p50 0.0039 (16% over the 0.02 tag cut). h17/h18 drew too
little (p50 0.0008/0.0011, 5% tagged) but put it where asked (dithered prompts 0.0036 vs 0.0007,
5x). h19/h20 drew *more* than reals (p50 0.0056/0.0057, 17-19% tagged) and nearly everywhere
(0.0067 vs 0.0054 at h20, 1.2x). The critics found "too flat" and the cheapest answer was dither
on every draw, which the unconditional crop critic cannot object to. Fix if it persists: give a
critic the prompt's dither tag (projection term), so dither in the wrong place is a tell.

**Hour 21 (first with the critic review), paired on h20:** pixel +0.005 [-0.037, +0.050], siglip -0.020
[-0.046, +0.006], KID -0.001, named +0.019, R@1 +0.031 (0.906, the best yet), dither rho -0.030. Flat to
slightly better; training continues.

**No cycling: cross-play of frozen crop critics (`probes/iris_crossplay.py`).** AUC of bench reals vs each
hour's draws, per-image mean logit over 4 fixed 64-px crops:

| critic \ draws | 10 | 12 | 14 | 16 | 17 | 18 | 19 | 20 | 21 |
|---|---|---|---|---|---|---|---|---|---|
| h19 | 0.844 | 0.849 | 0.825 | 0.822 | 0.800 | 0.819 | 0.817 | 0.797 | 0.801 |
| h20 | 0.829 | 0.820 | 0.819 | 0.797 | 0.818 | 0.807 | 0.826 | 0.809 | 0.831 |
| h21 | 0.892 | 0.904 | 0.888 | 0.886 | 0.880 | 0.865 | 0.875 | 0.866 | 0.860 |

Every row falls or holds left to right; no old critic regains ground on new draws, so a frozen-critic panel
(Chekhov GAN) would buy nothing today. Critics up to h18 read ~0.5 or below on everything: they trained on batch
statistics (the Up4 BN bug), so they are unusable as referees. What the table does say: the live crop critic
separates deploy draws at **0.86**, far above the bench's own pixel column (~0.6), and 11 hours of training moved
h21's critic only 0.89 -> 0.86. Each new critic is stronger than the last faster than the generator improves. Its
surest-fake crops (`scratchpad/h21_crit_surest.png`) are all large warm gradients - skies, fire - drawn as many
near-identical shades in ragged, wobbling bands; the surest-real are flat-shaded hard-edged architecture and foliage.
That is the same failure as the dither texture above: a smooth gradient quantised, where an artist uses a few
clean bands and dithers between them.

**Hour 22, paired on h21:** pixel -0.007 [-0.047, +0.034], siglip +0.009 [-0.012, +0.031], KID -0.000, named
+0.018, R@1 +0.000, cos +0.001 [+0.000, +0.003]; DINO 0.929. Flat: the plateau runs h17 -> h22. Hour 23 on
(`scratchpad/iris_pix2.sh`) doubles W_PIX, the crop critic that still reads deploy draws at 0.86; lam_pix went
0.06-0.16 -> 0.44 on its first step.

**W_PIX 2 and TWIN do not move the crop critics.** Cross-play of frozen critics h20-h23 against draws h19-h23
(`scratchpad/iris_crossplay3.txt`): every row holds within ~0.02 across draws (h21: 0.867 / 0.871 / 0.867 / 0.872 /
0.872), so hour 23's doubled crop pull did not close the crop tell. Merging near-twin colours at deploy (TWIN 5, 8
on h19's draws) reads 0.867 / 0.866 / 0.865 to h21's critic: the tell is not near-duplicate shades as such.

**The live critics barely train, and the EMA hides the generator.** DUO_ACC skips a critic's steps above 0.8, and
the critics sit there most of the time, so the live critics are nearly frozen while their accuracy on fresh draws
rises: the generator is not out-running a fixed opponent. Separately, EMA 0.999 updated every 4th step is a
~1,000-step window, ~7 h at DUO's ~151 steps/h, so each hourly draw is mostly the weights of a working day ago
and a flat bench cannot tell "not learning" from "lagging". Hour 24's raw weights are drawn against its EMA
readout, and from hour 25 the run uses EMA 0.99 (~100 steps).

**The palette is most of the crop tell.** Re-snapping hour 23's draws onto the matched real's exact palette
(nearest Oklab colour, `probes/iris_palette_oracle.py`) drops h21's frozen crop critic from **0.866 to 0.696** and
h23's from 0.863 to 0.704 on the same images (`scratchpad/iris_crossplay_realpal.txt`), even though the real's hues often differ from the draw's (a pink mushroom, a grey whale). So
from hour 25 (`scratchpad/iris_palhead.sh`, branch dir `iris_scene_k2_duo_pal`) the palette is predicted end to
end. PAL_HEAD (owner, 2026-11-02) puts a head on the generator's own caption states (token- and layer-mean, the
vector W_MAT already uses). The head maps it to 128 colours, takes the prompt's colour budget from the front, and
projects the rollout onto them from T_FIT on, in place of the k-means fit. The critics' gradients reach the head
through that projection, weighted by the same adaptive lam as the LoRA's. A cover + foreign loss to the real
palettes of 32 chunk captions anchors it. Each hour is drawn twice on the same prompts and noise, with the fitted
palette (`s128_pal_<h>h`) and with the head's (`_head`), so `--diff` between them is the head's paired effect.
`probes/palette_predict.py` asks the same question offline from the stored caption vectors: how much of
global palette -> own k-means a caption closes.

**A caption predicts little of its image's palette** (`probes/palette_predict.py`, 59,998 gated images (57,998 train) from
`emb_text`, 2,000 held out, K = 16, Oklab x100 so ~dE). Cover, the pixel-weighted error of repainting the real image
in the predicted palette: own k-means 0.46, one global palette 5.73, a set head on the caption 4.94, the nearest
caption's palette 8.83, and a random image's 10.81. So the head closes **0.150 [0.128, 0.172]** of
global -> own, and the gain is mostly in foreign colours (6.37 against the global palette's 9.13). Any one real
artist's palette, the nearest caption's included, is worse than a generic spread. The oracle's 0.866 -> 0.696 used
the matched real's *exact* palette, which no prompt can supply. What PAL_HEAD can still win is a palette the
critics accept rather than the real's: a few clean ramps the drawing then adapts to, where k-means fits ragged
in-between shades to a soft x0. If the `_head` draws lose to the fitted ones, the next design reads the image as
well: the head proposes, and the projection refits to x0 at T_FIT from that start.

**The raw weights are much worse than their EMA: the EMA is not lag, it is the model.** Hour 24's `lora_raw`
drawn on the same bench (`s128_duo_24h_raw_retr_c3s6`) against its EMA 0.999 readout: pixel 0.766 against 0.614,
SigLIP **0.963** against 0.631, KID 0.081 against 0.011, R@1 0.688 against 0.906, dither rho -0.61 against +0.02.
The draws are noisy, washed out and smeared (`scratchpad/ema_vs_raw24.png`, EMA top, raw bottom). LR 1e-4 under
the adversarial terms keeps the raw LoRA jittering around a good mean that only the average reaches. That changes
what the critics have been doing. They train on the raw weights' rollouts, so their 0.8-0.95 accuracy and the
crop tell are read off a much worse model than the one benched. Their gradient is about the raw model's
artefacts, and the EMA gets it only after averaging. Hours 25+ (EMA 0.99) test the owner's question directly: if
a ~100-step average draws near the raw quality, the next lever is the raw model's noise, either a lower LR (raw
nearer its mean, so the critics judge what deploys) or critics fed the EMA's rollouts.

**PAL_HEAD hour 25: the anchor drowned the critics.** The critics reached the head scaled by the LoRA's adaptive
lam, which came out at 0.015-0.28 of the anchor's gradient norm (`pal_adv_g`), so hour 25's head is close to a
plain caption -> real-palette regressor. From hour 26 PAL_ADV fixes the critics' summed pull at 1x the anchor's.

**EMA 0.99 is worse: back to 0.999 from hour 26.** Hour 25's fitted-palette draws (`s128_pal_25h_retr_c3s6`, EMA
0.99, about 100 steps) against hour 24's 0.999 readout: pixel 0.616 against 0.614, SigLIP **0.760** against 0.631,
KID 0.015 against 0.011, R@1 0.883 against 0.906, DINO 0.953 against 0.910, prompt cos 0.2980 against 0.3014. A short
average lands between the raw weights and the long one, so the faster EMA buys nothing the critics see (they train on
the raw rollouts either way) and costs the readout. Hour 26 on (`scratchpad/iris_palhead2.sh`) restarts the EMA from
hour 24's 0.999 average. The critics' live accuracy dipped mid-hour 25 (pix 0.80 -> 0.68, col 0.76 -> 0.59, about 70
steps after the head began changing the fakes' palettes) and ended above hour 24 (pix 0.88, mat 0.90, full 0.88).
SigLIP held at 0.95-0.96 throughout.

**Hour 25's head palette loses: it drops the accents.** `_head` against the fitted palette on the same prompts and
noise: pixel **+0.141 [+0.055, +0.223]**, SigLIP -0.011 [-0.055, +0.030], named +0.057 [+0.012, +0.105], R@1 +0.000.
The colour counts match (p50 29 each), but the hues do not: the mushroom's red, the penguin's yellow and the
octopus's green all draw grey (`scratchpad/head_vs_fit25.png`, fit on top). Two causes. The head saw ~5,000
captions in the hour, against the offline probe's 8 x 58,000. And the budget was cut from the front of 128 slots
initialised biggest cluster first, so the commonest greys always made the cut. From hour 27 the head's 128 colours
are candidates and the drawing picks its n (`iris_palsample.pick`): k-means on x0 at T_FIT, each centre paired
one-to-one with its nearest candidate. The colours stay the head's and keep their gradient. The anchor becomes
cover only, over all 128, since an unused candidate is spare rather than foreign. Hour 26 trained the prefix
version, but its `_head` draws already pick.

**Hour 26 is the best fitted draw yet; the picked head still loses.** Fitted palette: pixel **0.583** (hour 24's
EMA 0.614), SigLIP 0.625, KID 0.011, dither rho 0.017, DINO AUC 0.912 [0.875, 0.946], prompt cos 0.3026 against reals'
0.3069, with draw - real -0.0043 [-0.0122, +0.0030] now spanning zero. Prompt R@1 is 0.570 (hour 25: 0.492).
The `_head` arm picked its n colours from the 128 candidates and still scored pixel **+0.218 [+0.140, +0.295]**
against the fitted palette (paired), SigLIP +0.012 [-0.016, +0.041], named +0.031 [-0.010, +0.072]. Picking did not
remove the loss (hour 25's prefix lost by +0.141). Side by side (`scratchpad/head_vs_fit26.png`) the head's colours
are muted: the mushroom's red fades, a green ground turns olive, a teal sea turns grey. Hour 26's head was trained with the
prefix, so it never needed spare hues. Hour 27, the first hour trained with pick, decides it.

**Hour 27, the first hour trained with pick, closes most of the head's gap.** Head against fitted, paired: pixel
**+0.041 [-0.016, +0.093]** (hour 26: +0.218), SigLIP +0.018 [+0.001, +0.035], named +0.023 [-0.023, +0.070].
Raw scores: head pixel 0.618, SigLIP 0.645, KID 0.009; fitted pixel 0.604, SigLIP 0.627, KID 0.010, DINO AUC 0.888
[0.848, 0.926], prompt cos 0.3022 (draw - real -0.0047 [-0.0122, +0.0022]). The fitted arm's pixel moved 0.583 ->
0.604 from hour 26, inside what the CNN's seed alone moves it (§ 14kk). The head's dither rho is 0.193 against 0.047
(bench's `dither` is the Spearman rho of the draw's dither against its own real's, higher is better). The head is still training while the gap closes; the bar is a tie on pixel and SigLIP.

**Fallback if the head's gap stops closing (owner, 2026-11-03): refine the palette with the drawing.** The head
proposes a set, and at each denoising step the palette moves a little toward the current x0, while x0 is projected
onto the current palette. Palette and image then settle together, and a detail added late can bring in the new
colour it needs. Today the colours are chosen once, at T_FIT. Tried only after the current training stops improving.

**Hour 28: the head ties on SigLIP; its pixel gap has stopped closing.** Head against fitted, paired: pixel
**+0.057 [+0.007, +0.106]** (hour 27 +0.041, hour 26 +0.218), SigLIP **+0.003 [-0.016, +0.022]** (hour 27 +0.018),
named -0.015 [-0.061, +0.033]. The single-CNN pixel column has the head ahead (0.578 against 0.605), the opposite
sign, which is why the paired diff is the number (§ 14kk). The head's dither rho is 0.177 against 0.024. Fitted
arm: SigLIP 0.619, KID 0.009, prompt cos 0.3009, R@1 0.531 (head 0.477). If hour 29 does not close pixel either,
the owner's per-step palette refinement above is next.

**Hour 29: the head ties the fitted palette on both critics.** Paired: pixel **+0.017 [-0.035, +0.067]**, SigLIP
**+0.003 [-0.016, +0.020]**, named -0.016 [-0.061, +0.026]. Pixel's bound is a third of hour 26's +0.218 gap, and
SigLIP's is equivalent within +-0.02. The head follows the real's dithering better: dither rho 0.276 against 0.019,
and it has led on this column every hour since 26 (0.148, 0.193, 0.177). An earlier version of this entry read that
column as "dithers more" and blamed the pixel gap on it; it is a correlation, higher is better. The head's prompt R@1
trails (0.492 against 0.531), both on 128 prompts. Fitted arm: pixel **0.544**, SigLIP **0.609**, KID **0.008**, all
the best yet. Prompt cos has slid every hour since 26 (0.3026, 0.3022, 0.3009, 0.2994), and its draw - real now
excludes zero (-0.0075 [-0.0150, -0.0003]). The per-step palette refinement is not needed for a tie, so training
continues to hour 32 as it is.

**Caption detail check (2026-11-03, docs/measured/captioners.md § 14ko).** Hour 30 misses the prompt on details,
so I asked whether PLAN's florence2 paragraph teaches that. It contradicts its title on a detail in 0.185 [0.134, 0.246]
of the pairs it keeps, which is ~4.4% of training visits. That is too small to explain the misses, and a sixth of the
title's own 0.272 subject error. Cleaning the captions is not the next lever. Raising W_MAT (the image+caption critic,
0.3 now) is, and it waits for the next launcher after duo5.sh ends at h32.

**Hour 30 (2026-11-03).** Fitted: pixel 0.534, SigLIP 0.621, prompt cos 0.2982. The head's pixel gap to fitted is back
up to +0.176 [+0.105, +0.245] (h29 +0.017), with SigLIP tied at −0.010 [−0.031, +0.013]. Across h26–30 the head reads
+0.218, +0.041, +0.057, +0.017, +0.176, so one tie was not convergence. If h31–32 do not settle, the owner's per-step
palette refinement is next.

**Hour 31 (2026-11-03).** Fitted: pixel 0.597, SigLIP 0.657, prompt cos 0.3000. Both critics read worse than h30
(0.534, 0.621), and h30 was itself a step back, so one hour is noise until h32 says otherwise. The head's pixel gap
to fitted is +0.050 [−0.011, +0.109], with SigLIP tied at −0.012 [−0.030, +0.007]. The head series is +0.218, +0.041,
+0.057, +0.017, +0.176, +0.050 and still does not settle. So duo6.sh benches the owner's per-step refinement
(`GIVEN_REFINE=repick`: the drawing re-picks its n colours from the head's 128 each step until T_FREEZE) paired
against both the frozen head and fitted, from h33.

**Hour 32 (2026-11-03): SigLIP has not improved since h25.** Fitted: pixel 0.548, SigLIP 0.681, prompt cos 0.2983. Paired
against h29, SigLIP is worse by +0.072 [+0.039, +0.105] and KID by +0.004 [+0.002, +0.007], while pixel ties at
−0.044 [−0.103, +0.014] and cos at +0.002 [−0.001, +0.005]. SigLIP across h25–32 reads 0.760, 0.625, 0.627, 0.619,
0.609, 0.621, 0.657, 0.681. That is not a plateau proved: with several critics the generator can spend hours on one
(acc_pix rose to 0.90 in h32 from ~0.82) and come back to another, and h25–29 was itself a 0.15 descent. The SigLIP
critic's own train accuracy held at 0.89–0.94 throughout. The head's gap to fitted is +0.105
[+0.037, +0.171]. duo6 keeps training this recipe as its L arm through h36, so the question answers itself: SigLIP back
under ~0.61 means the critics were taking turns and training continues; still ≥0.65 with pixel and cos flat makes a
stall the likelier reading. Only s<h>h.pt and crit_<h>h.pt are kept hourly, without optimizer state, so a
rollback to h29 is a WARM restart rather than a resume.

**Caption parts (§ 14kp).** CLIP R@1 among 878: florence2 0.615, qwen full 0.613, title + tags 0.579, title 0.491,
tags alone 0.287, author title 0.180. The next arm captions from labelled parts with random drops (title, author
title, tags, description), with W_MAT raised, judged on prompt_clip and the paired bench.

**Cutover to `pad.gen` (2026-11-04).** h33–36 train on `pad gen-train` + `gen-draw` (scratchpad/duo7.sh). Equivalence:
12 resumed steps' flow loss max |diff| 0.000496 old-vs-new against 0.000245 old-vs-old (step 0 identical); sampler
byte-identical on 35/35 (`w`) and 38/38 (`headllw`) prompts. From h33 the main draw is T_FIT 0.5 (h32's `w`) and the head
draw uses lloyd (`headllw`). h32 arms: w pixel 0.498 / SigLIP 0.641 / DINO AUC 0.892; headllw 0.600 / 0.622 / 0.882;
head75 0.593 / 0.616 / 0.919; head1 0.748 / 0.647 / 0.944 — T_FIT 0.75 ≈ 0.5, 1.0 collapses. Speed: ~19 s/step, card at
92% / 198 W, same as the old trainer; GPU-bound, the CPU finish is ≤7% of a draw, so no overlap built.

**Hour 33, first on pad.gen (2026-11-04).** L main draw (T_FIT 0.5): pixel 0.490, SigLIP 0.635, DINO AUC 0.882, CLIP cos
0.2968 (draw − real −0.0101 [−0.0180, −0.0029]), R@1 0.516. h32 `w` was 0.498 / 0.641 / 0.892 / 0.2990: no change beyond noise,
so the new path trains and draws as the old one did. Eval flow loss flat (0.04260 at 9533, 9625, 9717). Held-out eval and
last.pt at 1800 s train-time worked; no OOM skips. Chain stops after LP h33 (scratchpad/duo.stop) to make card room for the
flow-loss / palette-anchor arm (owner 2026-11-04): w_* x2 and x4 with pal_adv 4 (AdamW is scale-invariant, so that is
flow at 0.5x / 0.25x), new --out from L's h33 last.pt without its config key, watch pixel/SigLIP/DINO and CLIP cos.

### Hour 33 head draw + palette cover (2026-11-04)
Head draw `s128_pal_33h_retr_c3s6_head`: pixel 0.562, SigLIP 0.617, DINO AUC 0.879 [0.837, 0.917], CLIP cos 0.2974 (draw-real -0.0095), R@1 0.484. Main draw was 0.490 / 0.635 / 0.882 / 0.2968: the head is not better on DINO, worse on pixel.
Palette head cover (`scratchpad/cover.py`, oklab x100, anchor's own formula): held-out 2.90 (n=64), train 2.90 (n=128). It does not memorise palettes; the anchor pins one palette per caption, not overfitting.
Crispness (first formal number): share of pixels whose four neighbours all differ in colour, h33 main draw 0.0852 vs 128 reals 0.0806 (reals include dither). Speckle share is at the reals' level, so "stray pixels" is not a measurable excess by this count; the DINO gap is something else (the draw's content/structure). Unique colours per draw: median 27.

### Hour 33 LP (parts captions) bench
`s128_parts_33h_retr_c3s6`: pixel 0.480, SigLIP 0.661, DINO AUC 0.914 [0.877, 0.946], CLIP cos 0.2977 (draw-real -0.0092), R@1 0.531. Vs main h33 draw: pixel/SigLIP differences inside noise on the diff rows except DINO worse (0.914 vs 0.882); prompt following equal (cos diff +0.0008 [-0.0009, +0.0028]). Parts captions do not help the critics' scores at h33.
Flow-loss arm (w_* x4, pal_adv 4) started ~04:30 from L's step 9717.

### Flow-loss arm (w_* x4 = flow x1/4, pal_adv 4), 7,200 s from L's step 9717, drawn at 126,008 s
`s128_flow4_35h_retr_c3s6`: pixel 0.641, SigLIP 0.666, DINO AUC 0.911 [0.876, 0.945], CLIP cos 0.2980, R@1 0.453. Held-out flow loss at t=0.1 0.1524 -> 0.1651 (+8%), t=0.3 +7%.
Vs h33 main (0.490 / 0.635 / 0.882 / 0.2968 / R@1 0.516): pixel +0.106 [+0.042, +0.167] WORSE on the diff row; SigLIP, DINO, prompt cos unchanged within noise; R@1 down 0.06.
Variety (`probes/diversity.py`, SigLIP pairwise cos distance of the 128 draws / of their 128 reals): h33 main 0.951, LP 0.955, h33 head 0.943, flow arm **0.917**. The weaker tether did not buy variety here; it lost some.
Confound: this arm has 2 h more training than h33 and pal_adv 4, so the control is L continued to 126,000 s under the unchanged recipe (running next).

### Control: L continued to 126,000 s under the unchanged recipe (`s128_ctl35_retr_c3s6`)
pixel 0.554, SigLIP 0.601, DINO AUC 0.889 [0.849, 0.926], CLIP cos 0.2984 (draw-real -0.0085), R@1 0.492, variety ratio 0.919; held-out flow loss flat (t=0.1 0.1529).
Against the h33 draw the control's pixel is +0.084 [+0.034, +0.133] worse with NO recipe change, so the pixel bench moves ~0.08 between two draws of the same run 2 h apart: that is the noise floor, and the flow arm's +0.106 is inside it.
Flow arm vs control (same train time): pixel 0.641/0.554, SigLIP 0.666/0.601, DINO 0.911/0.889, R@1 0.453/0.492, variety 0.917/0.919, held-out flow +8%/0%. The weaker tether does not buy variety (equal) and is no better on any critic score; it is slightly worse on three. Rejected at x1/4 flow.
Variety fell 0.951 -> 0.919 from h33 to h35 with the unchanged recipe, so continued training itself narrows the draws (critic-driven), whatever the flow weight.

### Control h36 (`s128_ctl36_retr_c3s6`): the unchanged recipe is getting worse after h33
pixel 0.609, SigLIP 0.630, DINO AUC 0.906 [0.870, 0.938], cos 0.2979, R@1 0.492, variety 0.914.
Trend, same recipe, same 128 prompts: pixel 0.490 (h33) -> 0.554 (h35) -> 0.609 (h36); DINO 0.882 -> 0.889 -> 0.906; variety 0.951 -> 0.919 -> 0.914; SigLIP 0.635 -> 0.601 -> 0.630 (flat). Each step is inside one bench's noise (pixel ~0.08) but all three move the same way, and h36 vs h33 on the diff row is pixel +0.078 [+0.026, +0.127]. Reading: past h33 more of this recipe is not improving the draws; the critics are still learning (acc_pix ~0.8) and the generator is chasing. h37 is running as the fourth point; duo.stop2 stops the chain after it. If h37 is also worse, the best checkpoint is s33h.pt / s32h.pt and the next gain is not "more hours".

### Control h37: `s128_ctl37_retr_c3s6`
pixel 0.617, SigLIP 0.608, DINO AUC 0.892 [0.854, 0.929], cos 0.2979, R@1 0.484, variety 0.911. Fourth point: pixel 0.490/0.554/0.609/0.617 (h33/35/36/37) worse and flattening, SigLIP 0.635/0.601/0.630/0.608 flat, DINO 0.882/0.889/0.906/0.892 flat, variety 0.951/0.919/0.914/0.911 falling.

### Control h38 (unchanged recipe, 2026-11-04)

Pixel 0.599, SigLIP 0.611, DINO AUC 0.906 [0.872, 0.940], SigLIP-probe AUC 0.743, R@1 0.469 (cos 0.2977 vs reals 0.3069),
variety 0.917. Six checkpoints h33-h38 on one recipe: DINO 0.88-0.91, pixel 0.49-0.62, R@1 0.45-0.52, variety 0.95 -> 0.91.
Nothing moves past the noise (DINO CI +-0.04); more hours of this recipe are not buying the goal. h39/h40 are running as the last test.

### Garbled text and prompt following: what was planned, what is next (2026-11-04)

Planned already: W_TXT hinge on SigLIP title cosine (0.3 since h14); caption-detail check (§ 14ko: contradictions are ~4.4% of
visits, caption cleaning ruled out); `captions="parts"` arm (R@1 -0.06, pixel worse); W_MAT raise (named next at h32, never run);
TODO 182 OCR loss (not built, owner 2026-10-31: low priority); TODO 168 APG/rescale (saturation, not prompt).
Nothing targets glyph shape except 182. 16 of the 128 bench prompts (12.5%) quote a string.
Next, in order of cost: (1) `train.w_txt=1.0` from h38 to h40 (queued, `scratchpad/txt.sh`; CLIP B/32 R@1 is the independent check);
(2) the same with `train.w_mat=1.0`; (3) 182's kill-gate: RapidOCR CER on the 16 lettered prompts' draws vs reals, on CPU, before
any recogniser is trained; (4) Flow-GRPO/DPO-style preference updates only if (1)-(2) are flat.

**182's gate, first read (2026-11-04, `probes/ocr_cer.py`, h38 draws).** On the 16 prompts that quote a string, RapidOCR's best-line
CER against the quoted text is 0.655 for the draws and 0.959 for the bench's "matched" reals; the reals are not the images the
retrieved caption came from, so that second number says nothing about OCR on real lettering. No draw reads exactly (<=0.1: 0/16);
the near ones are "happy lunar new year!" 0.33, "pepper" 0.33, "saving" 0.14. The glyphs are partly right, not noise. Still open: the CER of
OCR on the *source* image of each retrieved caption, which is what 182's recogniser has to beat. 12.5% of prompts quote text.

### Why the run has not improved for hours: the critics are fine, the pull does not move them (2026-11-04)

**1. The bench's SigLIP and pixel columns are blind, and the critics are the valid judge.** `probes/critic_heldout.py` scores
crit_38h.pt's heads on the 128 held-out reals (`hold` keeps them out of training) against the h38 draws: **sig AUC 0.920, pix
0.876, full 0.893, col 0.700**. The bench's frozen probes read the same draws at SigLIP ~0.61 and pixel ~0.6. Those are linear
probes on 128 vs 128 with cross-validation, and they under-read what a trained critic separates by ~0.3 AUC. "Near parity on
SigLIP and pixel" was never true; the draws are easy to tell from reals by exactly the discriminators we train. Memory is not
the reason: train-reals vs held-out reals AUC is 0.50 / 0.46 / 0.49 / 0.48, so the critics learned what a real looks like.
**The metric that matches the goal is the held-out AUC of the live critics (target 0.5), alongside DINO.**

**2. The generator has not moved a critic in 38 hours.** Hourly means of the pull's own loss softplus(-logit), from the training
log: g_sig 2.6 (h0) -> 2.5 (h12) -> 2.6 (h27) -> 2.5 (h38); g_pix 1.5-2.1 flat; g_full 1.6 -> 3.1 (worse); g_col 0.71-0.75 flat.
Training critic accuracy: acc_sig 0.85-0.96 since h9, and n_sig is 0 almost every step (the controller stops a critic over 0.8),
so the SigLIP critic has been effectively frozen for 30 hours and the generator, pulled on it every second step, has not
fooled it once. A fixed discriminator that a generator cannot fool is not the critic outpacing it; it is a gradient that does
not turn into a change in the draw. cos(pull, flow) is 0 +- 0.05 and cos(sig, pix) 0 +- 0.1, so the pulls are orthogonal to each
other and to the data loss, not fighting them. Only ~90 G steps an hour (~3,400 in 38 h), one image each.

Candidate causes, in the order the next test splits them: (a) per-step pull direction is mostly noise at ~90 steps/h, Adam's
step is the same size either way; (b) the straight-through `fin - nat` in `rollout` hands the critic's gradient to the soft
x0, but palette snap, Potts and twins then undo most small changes, so the finished image the critic sees does not move;
(c) the two kept sampler calls (adt_k=2 of ~20) carry too little of the draw. Test: `scratchpad/pull.sh`, the pulls x30
(flow is ~3% of the gradient) from h38 for two hours, reading g_sig and the held-out critic AUC. If g_sig falls, the weight was
the limit and the flow loss was in the way; if it still does not, the path (b)/(c) is broken and no weight will fix it.

### Control h39 bench (2026-11-04)

DINO C2ST AUC 0.900 [0.861, 0.935] (h38 0.906, CI about ±0.04, so no change); siglip probe AUC 0.713; R@1 0.484 against 0.539 for the
reals; prompt_clip draw - real -0.0080 [-0.0157, -0.0010]. One more hour of the control moved nothing outside its CI.

### Snap efficacy: does the critic's step survive the palette snap and finish? (2026-11-04)

`probes/snap_efficacy.py`, 24 draws of the 30x pull arm's step-10701 weights, h39 critics (CPU, fp32). A step of the critic's
gradient is added to the pre-palette x0 (`sol.soft`) and re-snapped on the draw's own palette and re-finished; the realised
logit change is compared with the linear one (|g|^2 step) and with the same step applied to the finished image with no snap.
Step size is the largest pixel move, in the [-1, 1] range; the zero-step reconstruction matches the saved draw's logit to
0.013 (sig) and 0.023 (pix).

| critic | step | predicted | no snap | through snap + finish | pixels changed |
|---|---|---|---|---|---|
| pix | 0.05 | +0.31 | +0.27 | +0.04 | 3% |
| pix | 0.20 | +1.26 | +1.16 | +0.08 | 6% |
| pix | 0.80 | +5.03 | +2.34 | +0.20 | 13% |
| sig | 0.05 | +3.63 | -0.13 | +0.08 | 4% |
| sig | 0.20 | +14.5 | +0.19 | +0.06 | 10% |
| sig | 0.80 | +58.1 | +0.40 | -0.29 | 23% |

* **pix:** the gradient is a good local predictor (87-93% realised, every draw improves, without the snap) and the snap
  and finish keep 4-14% of it. The straight-through gradient addresses a continuous image, the deploy image is piecewise
  constant, and only the 3-13% of pixels that cross a palette boundary move at all. This is a cause of the flat pull.
* **sig:** its gradient does not predict its own logit even with no snap (3.6 predicted, -0.13 realised). The snap is not
  the main loss there; the critic is non-linear at this scale and its step direction is the problem.
* n = 24 draws, one critic checkpoint, one step grid; no CIs. "Share of draws that improved" is in the script's output.
* Retraction: the earlier "flat for 38 hours" is wrong. The bench DINO C2ST AUC fell from 0.953 (h25) to about 0.89 (h27)
  and has been inside its CI (0.88-0.91) since, about 12 hours. The run improved a great deal on base Iris.

Next: a relaxed (softmax over the palette) snap for training only, behind a recipe field, so the pull is a gradient on which
palette colour a pixel takes.

**Relaxed snap, measured and rejected (2026-11-04).** The same probe, with the step taken along the gradient through a
softmax-over-the-palette snap (tau 0.0005 / 0.002 / 0.008) instead of the identity. At an equal share of pixels changed it
realises the same logit: pix +0.082 at 6.5% of pixels (tau 0.0005, step 0.8) against +0.082 at 6.2% (straight-through, step
0.2); sig +0.10 to +0.15 against +0.06 to +0.08, inside what 24 draws can tell apart. The realised fractions of the
*predicted* gain look better only because the relaxed Jacobian predicts less. Not built; `solver.relaxed` was removed again.

What the pair of measurements says: the pull can only act on a palette image by flipping pixels, 3-13% of them at the step
sizes tried, and a flip is worth little. The no-snap gain (87-93% of linear on pix) is a nudge to every pixel, which a
quantised image cannot express. So the lever is not the snap's gradient. It is how much structural change the generator is
pushed to make per update, which is the weight on the pull and the number of G steps averaged per update (the 30x arm and the
accumulation arm), and for sig a critic whose gradient predicts its own logit.

### The 30x pull arm: a heavier pull makes the generator worse (2026-11-04)

h38 weights, flow x 1/30 against the pulls (`scratchpad/pull.sh`), 10617 -> 10923 steps, about 3 h, 57+ G lines. Stopped.

| | step 10618-10701 | step 10871-10923 | control h38 -> h39 |
|---|---|---|---|
| held-out flow loss, t 0.1 | 0.1516 | 0.1594 (+5%) | 0.1520 -> 0.1516 |
| held-out flow loss, t 0.5 | 0.0426 | 0.0445 (+4.5%) | 0.0424 -> 0.0423 |
| critic acc on draws sig / pix / full | 0.82 / 0.77 / 0.85 | 0.96 / 0.996 / 0.999 | flat near 0.9 |

The pull loss itself (g_sig / g_pix / g_full, 20-line means) did not fall: g_sig 3.4, 2.9, 4.8; g_pix 1.8, 1.6, 2.3; g_full 3.6,
2.2, 1.6 (single-draw values, SE about 1). So "the weight is too low" is rejected: 30x makes the draws more detectable and the
model worse at the flow loss. Read with the snap measurement above: the pull's per-update direction is noisy and moves few
pixels, so more weight is more random drift, not more fooling.

Next: measure transfer directly (one pull step on draw A, logit change on draws B), then average more G steps per update.

## Where the critics catch the h39 draws (probes/critic_tells.py, critic_words.py; CPU, 128 draws vs 128 held-out reals)

* **Not size.** Held-out>draw AUC by canvas-area tercile: sig 0.93/0.96/0.91, pix 0.95/0.94/0.93, full 0.93/0.90/0.90.
  Each tercile CI is about ±0.07; none stands out.
* **Colour count, somewhat.** Draw logit against its colour count: rho sig -0.41, pix -0.53, full -0.33 (the more colours a
  draw has, the more fake it reads). Quoted-text prompts are *less* detectable than the rest (sig -0.75 vs -1.07), so
  garbled text is not what the critics catch.
* **Not semantic.** A logistic probe on SigLIP's pooled 1152-d vector separates draws from reals at 5-fold AUC **0.533**
  (n 128+128, CI about ±0.08), and no top-8 PC passes 0.55. The critics reach 0.9 on patch tokens and pixels, so what
  they see is texture and pixel structure below what the pooled embedding carries. The nearest-word list for the
  mean-difference direction (stars/nebula draw-ward, river/shore real-ward) is the prompt set's content mix against
  the held-out reals, not a quality tell; do not read it as one.
* So the text-tower route cannot name the tells. The next view is spatial: the pix critic's per-crop scores against
  where in the image and what kind of pixel structure (edges, flats, dither) they sit on.

## Gradient faithfulness per critic, and why sig's is rough (probes/sig_gradient.py, 8 draws, CPU fp32, 2026-11-04)

Finite-difference check on finished draws: realised logit change of an L2 step along the plain gradient against the linear
prediction. At L2 8: pix +2.3 realised / +4.9 predicted (all draws rise), full +3.0 / +12.2 (all rise), col +0.05 / +1.9
(direction right, nearly flat: a histogram critic), **sig +1.0 / +70.7 (1.5%), |grad| 12 against 0.7-2**. A random step of
the same length lowers sig by 0.6, so the positive response is real. Sig is faithful only below L2 ~0.01.
Cause: pix and full train under R1 (`r1_pix`); sig has none, because its backbone is out of the graph in a critic step, and
the controller has held it frozen at acc ~0.92 (> duo_acc hi 0.8), so it also never trained.
Smoothed-gradient (SmoothGrad) direction is more faithful (16%) but realises less per unit step (+0.55 vs +1.03): not a fix.
Fix under test: `train.sig_cr` / `sig_cr_sigma`, a noise-consistency penalty on the sig head, applied also on skipped steps
(`scratchpad/cr.sh`, h39 + 2.5 h, lambda 10, sigma 0.02, out `scratchpad/iris_scene_k2_duo_cr`). First steps: penalty
0.98 -> 0.09 in 7 steps, acc_sig 0.92 -> 0.88. Read: rerun sig_gradient.py on the new `crit_41.5h.pt`, held-out AUCs
(probes/critic_heldout.py), bench. The pure-flow arm was stopped at step ~10900 (1 h in) in favour of this; its last.pt is
`scratchpad/iris_scene_k2_duo_flow`.

**sig_cr at 30 min (last.pt, 8 draws, same probe).** |grad| 12.2 -> 1.4; realised/predicted at L2 8 1.5% -> 2.7%, at L2 0.5 6% -> 12%;
every draw now rises at L2 >= 0.5 (75% before). The absolute response fell with it (+1.03 -> +0.40 at L2 8), so this is a
smoother critic, not yet a more useful one. Penalty reached 0.002 at sigma 0.02: random noise is satisfied while the gradient
direction is not constrained. Next if the arm's bench does not move: adversarial consistency (perturb along the critic's own
gradient, FGSM-style, one backbone backward per critic step, chunks of 4 for the card).

## Playbook for the sig_cr arm's result (written before the result, 2026-11-04)

Read at the arm's end (149,400 s): `critic_heldout.py` on `crit_41.5h.pt` (h39: sig 0.920, pix 0.876, full 0.893), draw +
`bench.py` / `dino_c2st.py` / `prompt_clip.py` against `s128_ctl39_retr_c3s6` (h39: DINO 0.900, siglip probe 0.713, R@1
0.484), `sig_gradient.py` on the new critic, held-out flow loss (h39 0.1516 at t=0.1), g_sig block means (`gmean.py`).

* **A, it helps** (sig AUC down >= 0.04 or DINO <= 0.88, flow loss <= 0.158): resume the same dir for +5 h with
  `sig_cr=10` (`scratchpad/cr.sh`, raise --hours), then try lambda 30. Flip `sig_cr` in duo6.toml once two benches agree.
* **B, smoother critic, nothing moves** (the likely one): (1) `scratchpad/cradv.sh`, same arm with `sig_cr_adv=true`
  (perturbation along the critic's own gradient, `Critics.sig_adv`); at equal L2 it moves the h39 logit by -0.1..+1.9 where
  random noise moves it -0.3..-1.0, so it probes a different direction. Check `sig_gradient.py` first: realised/predicted
  at L2 8 should pass the 2.7% of random-noise sig_cr. (2) In parallel, `snap_efficacy.py gen LORA OUT 24 4` then
  `best_of_m.py`: picking the seed one critic likes best, does it raise the others? If cross-critic gain >= +0.5
  within-prompt SD, build the verdict route (best-of-M / preference loss, nothing through the snap or the jagged slope,
  which also drops pix's 85% snap loss); if <= +0.1 the critics disagree on "better" and that route is dead too.
* **C, worse** (flow loss > 0.158 at t=0.1, or bench/DINO worse than h39): set `sig_cr` back to 0, h39 stays the best
  checkpoint, go straight to the best-of-M probe.
In all three, h39 `last.pt` (`scratchpad/iris_scene_k2_duo_pal`) is the fallback and `./run-all.sh` follows the last card job.

**Third perturbation, owner's idea (2026-11-04): `sig_cr_kind = "flip"`** (replaces the `sig_cr_adv` bool; kinds noise / adv / flip).
A share of each image's pixels takes a random 4-neighbour's colour: on the palette and the grid, applied to reals and
fakes alike inside the penalty only (the real/fake loss stays on clean images), and the move the generator's snap makes.
On the h39 critic, flipping a share 0.03 / 0.1 changes 0.6-1.3% / 2-4% of pixels (most neighbours share the colour) and moves
the sig logit by -0.1..-0.7: the critic is sensitive to exactly this. Arm: `scratchpad/crflip.sh` (sigma 0.05, lambda 10).
Not built: palette-colour jitter (a global move, the palette head's action); add it if flip helps.
Order for scenario B: flip first (cheapest, on-manifold), adv second.

### Augmentation plan (owner, 2026-11-04)

Audit of what exists: hflip of the flow target (0.5; `rot90` off), caption dropout 0.1 and `parts` KEEP-rate dropping with
shuffled order, pix-critic crops (64px, rot90+flip), full-critic flip, reals snapped to `ncol_cap`. Nothing perturbs a
critic's input on the colour axis, and the sig critic sees one fixed view.

Built, off by default (`Critics.aug`, recipe `aug_flip`, `aug_shift`): applied to reals and fakes alike at the critic
step and in the generator's pull, in the graph (DiffAugment: the pull is the gradient through the move).
1. **neighbour flip** (`aug_flip`, share of pixels): on the palette and the grid.
2. **palette shift** (`aug_shift`, SD in [-1,1]): one per-channel offset for the whole image, so the palette keeps its size
   and its relations; col critic reads it as a histogram move, so keep it small (~0.02).

Not built, with the reason:
3. **flip on the flow target**: teaches the generator noisy pixels as truth; the critics are where it pays. Try only if 1-2 help.
4. **grid-aligned crops / integer shifts for sig and full**: the pix critic has them; sig is a 384px resize of the whole, a shift moves little.
5. **palette permutation** (swap two colours everywhere): breaks colour words in the caption; only legal with colour words masked.
6. **cutout on a grid cell**: both sides, cheap; needs a fixed fill and measures as a tell on col. After 1-2.
7. **captions**: WordNet synonyms on nouns the `parts` vocabulary already holds (`nouns.head()`), and word-level masking
   inside `desc`/`view`. `parts` already drops whole parts; the open question is whether finer dropping moves R@1
   (0.484), so it is an arm of its own, bench by `prompt_clip`.

Yardstick for 1-2: held-out critic AUC should not rise (they are not tells) and the sig_gradient.py realised/predicted at L2 8
(1.5% -> 4.8% with the noise penalty) should; bench DINO C2ST 0.900 and R@1 as the verdict. Arm: `--set train.aug_flip=0.05`.

### sig_cr (noise, lambda 10) h39 -> h41.5: the bench and the held-out AUCs (2026-11-05)

128 draws, same prompts as h39. The owner reads the images as more detailed with more faithful dithering (blood drips on the
serpent are what its caption asks for) and still distinguishable.

| | h39 | cr h41.5 |
|---|---|---|
| DINO C2ST AUC | 0.900 | 0.895 [0.857, 0.930] |
| SigLIP probe AUC | 0.713 | 0.767 |
| R@1 | 0.484 | 0.453 |
| held-out critic AUC sig / pix / full / col | 0.920 / 0.876 / 0.893 / 0.700 | **0.899** / 0.947 / 0.923 / 0.734 |

Reading: the penalty did what it was built for on the sig critic (0.920 -> 0.899 held-out, gradient 3x more faithful), and
nothing else moved in the right direction: the pixel critics are *further* ahead (0.876 -> 0.947, 0.893 -> 0.923) and the
external probes did not improve (DINO equal within its interval, SigLIP probe worse, R@1 -0.031 which is inside the noise at
n=128). Critics that train 3 h longer against a generator that is not catching up score higher on their own judge, so the
pix/full rise is not by itself a regression of the draws; the DINO C2ST, which no critic trains on, is flat. What the arm
shows is that a smoother sig gradient is not the bottleneck for pix/full. Next: the aug arm (aug_flip 0.05) on top; if pix
and full stay above 0.9 the question is why their gradient (50-90% faithful) does not pull the generator further.

### aug_flip 0.05 on cr h41.5 -> h44.5 (2026-11-05): worse on the external probes

| | h35-h39 band (ctl35..39) | cr h41.5 | + aug_flip, h44.5 |
|---|---|---|---|
| DINO C2ST AUC | 0.889-0.906 | 0.895 | 0.912 [0.876, 0.946] |
| SigLIP probe AUC | 0.713-0.791 | 0.767 | **0.830** |
| R@1 | 0.469-0.492 | 0.453 | **0.398** |
| held-out flow loss t=0.1 | | 0.1527 | 0.1510 (fell steadily) |

The band is five checkpoints of the same chain, so the cr arm is inside the noise and the aug arm is outside it on the SigLIP
probe and R@1. Two readings: the augmentation does it, or three more hours of sig_cr compound. The matched control
(`scratchpad/ctl2.sh`: cr h41.5 -> 44.5, sig_cr 10, no aug) separates them. The aug arm was stopped at ~44.6h.

### Matched control for aug_flip: sig_cr 10 continued h41.5 -> h44.5, no augmentation (2026-11-05)

128 draws, same prompts. Noise band (ctl35-39): DINO 0.889-0.906, siglip probe 0.713-0.791, R@1 0.469-0.492.

| | cr h41.5 | control h44.5 | aug_flip 0.05 h44.5 |
|---|---|---|---|
| DINO C2ST AUC | 0.895 | 0.902 | 0.912 |
| siglip probe AUC | 0.767 | 0.789 | 0.830 |
| R@1 | 0.453 | 0.422 | 0.398 |
| held-out AUC sig / pix / full / col | 0.899 / 0.947 / 0.923 / - | 0.901 / 0.966 / 0.950 / 0.702 | 0.925 / 0.938 / 0.964 / 0.765 |

* Read: three more hours of sig_cr alone moved nothing outside the band on DINO and siglip (R@1 -0.03 is inside the n=128 noise),
  and the critics' held-out AUCs rose with training (pix 0.947 -> 0.966). The flip arm is worse than the control by
  siglip +0.04, R@1 -0.024, DINO +0.01: small and the CIs overlap, so "flip does not help" and not "flip hurts a lot".
* The prediction written before the result was wrong in one place: clean-input pix AUC did not rise under the flip
  (0.938 against the control's 0.966). The flip made the pixel critics weaker on clean inputs, not blind to stray pixels
  the way I argued; col (0.765 against 0.702) and sig (0.925 against 0.901) are the ones that got easier.
* Decision (owner, 2026-11-05): drop `aug_flip`; keep only a conservative `aug_shift` (0.02). Branch from the control's last.pt
  (the h41.5 full state was overwritten; only the EMA and critic files remain), with `sig_cr_kind="adv"`
  (`scratchpad/cradv2.sh`, out `iris_scene_k2_duo_adv2`, to 47.5 h). Two changes in one arm: read `aug_shift` from the
  held-out AUCs (should not rise) and adv from `sig_gradient.py` realised/predicted at L2 8 (noise penalty: 4.8%).

### adv2: adversarial sig consistency + aug_shift 0.02, control h44.5 -> h47.5 (2026-11-05)

`scratchpad/cradv2.sh` (branch of the control's last.pt, `sig_cr_kind="adv"`, `aug_shift=0.02`, no flip), 128 draws, same prompts.

| | cr h41.5 | control h44.5 | adv2 h47.5 |
|---|---|---|---|
| DINO C2ST AUC | 0.895 | 0.902 | 0.915 [0.881, 0.947] |
| siglip probe AUC | 0.767 | 0.789 | 0.813 |
| R@1 | 0.453 | 0.422 | 0.398 |
| held-out AUC sig / pix / full / col | 0.899 / 0.947 / 0.923 / - | 0.901 / 0.966 / 0.950 / 0.702 | 0.918 / 0.949 / 0.944 / 0.735 |

* The sig critic moved into the controller's active band (acc_sig 0.65-0.77 where it sat frozen at 0.92), and held-out flow loss
  at t=0.1 was 0.1510 against the control's 0.1525; neither carried to the external probes.
* `sig_gradient.py` (scratchpad/snap.npz, 8 draws) on crit_47.5h: realised/predicted at L2 8 is **0.8%** (+0.044 / +5.6), at
  L2 2 6.7% (+0.094 / +1.4); |grad| 1.2. Noise sig_cr was 4.8% at L2 8. The adversarial penalty did not make the gradient more
  faithful, and the absolute response (+0.04..+0.09 per step) is tiny. pix is 39% at L2 8 (+2.35 / +6.0), full 36%.
* Across the three benches the probes drift the same way with time on this chain (siglip 0.767 -> 0.789 -> 0.813, R@1 0.453 ->
  0.422 -> 0.398) and both arms with a critic augmentation sit at the bad end. n=128 intervals overlap, so the read is "no arm
  beat cr h41.5, and nothing says augmentation or the adversarial penalty helps", not a ranking.
* Verdict: sig-gradient smoothing by consistency penalties (noise, adv) and critic augmentation (flip, shift) are exhausted as a
  route to a usable sig gradient. Next: the verdict route in the playbook, `snap_efficacy.py gen LORA OUT 24 4` then
  `best_of_m.py` (cross-critic gain >= +0.5 within-prompt SD builds it, <= +0.1 kills it), which needs no gradient through the snap.
  adv2b keeps training to 52h until the card is needed for that probe.

## Best-of-M verdict probe on adv2 h47.5 (`probes/best_of_m.py`, 24 prompts x 4 seeds, 96 draws)

Picking the best of 4 seeds by one critic, then reading the other critics on the pick (logit change against a random
seed, in the *scored* critic's within-prompt SDs; within-prompt SD sig 0.15, pix 0.75, full 0.92, so a seed moves sig
least):

| picked by | sig | pix | full |
|---|---|---|---|
| sig | **+1.11** | +0.29 | +0.62 |
| pix | +0.28 | **+0.98** | +0.18 |
| full | +0.24 | +0.15 | **+1.17** |

Diagonal ~1 SD is just selection on its own score. Off-diagonal is the verdict: one cell (sig -> full +0.62) clears
the playbook's +0.5, the other five sit at +0.15..+0.29, between the +0.1 kill and the +0.5 build line. Read: the
critics rank seeds mostly independently, so best-of-M on one critic buys that critic and little else, and a
preference loss built from it would teach the generator one critic's tells. No build. n is 24 x 4, so a cell's
interval is wide; this reads "not clearly alive", not "dead".
Next: keep adv2c training to 52h (pipeline stays off) and look at the pull itself (why a frozen critic's loss does not fall under it).

## Frozen-critic run: 2.5 h of full-strength pull against critics that never move (`scratchpad/frozen.sh`)

Branch from adv2 h48.0 (`iris_scene_k2_frozen`), `duo_acc = [0.6, 0.0]` and `sig_cr = 0` so no critic takes a step (log: every
`n_*` 0), gate 1 for every pull term, 12,332 -> 12,766 = 217 G steps / 2.5 h. The question left open since hour 12: with
the moving target removed, does the pull lower a fixed critic's loss on fresh draws?

Same 24 prompts x 4 seeds, scored by the one frozen critic (`crit_50.5h.pt`), mean logit (within-prompt SD / between):
| draws | sig | pix | full |
|---|---|---|---|
| adv2 h48.0 (before) | +0.059 | -0.767 | -2.007 |
| frozen run h50.5 (after) | +0.154 | -0.645 | -2.353 |
| change | +0.095 | +0.12 | **-0.35** |
Between-prompt SD is 0.27 / 0.93 / 1.68, so on 24 prompts a mean's SE is ~0.06 / 0.19 / 0.34: **none of the three moved**
beyond noise. Training-time `g_*` (softplus(-logit) on the step's own fake) did not fall either (sig 0.81 -> 0.67,
pix 1.15 -> 1.2-1.8, full 1.1 -> 2.0-4.4, noisy). The critics' verdict on a draw is strongly "fake" (full -2.0..-2.4), so
this is not a critic at 0.5 with nothing to give.
Best-of-M on the frozen critic, same draws: cross-critic gains +0.32..+0.61 (pick by pix -> sig +0.51, full +0.61; pick by
full -> sig +0.54, pix +0.40), a little higher than adv2's +0.15..+0.62, same ballpark.

Reading: a fixed critic that clearly says "fake" is not lowered by the pull in 217 G steps. That rules out "the critic keeps
moving" as the reason the generator does not catch up. What it does NOT separate: a gradient that points the wrong way
(sig 0.8-1.5% faithful at L2 8, pix/full 50-90% but through the snap and finish) from a dose too small to see
(217 G steps; the whole history is ~6,000). Next: a direct dose test that does not need the whole run - take ONE
fixed batch of fakes, step the LoRA only on the pull for N steps, and read the critic on the SAME prompts and seeds.

## 5x LR dose test diverged; weight-space line search (`probes/pull_linesearch.py`)

**Dose test (train.lr 5e-4, critics frozen, from adv2 h48.0): stopped after ~85 steps.** Flow loss went 0.07 -> 0.2-1.2 within
50 steps and the critics' pull losses rose, not fell (g_sig 0.45 -> 1.0-1.6, g_full 0.03 -> 5-12). A 5x step is not a
5x dose of the pull, it is damage. (`train.lr` is now a knob; Adam's state carries its own rate, so it is set after the load.)

**Line search along the pull's own LoRA gradient, same draw re-drawn at the same seed.** One rollout with grad per prompt,
the gradient of softplus(-logit) of sig / pix / full, a step of fixed L2 in LoRA space (Adam at 1e-4 moves ~1.0), the draw
repeated and ALL three critics read. Mean logit change vs the unstepped draw, 5 prompts (the 6th, a big scene, OOMed),
random-direction control +-0.1..0.3:
| direction | size | d sig | d pix | d full |
|---|---|---|---|---|
| random | 0.3 / 1 / 3 | -0.01..-0.04 | +0.1..+0.2 | +0.06..+0.10 |
| sig | 0.3 | **+0.14** | -0.53 | -0.96 |
| sig | 1.0 | +0.03 | -1.83 | -6.95 |
| sig | 3.0 | -0.09 | -3.95 | -7.94 |
| pix | 0.3 | -0.11 | **+0.67** | -0.11 |
| pix | 1.0 | -0.61 | +0.71 | -5.18 |
| full | 0.3 | -0.07 | +0.60 | **+0.41** |
| full | 1.0 | -0.34 | +1.26 | **-3.18** |
| full | 3.0 | -0.39 | +0.06 | **-4.97** |

Three readings. (1) Each gradient is faithful to its own critic only at a step of ~0.3 (sig +0.14, pix +0.67, full +0.41);
at ~1.0, the size Adam takes, even full's own direction LOWERS full by 3.2. The loss surface through the sampler, the snap
and the finish is non-linear past that. (2) The pulls fight: the sig step lowers pix and full (to -7), the pix step lowers
sig and full. Summed, as `weigh` does, they cancel on the shared directions and what is left is the part each critic
alone owns, which a 217-step run could not move (frozen-critic entry above). (3) The single-draw gain is overfit to that seed;
this does not yet say it carries to another prompt. Next: step on draw A, read draws B (other prompts), and a trainer run at
a step near 0.3 (lr 3e-5) to see whether a faithful step size accumulates.

### Discrete palette-flip step (probes/discrete_step.py, 24 draws of cr415, frozen crit_50.5h, CPU fp32, 2026-11-05)

Why: snap_efficacy found a continuous step worth +2.3 (pix) with no snap and +0.2 through it, because the snap is an argmin. Here the
step is the flips themselves: best palette colour per pixel by g.(c - x), top FRAC of pixels, critic reads the result.

| critic | frac | realised (grad) | random flips | predicted |
|---|---|---|---|---|
| full | 0.5% | +1.03 +- 0.22 (83% improve) | -0.12 | +20 |
| full | 2% | +2.20 +- 0.33 | +0.68 | +50 |
| full | 5% | +2.86 +- 0.37 (96%) | +1.31 | +85 |
| pix | 5% | -0.32 +- 0.26 | -0.85 | +35 |
| sig | 5% | -0.05 +- 0.03 | -0.28 | +23 |

* Only full has a gradient that survives discretisation (realised 3-5% of linear, still positive). pix and sig do no better than
  random. Supports the one-critic arm (scratchpad/fullonly.sh).
* An 8-round verified search (re-gradient, keep a flip set only if the real logit rose) lifts full by **+7.7 +- 0.6**. Whether that
  is a real improvement or an exploit is the next read: the same images scored by pix and sig (discrete_step2.log) and looked at
  (scratchpad/discrete_search.npz).
* Design if it holds: the critic as a local-search teacher - flow loss toward the verified-improved palette image, no gradient
  through sampler or snap, no norm matching.

Cross-critic read of the verified search (12 draws, discrete_step2.log): full +7.1 +- 0.9, pix -0.38 +- 0.45, sig -0.27 +- 0.05, and the
images (scratchpad/discrete_search.png) are the draw drowned in salt-and-pepper speckle over 12-24% of pixels. **The full critic rewards
noise**, which it never saw as a fake; so its gradient points at speckle that the finish then removes, which is one root cause of a pull
that does not move the generator. Fix on the critic side: `train.full_adv` (the critic trains on its own greedy palette-flip fake, a
hard negative in the neighbourhood the generator moves in). fullonly.sh now runs it at 0.03. Check on the finished arm: re-run
discrete_step.py on its critic; the search gain should fall and sig/pix should stop reading the result lower.

### lr3 and the backbone bench (2026-11-05)

* **lr 3e-5 against the frozen critic, 50.5h** (mean logit of the draw): sig +0.095, pix -0.631, full -1.775, against adv2 before
  (+0.059 / -0.767 / -2.007) and frozen at lr 1e-4 (+0.154 / -0.645 / -2.353). Within-prompt SDs 0.13 / 0.70 / 1.38, so the three
  arms are inside each other's noise: a lower LR does not make the pull accumulate.
* **Critic backbone** (`probes/pixel_critic_init.py`, 128 px native crops at 2x NEAREST, 300 steps, one fold, CPU), held-out AUC:

  | backbone | FREEZE=0 | FREEZE=0.5 |
  |---|---|---|
  | convnext_tiny | 0.840 | 0.827 |
  | resnet50 | 0.827 | 0.807 |
  | efficientnet_b2 | 0.771 | 0.750 |
  | resnet18 | 0.564 (unstable) | 0.794 |

  convnext_tiny is the stable best; resnet18 only trains with half of it frozen.
* **One-critic arm** (`scratchpad/fullonly.sh`): adv2 h48.0, w_pix = w_sig = w_col = 0, `full_adv = 0.03`, 3 h. The first launch died
  loading adv2's disc (the dropped `col` head's keys); `Critics.load_state_dict` now skips heads the recipe does not build.
  **Result at 51.0h (3 h):** DINO C2ST 0.916 [0.881, 0.948] (adv2 h47.5: 0.915), SigLIP 0.815 (0.813), prompt R@1 0.445 (0.398; noise band 0.469-0.492).
  Indistinguishability did not move; prompt following improved a little. Removing the three pulls neither helped nor hurt in 3 h,
  so the pulls were not what held the score. It trains on to 56 h.
  Held-out AUC of its critics at 51.0h (reals held out vs draws): sig 0.913, pix 0.965, full 0.960 (the only critic still pulling; train>held 0.44-0.45,
  so no memorising). The full critic judges well and 3 h of pulling from it alone did not move the draws: the critic is not the limit, the path from its
  gradient to the weights is. Next: discrete_step.py on this critic, then the verified-search teacher (flow loss toward the searched image).
* **Discrete step on the one-critic arm's critic (51.0h):** verified search on `full` gains +0.022 (adv2: +7.7), so `full_adv` made it robust to palette flips.
  But the first-order gain is no guide at all: predicted +17..+70 for a flip step, realised -0.7..-2.9, no better than random flips (-0.9..-3.7). pix still
  reads the grad flips +2..+4.8 (random +0.1..+2.5), sig +0.00..+0.09. No verified-search teacher then (nothing to find), and the critic's slope
  where the draws are is not a usable direction. R1 (0.1) flattens it at reals only; arm `scratchpad/fullonly_r2.sh` adds R2 at the fakes (`r2_pix = 0.3`). It was never started: the root-cause analysis below retires critic-side regularisers as a route.

## Root cause of the stall (analysis of h11-h56, 2026-11-06)

**What holds.** The critics are good judges: held-out AUC 0.91-0.97, train vs held-out reals ~0.5, so no memorising. They also
read texture and pixel structure rather than meaning (pooled SigLIP probe 0.533). The run improved on base Iris up to about h27
(DINO 0.95 -> 0.89) and has sat in DINO 0.88-0.92 since, through about 15 arms.

**What fails is the step from a critic's verdict to a weight change, and it fails structurally.** The gradient the LoRA receives
is not the gradient of the critic on the deploy image. It is a surrogate built from four approximations, each chosen for memory,
and each overstates what a step will do:
1. **Snap and finish are straight-through.** Only 4-14% of the image-space gain survives (snap_efficacy), and the relaxed snap
   is no better.
2. **The trajectory is cut.** `rollout.fn` detaches z at every call, so the gradient assumes that the ~23 later denoising
   calls do not react to a change made at a kept call. They do: later steps pull z back toward what the model already draws.
3. **Guidance is cut.** Only the caption branch carries gradient, weighted by style_cfg 6, while the null and style-less
   branches, which share the same LoRA, are no_grad. Deploy mixes them as -2u - 3n + 6c, so any change the LoRA makes to all
   three branches alike (palette, flatness, texture: exactly the tells) lands at 1x and the surrogate counts it at 6x.
4. **Only 2 of 25 calls** carry gradient, and there is one draw per step.

The measurements fit this: the line search's own-direction gain is positive at LoRA step 0.3 and negative at Adam's 1.0. A
frozen critic is not lowered in 217 steps. 30x weight, 5x LR and 1/3 LR all fail. Removing three pulls changes nothing. The raw
weights are far worse than their EMA (SigLIP 0.96 vs 0.63), because each step is mostly noise that the average removes. Every
fix so far (R1, sig_cr noise / adv, aug_flip / shift, full_adv, relaxed snap, one critic, and R2, which was queued and never started) acts on the critic's
slope. None of them can repair items 1-4, which sit between the critic and the weights.

Two smaller mismatches compound it. The critics train on the raw weights' rollouts, which are much worse than the EMA that
deploys. And best-of-M shows the critics rank seeds mostly independently (+0.15..+0.62 SD across critics), so the summed pulls
cancel on shared directions (line search: the sig step lowers full by 7).

**Fix: stop differentiating the sampler; learn from the critics' verdicts on finished deploy draws.**
* **A (first). Online preference tuning (Diffusion-DPO).** Per prompt, draw M finished deploy images with no grad. The critics
  rank them (sum of standardised logits). The DPO loss is the flow loss's winner-minus-loser margin against a frozen reference
  LoRA, at random t. No gradient passes through the sampler, the snap or the guidance. Ranking within a prompt removes
  between-prompt variance (full: 1.68 between against 0.92 within). The targets are finished discrete images, so the model
  learns to draw the snap's output instead of relying on it. Per step, the cost is draws plus four flow forwards, with no
  rollout graph. The critics keep training on the same draws, so the reward cannot go stale. Yardstick: held-out critic AUC
  and DINO C2ST against 56h, plus R@1 and variety.
* **B (cheap gate, alongside). Guidance as a tell.** Live-critic held-out AUC on the same LoRA drawn at c3s6, c2s3 and c1.5s1.5.
  If AUC falls steeply as guidance drops, much of the tell is the sampler. Then the reference and the DPO draws should use the
  lower guidance, or guidance should be distilled.
* **C (endgame if A stalls).** Generate pixel art natively: a palette plus a per-pixel index map, with a categorical loss. Then
  palette, grid and flat regions come from the model rather than from a projection.
* Retire: further critic-side regularisers as a route to the pull.

**A, built (6e32fbe) and not run.** The owner notes that best-image preference tuning has already failed here, so the route moved to discriminator guidance (todo/185). `train.dpo = M` draws M deploy images per G step (no grad, `palette="fit"` as deploy, not the
palette head's lloyd palette that the pull's rollouts used, a third train/deploy mismatch), and sig/pix/full each z-score
them within the group. The summed z picks the winner and the loser. `dpo.backward` adds Wallace et al.'s loss on the step's
t and noise against `dpo_ref` (the 56h EMA, which is also the policy's start, raw = EMA). The flow loss stays. The pulls are
off. The critics still train on fakes[0]. Run: `scratchpad/iris_scene_k2_dpo`, M=4, beta=1000, from fullonly 56h.
Live yardstick: `d_sig`/`d_pix`/`d_full` (mean critic logit of the group) rising while the critics keep training.
