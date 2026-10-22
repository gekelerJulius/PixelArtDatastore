## 171. Potts re-assignment: the soft share is the palette's, not the model's

* **Status quo** - the named-stats critic reads 0.78-0.83 where the CNN and
  SigLIP sit at their floors, and soft share leads it: fakes 0.24-0.53
  against reals' 0.096. k-means places the image's colours along its smooth
  gradients, so near-identical shades end up side by side. At k 16 soft is
  0.25, and at the prompt's budget (NCOL=prompt, ~24) it is 0.53. pal_gap is
  0.017 against the reals' 0.031.
* **Improvement** - `POTTS="soft,any"` in iris_palsample: an ICM pass
  (Besag 1986) on the image's own palette. A neighbour pair costs `soft`
  when its colours differ by under SOFT and `any` when they differ at all.
  Yardstick: soft, iso, edge and run inside the reals' range; named-stats
  AUC down; pixel and SigLIP no worse than without it; colour rho kept.
* **Code ready** - yes: `POTTS` in the sampler, `probes/potts_offline.py`
  for sweeps on saved samples (0f1c6a3).
* **Time** - offline, minutes of CPU per arm; chain-v samples CFG 1-2 raw.

### Offline results (64 bench, matched tags2 prompts)

| arm | soft | iso | edge | run | dither | hf |
|---|---|---|---|---|---|---|
| reals | 0.096 | 0.031 | 0.156 | 5.11 | 0.0038 | 0.143 |
| r1 CFG3 x0.8, k 16 | 0.253 | | | | | 0.090 |
| + Potts 0.002 (any 0.1) | 0.084 | 0.020-0.025 | | | | |
| EMA30 ncol_prompt + Potts 0.006, any 0.25 | 0.085 | 0.040 | 0.185 | | 0.002 | |
| r1 CFG1, k 16, + Potts 0.006, any 0.5 | 0.077 | 0.038 | 0.188 | 4.48 | 0.0037 | 0.106 |

- **The `any` term is necessary.** At any 0, pixels leave a soft pair by
  jumping to a far colour, which is speckle (iso 0.069, edge 0.22).
- **any 0.5 is too much at k 24.** On EMA30 it flattens too little (soft
  0.196). Use 0.25 at the prompt's budget and 0.5 at k 16.
- **EMA30 + Potts + chroma 0.8.** The CNN reads 0.569 (from 0.602) and
  named-stats 0.797 (from 0.868); SigLIP is 0.548 and R@1 0.969. Every
  per-stat AUC is 0.47-0.54 except hf 0.353, dither 0.385 and pal_gap
  0.439.
- **CFG 1 + Potts fails on content: SigLIP 0.873 [0.811, 0.927].** The texture
  statistics match, but guidance-free samples miss what the caption names (round 1 CFG 1
  without Potts: SigLIP 0.865, R@1 0.81). High-t guidance sets content and lightness range
  (detail-without-a-fight.md's guidance intervals), so Potts goes on a guided sample, not
  in place of guidance.
- **What Potts cannot touch.** Luminance HF stays the remaining texture gap
  (CFG3 0.09, CFG1 0.11-0.12, reals 0.143). SDEdit from a real at t0 ≤ 0.7
  gives 0.13-0.14, so the gap is decided at high t, not by the projection.
  CFG 1 draws more HF but speckles (iso 0.17-0.19), and Potts is what makes
  CFG 1 usable.
- **Dither on tagged prompts needs protecting.** A checker between two
  distinct colours costs only `any`, but between close shades it also costs
  `soft`, so Potts erases it. 169's tagged prompts are the check.

Next: chain-v's raw CFG 1.5 / 2 (CFG 1 cut) at NCOL=prompt get Potts at
(0.006, any {0.25, 0.5}) and chroma where CFG > 1. The winner on both critics
plus named-stats goes to bench256 (161).

CFG 1 + Potts in full: CNN 0.763 and named-stats 0.860. Every texture statistic sits at
AUC 0.42-0.54, and Lrange (0.51 against 0.72) is 0.149, the CNN's lead at rho -0.48.
R@1 is 0.812, PRDC recall 0.486 (floor 0.842) and coverage 0.163. The texture is the
reals'; what is missing is contrast and content, which come from guidance at high t. So
chain-w tries guidance on the top of the schedule only (CFG_T 0.4 / 0.6 to 1.01). Every
interval tested before dropped the top.

### Guidance weight under Potts (round 1, NCOL=prompt, Potts 0.006 any 0.25; 2026-10-22)

`scratchpad/score_cv.sh` over chain-v's raw samples, each scored raw (`_c`) and with Potts (`_pc`)
at chroma 1.0 / 0.9 / 0.8. The floors at n = 64 are pixel 0.429 and SigLIP 0.418.

| arm | pixel x1.0 | x0.9 | x0.8 | SigLIP x1.0 | x0.9 | x0.8 | R@1 |
|---|---|---|---|---|---|---|---|
| CFG 1.5 raw | 0.665 | 0.662 | 0.690 | 0.656 | 0.657 | 0.660 | |
| CFG 1.5 + Potts | 0.618 | 0.603 | 0.614 | 0.614 | 0.618 | 0.634 | 0.906 |
| CFG 2 raw | 0.572 | 0.552 | 0.546 | 0.583 | 0.591 | 0.598 | |
| **CFG 2 + Potts** | **0.531 [0.425, 0.631]** | 0.486 | 0.521 | **0.528 [0.426, 0.632]** | 0.535 | 0.547 | 0.969 |

- **CFG 2 + Potts ties round 1's CFG 3 x0.8 (0.467 / 0.500) with no chroma factor.** Both
  critics are flat across the factor (pixel 0.531 / 0.486 / 0.521, SigLIP best at x1.0), so
  none is fitted to the bench. Its chroma is still 1.28x the reals' (0.094 against 0.074;
  x0.8 gives 0.075), but at CFG 2 neither critic reads it. It is the lead for bench256,
  where `REUSE` takes these 64.
- **Potts lowers both critics by 0.04-0.06 at every weight.** At CFG 1.5 it takes soft
  0.51 to 0.099 (reals 0.096), dither 0.018 to 0.006, iso 0.144 to 0.059 and run 2.5 to
  4.1 px. Named-stats goes from 0.882 to 0.817.
- **The style words are followed once the palette is the prompt's.** Soft rho +0.57 to
  +0.59 (it was +0.10 at k 16), colours +0.89 to +0.90, edge +0.50, dither +0.26 to +0.34.
- **What is left at CFG 1.5 + Potts:** Lrange 0.59 against 0.72 (AUC 0.25), hf 0.107
  against 0.143 (0.41), pal_gap 0.014 against 0.031 (0.38), edge 0.23 against 0.16 (0.65),
  iso 0.059 against 0.031 (0.64).

- **CFG 2 + Potts at x0.8, named-stats 0.783 [0.699, 0.861]** (the lowest yet). The open
  statistics are hf 0.099 against 0.143 (AUC 0.38), Lrange 0.67 against 0.72 (0.38),
  pal_gap 0.015 against 0.031 (0.40) and edge 0.22 against 0.16 (0.61).
- **Merging close palette colours trades pal_gap for dither.** Folding each colour into its
  nearest more-used one below 0.015 Oklab takes pal_gap to the reals' 0.0306 exactly. It
  also cuts colours to ~21 (reals 25) and raises dither 0.0055 -> 0.0145 (reals 0.0038).
  Not adopted (`scratchpad/merge_test.py`).

- **Lrange's gap is the bright end, and it is the model's, not the palette's.** At CFG 2 +
  Potts, L at the 2nd percentile matches (0.254 against 0.251) but the 98th is 0.852 against
  0.906, and 58% of fakes reach L 0.9 against 78% of reals (CFG 1.5: 0.813, 34%). Re-fitting
  the reals' own palettes (PALFIT=resid, their own count, noise 0.03) moves their 98th only
  to 0.902, so the fit does not dim highlights; the drawing does
  (`scratchpad/lrange_ends.py`, `scratchpad/fit_tail.py`).

### Style guidance under Potts (STYLE_CFG 6, CFG 3)

Guiding the style paragraph on its own (`STYLE_CFG`, TODO 169) at 6 against CFG 3, same 64:

| arm | pixel x1.0 | x0.9 | x0.8 | SigLIP x1.0 | x0.9 | x0.8 | named x0.8 | R@1 |
|---|---|---|---|---|---|---|---|---|
| style6 raw | 0.715 | 0.546 | 0.451 | 0.541 | 0.526 | 0.526 | 0.832 | |
| **style6 + Potts** | 0.622 | 0.505 | **0.453 [0.345, 0.555]** | 0.488 | 0.457 | **0.448 [0.346, 0.555]** | **0.724 [0.631, 0.809]** | 0.953 |

- **The first arm under 0.46 on both critics at once**, beside floors of 0.429 / 0.418, and
  the lowest named-stats yet (CFG 2 + Potts: 0.783). It is the lead for bench256 (chain-x,
  `REUSE` takes these 64; at n = 64 an interval of +-0.10 cannot pass a +-0.05 TOST).
- **The chroma factor is back.** Pixel goes 0.622 -> 0.505 -> 0.453 from x1.0 to x0.8:
  chroma at x0.8 is still 0.093 against 0.0735 (1.27x), so style guidance saturates
  colour the way CFG does, and a x0.7 may be worth one more offline row.
- **Lrange is closed** (0.744 against 0.724, AUC 0.52; CFG 2 + Potts was 0.67), so
  the bright-end gap above was guidance too low, not something the model cannot draw. It is
  CFG 3's, not the style weight's: plain CFG 3 draws 0.752.
  Left: hf 0.109 against 0.143 (0.42), pal_gap 0.019 against 0.031 (0.49) and chroma.
- **Its spread is the reals'**: PRDC (SigLIP, k 5, 2048 training reals) precision 0.828,
  recall 0.806, density 0.850, coverage 0.124, each inside the real-vs-real 5-95% band
  over 20 draws (recall [0.793, 0.889], coverage [0.112, 0.164]). Raw x0.8 is the same
  but density 0.722 (`probes/prdc_check.py`).
- **Style words follow harder**: edge rho +0.77 (CFG 2: +0.50), soft +0.61, colours +0.90,
  dither +0.30 [+0.05, +0.52].
- **But Potts erases the dither the prompt asked for.** On the 13 prompts tagged dithered,
  the median share goes 0.019 raw -> 0.009 under Potts (reals 0.050; untagged 0.009 -> 0.001
  against 0.0026), because a checker pixel disagrees with all four neighbours.
  Skipping Potts on those 13 costs nothing the critics can see at this n (pixel 0.480,
  SigLIP 0.447, named 0.722; `scratchpad/dith_mix.py`). `potts(dither=True)` holds
  the drawing's own checkers instead (`scratchpad/score_dh.sh`).
- **Against plain CFG 3 + Potts x0.8 on the same 64 the critics tie**: pixel 0.425
  [0.327, 0.522], SigLIP 0.468, named 0.706, R@1 0.969. What STYLE_CFG 6 buys is the style words
  (edge rho +0.77 against +0.64), PRDC recall back inside the band (0.806 against 0.772, under its
  0.793 5th percentile) and hf 0.109 against 0.099, for 1.5x the forwards. That is
  a prompt-following gain, not a critic gain, so bench256 certifies style6 and plain CFG 3 is
  the cheaper fallback, with the same chroma factor.
- **Queue (chain-y, after bench256):** FDG (band-split guidance, arXiv 2506.19713; its
  ablation puts saturation on the low band's weight and fidelity on the high band's) at
  0.6/1.3 and 0.5/1.5 on sigma 1-2 native px, for the x0.8 chroma and the hf gap at once;
  CFG 2 + STYLE_CFG 8 for dither; then CADS, LIE and the DDO tau 5e-3 re-run at style6.
