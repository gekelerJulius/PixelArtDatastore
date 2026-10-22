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
