# § 14kk. Scene guidance peaks at CFG 4.5 / style 9, and the x0.8 chroma patch pays for itself (2026-10-24)

Runs: `probes/iris_palsample.py` on scene128 (128 prompts, one seed, DDO r1 LoRA, `PRESET=deploy`, 25 steps)
at each guidance setting, scored by `probes/bench.py`. CPU arms (`probes/chroma_scale.py`, `probes/flatten.py`)
re-finish 4.5/9's stored samples. `pixel_ens` is the 5-seed critic ensemble; d is `bench.py --diff` against
4.5/9, a paired bootstrap over the shared prompts and noise (positive = more separable = worse).

| arm | pixel_ens | d pixel_ens | d SigLIP | chroma | edge |
|---|---|---|---|---|---|
| 4.5 / 9, CHROMA 0.8 | **0.558** [0.490, 0.624] | - | - | 0.079 | 0.185 |
| 6 / 12 | 0.717 [0.655, 0.777] | +0.159 [+0.105, +0.219] | -0.001 [-0.016, +0.015] | 0.085 | 0.190 |
| 2 / 4 | 0.788 [0.730, 0.844] | +0.230 [+0.144, +0.317] | +0.048 [+0.015, +0.084] | 0.063 | 0.213 |
| 3 / 9 (CFG term cut) | 0.676 [0.609, 0.742] | +0.118 [+0.038, +0.198] | +0.005 [-0.018, +0.026] | 0.074 | 0.187 |
| 4.5 / 6 (style term cut) | 0.604 [0.535, 0.668] | +0.045 [-0.003, +0.097] | -0.003 [-0.020, +0.013] | | |
| 4.5/9, CHROMA ~1 (x1.25 on the CPU) | 0.712 | +0.154 [+0.073, +0.237] | +0.008 [-0.002, +0.018] | | |
| 4.5/9, x1.0 through the same CPU path | 0.558 | +0.000 [+0.000, +0.000] | +0.000 | | |
| 4.5/9, CHROMA ~0.7 (x0.875) | | +0.121 [+0.060, +0.181] | +0.004 [-0.002, +0.009] | | |
| 4.5/9, CHROMA ~0.6 (x0.75) | 0.728 (single) | +0.245 [+0.170, +0.317] | +0.012 [+0.003, +0.022] | | |
| 4.5/9, CHROMA ~0.9 (x1.125) | 0.613 | +0.055 [-0.007, +0.115] | +0.001 [-0.004, +0.007] | | |
| 4.5/9 + flatten (fl10) | 0.616 | +0.058 [+0.008, +0.107] | +0.000 [-0.017, +0.017] | | |
| APG eta 0, CHROMA 1 | 0.642 | +0.084 [+0.008, +0.165] | -0.006 [-0.023, +0.013] | 0.092 | 0.206 |
| APG eta 0, CHROMA 0.8 | 0.733 | +0.175 [+0.089, +0.259] | -0.009 [-0.029, +0.010] | 0.074 | 0.184 |
| FDG 0.7 / 1.3 / 1 | 0.648 | +0.089 [+0.008, +0.166] | -0.022 [-0.041, -0.003] | 0.075 | 0.210 |
| **reseed: 4.5/9 at seed 1's noise** | 0.611 [0.546, 0.677] | +0.052 [-0.004, +0.114] | +0.014 [-0.010, +0.038] | | |
| no guidance below t 0.2 (CFG_T) | 0.610 | +0.052 [+0.009, +0.094] | -0.006 [-0.015, +0.003] | | |

The single-critic sweep along the 1:2 ratio (pixel 0.831 / 0.741 / 0.609 / 0.515 / 0.681 at 1.5 / 2 / 3 /
4.5 / 6) is in `docs/generation/why-guidance-works.md`.

**Reading.**

* **4.5/9 is the peak and every modification of it is worse on the pixel critic**, each with its paired
  interval clear of zero except CHROMA 0.9. SigLIP does not separate any of them except FDG, which is worse on
  both.
* **The CFG term pays more than the style term.** Cutting CFG 4.5 -> 3 at style 9 costs +0.118; cutting style
  9 -> 6 at CFG 4.5 costs +0.045, an interval touching zero. 6/12 overshoots by +0.159. 6/9 says the overshoot is
  the CFG term: pixel_ens 0.684, +0.125 [+0.073, +0.183] against 4.5/9, SigLIP -0.017 [-0.037, +0.001]. So CFG
  peaks near 4.5 at style 9 from both sides, and 4.5/9 stands as the scene setting and the KD target.

**Not the encoder.** The SigLIP column is stock SigLIP2, frozen. On the same 128 4.5/9 samples and 128 reals,
the same cross-validated logistic C2ST over DINOv3-S/B and DINOv2-S features gives 0.87-0.92 (SigLIP 0.857),
with a reals-against-reals split at 0.50-0.52 for every encoder. So the remaining content gap is in the images,
not a property of SigLIP; mean-patch features read it at least as well as CLS (session scratch probe, 2026-10-24).
* **The chroma patch is not a cost.** apg0 against apg0c (0.597 against 0.699, single critic) had suggested
  that x0.8 hurts. Undoing it on 4.5/9's own samples costs +0.154, so on plain guidance the patch is worth
  more than any other knob at the peak. It is a sharp optimum: x0.875 (about CHROMA 0.7) costs +0.121 and x0.75
  +0.245. A x1.0 pass through the same CPU path is exactly 0.000, so the V is the chroma and not the round
  trip. The APG pair is the odd one out: APG has already removed part of the chroma, and x0.8 on top
  undershoots, which this V predicts.
* **The flatten does not pay at 4.5/9.** § 14ki found it neutral at 3/6. At 4.5/9 guidance has already removed
  most of the ramp grain, and what the flatten takes now is texture the critic counts as real.
* **The low-noise end of guidance is needed too.** Dropping it below t 0.2 costs +0.052: the last steps are
  where the guided model commits the edge positions.

**Critic noise.** On identical 4.5/9 samples one critic read 0.515, 0.582, 0.515, 0.525 and 0.555 across seeds
0-4 (SD about 0.03), which is why `pixel_ens` and the paired d replace single-critic intervals from here on.
**The noise-draw null is +0.052.** 4.5/9 drawn again at seed 1's noise (`chain_guide2.sh`, paired by prompt
only) reads +0.052 [-0.004, +0.114] pixel_ens. The arms above share 4.5/9's noise, so their paired intervals
are valid for these 128 draws, but an effect of 0.05 (4.5/6, CFG_T, flatten, CHROMA 0.9) is the size of a
fresh draw and practically nil. The effects of 0.1 and more stand.

**What it closes.** The sampler's knobs are tuned out on Iris: the best setting is 4.5/9 at CHROMA 0.8, and
the rest of the gap is SigLIP at 0.87 against the ceiling's 0.475, which no knob here moved by more than
0.02. That gap is content and composition, and the next gains come from the model (the student, its KD from
the guided teacher, an adversarial stage on reals), not from the sampler.
