# § 14jw. The grid and the palette can be the sampler's job: projecting Iris's x0 onto a k = 4 grid and a 16-colour Oklab palette every step lands every output exactly on both at -0.015 [-0.056, +0.019] pref against snapping afterwards (2026-10-20)

Gate 5 of [the first approach](../../generation/first-approach.md), after
gates 3, 3b and 4 failed to make the *network* produce a grid or a palette
(§ 14js, § 14jt, § 14jv). `probes/iris_palsample.py`.

**The idea.** FlowDPM-Solver++ predicts x0 at every step. A projection of
that x0 onto the set of images that are pixel art steers the remaining
trajectory toward that set without training anything:
* **grid:** block mean over 4 x 4, then NEAREST up. One 16 px Iris patch is
  4 x 4 art pixels (§ 14jr), so the native image is 128².
* **palette:** from t = T_FIT, k-means++ in Oklab to N_COLORS, a Lloyd refit
  on each step down to T_FREEZE, then a frozen palette. Every block takes
  its nearest colour.

The last x0 is on both sets by construction. Nothing downstream snaps or
quantises.

**Bench.** 12 prompts x 3 seeds, the `mse` LoRA (§ 14js), CFG 3.0, shift
4.0, 50 steps. Paired against `snap`, which samples plainly and then
takes block medians and k-means to 16 colours. The scorers are medium v4's
P(pixel art) and the pref ridge on SigLIP2, plus the isolated-pixel share
(no 8-neighbour shares its colour) on the native grid. On real pref ≥ 4 art
that share is mean 0.055 and p50 0.012, and those images use 14 / 25 / 76
colours (p25 / p50 / p75).

| arm | P | pref | isolated | colours | pref vs snap [95% CI] |
|---|---|---|---|---|---|
| snap (post hoc) | 0.994 | 3.518 | 0.024 | 15.9 | — |
| grid projection, snap at the end | 0.994 | 3.497 | 0.021 | 15.9 | -0.020 [-0.054, +0.004] |
| grid + palette, RGB, fit 0.5 / freeze 0.2 | 0.994 | 3.485 | 0.019 | 15.9 | -0.033 [-0.072, -0.004] |
| grid + palette, RGB, fit 0.7 / freeze 0.3 | 0.994 | 3.467 | 0.019 | 15.9 | -0.051 [-0.096, -0.019] |
| **grid + palette, Oklab, fit 0.5 / freeze 0.2** | **0.994** | **3.503** | 0.027 | 15.8 | **-0.015 [-0.056, +0.019]** |
| grid + palette, Oklab, fit 0.7 / freeze 0.3 | 0.994 | 3.491 | 0.027 | 15.8 | -0.027 [-0.069, +0.008] |
| a real crop's fixed palette (`given`) | 0.960 | 3.023 | 0.008 | 7.4 | -0.495 [-0.688, -0.325] |

**Reading it.**
* The constraint is close to free. Oklab ties snapping afterwards. The
  interval bounds the cost at 0.056 pref, which is an eighth of what
  `given` costs on the same scale. Oklab is the default now: RGB distance
  merges dark hues that the eye keeps apart, and that showed as -0.018 pref.
* Fitting earlier hurts in both spaces. At t = 0.7 the x0 is still a blur,
  and a palette frozen from it is a blur's palette.
* Projection does not remove speckle. Isolated pixels sit at 0.02-0.03,
  under real art's 0.055, so speckle is not the gap.
* A user's palette steers the drawing: 7.4 colours used, P still 0.96. But
  a palette that doesn't fit the subject greys it out, at -0.5 pref.
  Nearest-colour assignment is the cause, because it maps every mid-tone to
  the palette's nearest grey. Matching the palette by luminance is the
  untried fix.

**What it leaves.** The grid and the palette are solved by design and the
gate passes (P 0.994). Quality is what remains: pref is ~3.5 against the
4.0 that real art scores. The sampler cannot buy that. It is the LoRA's job,
and gate 6 is its run.
