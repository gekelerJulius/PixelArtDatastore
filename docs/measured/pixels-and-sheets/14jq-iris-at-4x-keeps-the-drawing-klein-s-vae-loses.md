# § 14jq. Iris-3B at 4x keeps more of the owner's 4s and 5s through t = 0.1 of noise than klein's VAE does with none; 4x is the scale (2026-10-20)

Gate 1 of [the first approach](../../generation/first-approach.md). The
recipe puts a categorical head on Iris-3B's pixel-space body at an integer
upscale k. The question was whether the stock prior carries real pixel art,
and at which k.

**Setup.** `probes/iris_roundtrip.py` draws 64 of the owner's human 4s and 5s
(`NOT_BULK`, gated, live, lossless, short side >= 64). For each it takes a
centred native crop of at most 256², with each side floored to 16 (median
side 222, 25 of 64 at the full 256²; median 28.5 colours, p10-p90
10-1,323). The crop is composited onto a key colour, upscaled NEAREST by
k ∈ {1, 2, 4}, and fed to Iris-3B in bf16 with the empty prompt and no CFG.
Three readings at the same k:

* **one-step t**: noise to t, read x0 = xt − t·v once;
* **SDEdit t**: noise to t, then Iris's own DPM-Solver++ to 0 in 12 steps;
* **klein VAE**: FLUX.2 klein-base-4B's VAE round trip of the same input,
  `mode()` and no noise. This is § 14jn's loss on the same crops.

Each output is block-medianed at the true k and mapped to the crop's true
palette, which is § 14jn's oracle *structure*. Dither survival is the share
of near-colour 2x2 checkerboards (`dither_vae.windows`) whose four pixels
all land right. 64 rows × 3 k × 7 readings took 25 min, card at 100% and
199 W, 9.8 GiB peak.

| k | reading | structure | rows ≥ 0.99 [95% CI] | gap < 4 (n=28) | gap ≥ 8 (n=25) | 2x2 dither (n=52) | vs klein, paired [95% CI] |
|---|---|---|---|---|---|---|---|
| 1 | klein VAE | 0.721 | 0.016 [0.000, 0.084] | 0.528 | 0.90-0.94 | 0.137 | |
| 1 | one-step 0.1 | 0.720 | 0.078 [0.026, 0.173] | 0.484 | 0.91-0.99 | 0.194 | −0.001 [−0.021, +0.019] |
| 2 | klein VAE | 0.813 | 0.219 [0.125, 0.340] | 0.630 | 0.96-0.99 | 0.595 | |
| 2 | one-step 0.1 | 0.803 | 0.266 [0.163, 0.391] | 0.591 | 0.98-1.00 | 0.487 | −0.009 [−0.033, +0.012] |
| **4** | klein VAE | 0.845 | 0.469 [0.343, 0.598] | 0.681 | 0.98-0.99 | 0.751 | |
| **4** | **one-step 0.1** | **0.890** | 0.531 [0.402, 0.657] | **0.758** | 1.00 | 0.717 | **+0.046 [+0.018, +0.078]** |
| 4 | one-step 0.3 | 0.826 | 0.203 [0.113, 0.322] | 0.655 | 0.97-0.99 | 0.318 | −0.019 [−0.048, +0.014] |
| 4 | one-step 0.5 | 0.752 | 0.062 [0.017, 0.152] | 0.558 | 0.91-0.98 | 0.097 | −0.093 [−0.130, −0.057] |
| 4 | one-step 0.7 | 0.651 | 0.031 [0.004, 0.108] | 0.441 | 0.81-0.93 | 0.025 | −0.194 [−0.240, −0.150] |
| 4 | SDEdit 0.3 | 0.810 | 0.188 [0.101, 0.305] | 0.623 | 0.97-0.99 | 0.378 | −0.035 [−0.061, −0.007] |
| 4 | SDEdit 0.5 | 0.738 | 0.047 [0.010, 0.131] | 0.538 | 0.91-0.98 | 0.123 | −0.106 [−0.143, −0.071] |

The full table, with k = 1 and 2 at every t, is the probe's output.

**k = 4, and every reading agrees.** Structure climbs with k at every t, and
at k = 1 a 2x2 checkerboard survives t = 0.3 one time in 140 (0.007).

**The comparison is lopsided against Iris, and Iris still wins it.** klein's
column is a noiseless reconstruction, the floor its generator stands on
before its DiT makes any error. Iris's one-step column carries real noise.
At k = 4, Iris through t = 0.1 is **+0.046 [+0.018, +0.078]** over that
floor, and through t = 0.3 it is level within ±0.05 (−0.019
[−0.048, +0.014]), a quarter of the 0.194 that t = 0.7 costs. So the gate's
kill condition ("no k beats klein") is not met, and the body stays.

**Close shades and dither are the stock prior's weak point.** Palettes with
shades under 4 levels apart keep 0.758 at best, against 1.00 for those 8+
apart. Dither halves between t = 0.1 and 0.3 (0.717 → 0.318). A full
SDEdit from 0.3 does a little worse than one step (−0.016 structure), so the
loss compounds along the path rather than averaging out. This is the
headroom the categorical head is for: the stock head is an MSE regressor,
and MSE pays ~10⁻⁴ for a 2-level error. Gate 3 tests whether CE takes it.

**What this does not say.** These are 64 owner-rated images, not the
corpus. The prompt is empty, so the text path is unmeasured. Nothing here
is trained. It reads the pretrained prior's errors, which fine-tuning on
pixel art is meant to shrink.
