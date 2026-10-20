# Evaluation


`pad bench gen`, in the spirit of `pad/bench.py` — measure, do not guess. The
store makes metrics available here that are not available to anyone else.

| Metric | How |
|---|---|
| **Grid integrity** | round-trip the output through `clean`. Does it find a consistent `pixel_scale`, and what fraction of pixels change when snapped? This is what separates pixel art from pixel-styled, and `clean` is the only tool that measures it |
| **Palette discipline** | output `n_colors` after clean vs. the count requested in the prompt. Never exact colour equality: klein's VAE drifts every colour 2-4 levels (§ 14jn), so colour is scored within a tolerance, and every sprite row is reported by its palette's closest-shade gap |
| **Prompt adherence** | SigLIP2 cosine (generation, prompt), the space `align` already scores in |
| **Identity retention** | SigLIP2 cosine (generation, reference), **calibrated against** the cosine between two real frames of the same animation group — that gives a ceiling, not a bare number |
| **Is it pixel art** | `medium.notpix_of` on the outputs' SigLIP2 vectors, the number the gate reads (§ 14de) |
| **Dithering** | `dither.of` rate per conditioning value against the training set's at the same `pref_pred` band, a speckle share (isolated near-colour pixels in no checkerboard) and the off-palette-midpoint share ([dithering.md](dithering.md), § 14jo) |
| **Alpha correctness** | fraction of alpha values that are 0 or 255 |

Hold out whole groups. Report per-phase-checkpoint, not just final.

Every sprite row is scored for three generators on the same prompts: klein's
sprite arm with `clean` after sampling, the same with the grid snap inside
the sampler, and the from-scratch model (TODO 156, 157). The third is kept
only if it beats the better of the first two.

TODO 92 adds the set-level rows this table lacks - memorisation against the
training set's nearest neighbour, FD per resolution bucket, colour-count and
size histograms, and a blind side-by-side of two checkpoints - and is build
step 2.
