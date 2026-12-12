# Guidance scale and noise-split sampling are not a lever (2026-10-25)

previous: [Restarts with a falling peak, and WSD-S adopted
(2026-10-25)](11-restarts-with-a-falling-peak-and-wsd-s-adopted-202.md) · part of [The student's training recipe,
reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next: [The 1 h gate: a 1,800 s
release is enough, and the trunk has stalled at 2e-4
(2026-10-25)](13-the-1-h-gate-a-1-800-s-release-is-enough-and-the-t.md)

Before the cooldown result, two sampling-side fixes for the 15 h regression were queued: a lower CFG, and splitting
the trajectory between checkpoints (one checkpoint above a noise level, the other below it, `s<hi>hi_<lo>lo_<t%>`).
All arms were drawn on `scene128` and scored by `probes/bench.py` on the CPU (`scratchpad/chain_bench.sh`).
Pixel_ens is the pixel discriminator's AUC, so lower is better, and the brackets are paired 95% bootstrap intervals.

| arm | pixel_ens | vs `repa_54k` (15 h, CFG 3) | vs `cool_r` (5,400 s cooldown) |
|---|---|---|---|
| CFG 1, 15 h | 0.818 | +0.036 [-0.038, +0.106] | +0.138 [+0.041, +0.228] |
| CFG 2, 15 h | 0.790 | -0.010 [-0.060, +0.038] | +0.092 [+0.011, +0.169] |
| CFG 2.5, 15 h | 0.781 | -0.007 [-0.040, +0.026] | |
| CFG 1, 8 h | 0.764 | -0.015 [-0.094, +0.058] | |
| CFG 2, 8 h | 0.706 | -0.073 [-0.126, -0.024] | +0.030 [-0.049, +0.108] |
| best split (8 h above t 0.85, 15 h below) | 0.773 | +0.004 [-0.027, +0.035] | |
| worst split (15 h above t 0.85, 8 h below) | 0.734 | -0.054 [-0.087, -0.018] | |

CFG 2 on the 8 h checkpoint ties `best_9h` at CFG 3 (-0.000 [-0.055, +0.050]), so guidance scale moves nothing
within ±0.05, which is half of what the cooldown bought. Lower guidance hurts the 15 h checkpoint. No split beats
the better of its two checkpoints alone. SigLIP stays at 0.998-1.000 on every arm. The regression was in the
weights, as the cooldown section found, and no sampler change gets it back. CFG 3 stays the default, and the
split sampler is not built.
