# Autoguidance on g15_r: no arm helps SigLIP, which is what it was for (2026-10-26)

previous: [WSD-S cycle 2 at 1e-4: a tie again, so the trunk has stalled on the bench
(2026-10-26)](16-wsd-s-cycle-2-at-1e-4-a-tie-again-so-the-trunk-has.md) · part of [The student's training recipe,
reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next: [The palette finish's Potts
weight, refitted to the student's speckle (2026-10-26)](18-the-palette-finish-s-potts-weight-refitted-to-the.md)

Autoguidance (Karras et al. 2024) puts a weaker copy of the model in CFG's unconditional slot, so the guidance pushes
away from that copy's errors rather than from the unconditional image. The claim is better composition at the same
fidelity, which is SigLIP's gap. `GUIDE=CKPT[:W]` in `probes/student_swap.py`, the guide's EMA, 50 steps, scene128:

| arm | guide | CFG | pixel_ens | SigLIP |
|---|---|---|---|---|
| g15_r (plain CFG 3) | - | 3 | 0.682 [0.613, 0.748] | 0.997 |
| ag9_2 | best_9h (115k steps) | 2 | 0.604 [0.535, 0.676] | 1.000 |
| ag9_3 | best_9h | 3 | 0.755 [0.698, 0.815] | 1.000 |
| ag36_2 | last_36k (153k steps) | 2 | 0.627 [0.558, 0.698] | 1.000 |

Paired against g15_r, pixel is -0.078 [-0.174, +0.010] for ag9_2, +0.073 [+0.005, +0.144] for ag9_3 and -0.055
[-0.144, +0.033] for ag36_2. SigLIP moved +0.002 to +0.003, each interval just clear of zero, so every arm is
slightly worse on the critic it was meant to fix. At CFG 2 the pixel side may gain about as much as deploy's
palette finish gains, but the bound includes zero. The palette-finished arms did not run: the chain piped
`student_pal` into `tail -0`, which killed it with a broken pipe. Autoguidance is not the lever for object
coherence here. Our weak nets are earlier checkpoints of the same run, and those share the strong net's object
errors, so pushing away from them does not push toward coherent objects. The next lever is adversarial post-training.
