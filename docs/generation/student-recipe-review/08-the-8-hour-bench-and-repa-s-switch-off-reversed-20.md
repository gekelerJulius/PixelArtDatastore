# The 8-hour bench, and REPA's switch-off reversed (2026-10-25)

previous: [Throughput, checked in the run (2026-10-25)](07-throughput-checked-in-the-run-2026-10-25.md) · part of [The
student's training recipe, reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next:
[Why 15 h was worse than 8 h, and the recipe that fixes it
(2026-10-25)](09-why-15-h-was-worse-than-8-h-and-the-recipe-that-fi.md)

REPA's rho rule fired at -0.008 (step 115,442, 28,802 s). `best.pt` at that step and `last.pt` 7,200 s later were
both drawn on scene128 at CFG 3 and scored by `probes/bench.py`:

| checkpoint | pixel_ens | siglip | R@1 | R@5 | recall | precision |
|---|---|---|---|---|---|---|
| 2.5 h, raw weights, pre-review | 0.829 | 1.0 | 0.227 | 0.48 | 0.058 | 0.242 |
| 8 h, REPA just off | 0.726 [0.665, 0.785] | 0.999 | 0.461 | 0.80 | 0.112 | 0.547 |
| 10 h, REPA off for 2 h | 0.734 [0.668, 0.794] | 0.999 | 0.406 | 0.73 | 0.098 | 0.641 |
| 15 h (54,004 s), REPA off for 5 h, then back on for 2 h | 0.798 [0.743, 0.850] | 0.998 | 0.453 | 0.73 | 0.110 | 0.633 |

With REPA, the 5.5 h before the switch-off took pixel_ens from 0.829 to 0.726 and doubled R@1. In the 2 h without it,
pixel_ens did not move (+0.008 [-0.022, +0.042] paired) and R@1 fell 0.055. L_S was flat for 4 h: low t
improved 8% and stopped, while high t (layout) got 1% worse. HASTE's gradient angle was the wrong stop signal
for this model, at least at 10 h. The run resumed from `last.pt` with `REPA_RHO=-inf`, which keeps REPA on.

The samples follow their prompts and compose (a warrior, a framed window, a tower in a canyon). They are still
smeared fills and not pixel clusters, with no dithering and colours off any palette. SigLIP separates them from the
reals at 0.999.

At 15 h, pixel_ens is *worse* than at 8 h: +0.073 [+0.048, +0.098] paired, while R@1 recovered to 0.453. All of
the critic's eight surest fakes are flat fills in a pure saturated colour: a figure on magenta, and whole skies
and walls in key yellow, red and violet. That is the unnamed key the corpus taught on 6% of rows, plus the key
specks on another 13% (student-data-review.md). Measured, it is a part and not the whole: pixels within 40 of a key
colour are 4.2% of scene128's reals, 6.6% of the 8 h draws, 6.4% at 10 h and 7.2% at 15 h. Images more than 20% key are
7.0%, then 10.9%, 10.9% and 12.5%. The fix (`student.composite`, `repair`) is on the corpus the trunk resumes on.
It does not explain the regression: the next section does.
