# The first bench, at the swap (2026-10-24)

previous: [What to watch in the run](05-what-to-watch-in-the-run.md) · part of [The student's training recipe, reviewed
before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next: [Throughput, checked in the run
(2026-10-25)](07-throughput-checked-in-the-run-2026-10-25.md)

`pre_review.pt` (step 32,340, 9,001 s of train time, raw weights since the EMA did not exist yet, `T_SIZE=0`) drew
scene128 through `probes/student_bench.py` and was scored by `probes/bench.py` on the same table as the Iris arms.
Iris's deploy arm (s128_ddo_cfg4.5) is the reference: pixel_ens 0.558, siglip 0.869, R@1 0.93.

| arm | pixel_ens | siglip | named | R@1 | R@5 | log colours (reals 3.54) | run_px (reals 5.3) |
|---|---|---|---|---|---|---|---|
| CFG 3 | 0.829 | 1.0 | 1.0 | 0.227 | 0.48 | 9.9 | 1.0 |
| CFG 4.5 | 0.853 | | | | | | |
| CFG 3, palette after the fact | 0.791 | 1.0 | 0.945 | | | 4.16 | 3.33 |

Two and a half hours in, the student is far from passing. `probes/student_snap.py` puts the finished samples on a
k-means palette with Iris's Potts. That fixes the colour statistics (log colours 9.9 -> 4.16) but moves pixel_ens
only 0.04, so most of the gap is structure, not colour noise. The palette step will still be needed: the raw x0 never
repeats a colour exactly. CFG 3 beats 4.5. Sprites and simple prompts follow their captions (a sunset, a knight, a
street). The big scenes are mush. The next bench reads `best.pt`'s EMA after about 9 h of train time.

A bug found on the relaunch: the first eval OOM'd in `repa_angle` because its `retain_graph` held both graphs, and
it ran before the 30-minute save, so the interval was lost. On a resume from a checkpoint without an EMA, the averages
started from the random init (eval loss 8.9). All three are fixed in fbbc819. The first eval after the fix gave L_S
0.00162 at t 0.1 and 0.147 at t 0.95, with rho 0.139.
