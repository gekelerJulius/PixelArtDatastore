# Draw steps and link logic: what the sweeps showed (2026-11-19, night)

previous: [The edge-then-colour model: state and options](12-model-state-and-options.md) ·
[index](../8-any-vs-raster.md)

This part records the draw-time experiments on the harness run (`links_mdm4.py`, job links8d): how many steps each stage
should draw, what the mismatch between A's links and B showed, and the link logic A breaks. Every number is the plan
arm, oracle plan, 256 bench windows, A+B constrained. The noise floor is about 0.4 DINO FD (the same weights twice read
20.66 and 20.30).

## A's draw steps (weights at step 48581, B 256 steps)

| A steps | DINO FD | CLIP FD |
|---|---|---|
| 64 | 31.7 | 10.3 |
| 256 | 20.4 | 6.89 |
| 512 | 17.5 | 6.43 |
| 1024 | 14.9 | 6.12 |
| 2048 | 14.2 | 6.02 |

Draw time is linear in steps (98 s at 256, 778 s at 2048). More steps remove parallel-commit error, and the gain
shrinks fast after 1024 (0.7 for the last doubling). Struct AUC reaches the oracle 0.712 at 1024 steps, so it is
B-limited. Temperature 0.7 over-joins and 1.3 under-joins and speckles; T stays 1.0 until the model plateaus. The new
default is `ASTEPS=512` (about 7 min of eval, near the 10% card limit).

## B's draw steps (weights at step 68785, A 512 steps, plain)

| B steps | DINO FD | CLIP FD | struct AUC | stat_gap |
|---|---|---|---|---|
| 1 | 17.48 | 6.56 | 0.764 | 0.333 |
| 2 | 17.22 | 6.15 | 0.745 | 0.314 |
| 4 | 17.43 | 6.06 | 0.724 | 0.315 |
| 8 | 16.71 | 5.96 | 0.704 | 0.180 |
| 16 | 17.58 | 6.09 | 0.680 | 0.145 |

On the step 64677 weights: 16 steps 18.17, 32 18.16, 64 18.09, 256 18.74, 512 18.83, 1024 19.69 DINO FD; struct AUC
0.673, 0.675, 0.696, 0.721, 0.734, 0.742. B gets worse with more steps, the opposite of A, with the optimum at 8 to 16.
The old default of 256 cost about 0.6 FD and 0.05 struct AUC. Why is not tested; a guess is that B's own sampling
errors accumulate through the context of later steps (exposure bias in B, which was trained on real contexts). The
default is now `DSTEPS=16` (`scratchpad/queue136c.sh`). At step 80791 (300 train-min) this setting reads DINO FD
16.17, CLIP 6.12, struct 0.687, stat_gap 0.170.

## B is not hurt by A's draws, A's links contradict themselves

`probes/palette/links_mismatch.py` (CPU, 16 held-out windows): B given real links and B given A's drawn links give
the same lone-pixel share (0.033, 0.029) and region count (107, 107). B obeys the real links 0.991 and A's 0.940.

`probes/palette/links_consistency.py` counts the cuts whose two pixels the other links join. Real maps have none,
because links come from colours. A's drawn links, on 256 bench windows:

| checkpoint (A steps) | cuts contradicted | area in regions of 256 px or more (real 0.467) |
|---|---|---|
| step 8116 (256) | 23.3% | 0.624 |
| step 16242 (256) | 21.9% | 0.605 |
| step 32506 (256) | 20.4% | 0.599 |
| step 48570 (256) | 20.3% | 0.601 |
| step 48985 (2048) | 17.0% | 0.600 |

It falls with training and steps and then plateaus, so parallel commits are only a few points of it: the net does not
learn the logic, and a join path around a cut can be longer than its view.

## The consistent draw

`probes/palette/links_consistent.py` commits each link through a union-find with the cut pairs between regions: a join
between regions a committed cut separates becomes a cut, a cut inside one region becomes a join, and a step's links are
resolved one after another. About 0.3% of links are corrected. Contradicted cuts fall to 0.0000. On the step 68785
weights (B 16 steps):

| A draw | DINO FD | CLIP FD | struct AUC | stat_gap | lone1 | regions | area in big regions |
|---|---|---|---|---|---|---|---|
| plain | 17.58 | 6.09 | 0.680 | 0.145 | 0.0498 | 121 | 0.600 |
| consistent | 19.33 | 5.76 | 0.686 | 0.310 | 0.0585 | 175 | 0.394 |

A flips from over-merged to over-split, with the real maps (149 regions, 0.467) in between: the forced cuts become
context, and A then cuts more downstream. CLIP FD gains, DINO FD pays. It stays an option, off by default. Next is a
join bias under the consistent draw so that regions and big-region share match the real maps (A-only draws, no B).

## Training state and what follows

A at 300 train-min: DINO FD gained 1.4 in 45 min (17.58 to 16.17) while the held-out link BCE gained 0.001-0.002 an
hour (10/50/90%: 0.0250 / 0.0656 / 0.3074), so training goes on until two evals in a row gain under 1.0 DINO FD and
0.02 tracking. B has 30 train-min and is frozen; with real links it reads 9.1 against the real-image floor 3.8, so B
has about 5 FD of room. Order: A to a stall, B alone with its own evals, B fine-tuned on A's draws, then the sources of
the oracle inputs (plan prior, caption, palette sampler) and joint or sequential end-to-end training (owner).
Every eval's sheet is `OUT/sheet_<step>.png` (harness, `docs/rules/gpu.md`).

## Stall rule for A (revised twice)

Declare A stalled only when all three hold: (1) no main metric (DINO FD, CLIP FD, struct AUC) set a new best at this
eval, (2) the least-squares trend over the last 3 to 4 evals is not downward on any of them (DINO FD under about 0.4
per train-hour, struct AUC and CLIP FD flat), (3) a sanity read: a lone new best that comes with the other metrics
getting clearly worse does not extend the run, and neither does a gain under the noise (DINO FD 0.4). Owner decision
2026-11-20, in combination with the 2026-11-19 trend rule. The earlier rule (two evals under a gain of 1.0) could stop
a run that was still improving.

At 420 min (step 113005) DINO FD 15.702, CLIP FD 5.511 and struct AUC 0.660 were all new bests, so A trains on.
