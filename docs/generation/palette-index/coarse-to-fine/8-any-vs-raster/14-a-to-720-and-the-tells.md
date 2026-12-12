# A to 720 minutes, seed noise and what the critics still see (2026-11-20)

Stage A (`probes/palette/links_mdm5.py`, NL 4, CNT 1, SELF 1, out `scratchpad/links2c`) trained on at constant LR 3e-4
under the stall rule of [part 13](13-draw-steps-and-link-logic.md). Stage B is the frozen 30-minute oracle net
(`scratchpad/mdm4/stageB_30.pt`), colouring with `draw_c`. Each eval draws A at 512 steps and B at 16, on 256 bench
windows of whole 64 px scenes.

## The evals

| train-min | step | DINO FD | CLIP FD | struct AUC | held BCE 50% | DINO probe |
|---|---|---|---|---|---|---|
| 420 | 113005 | 15.702 | 5.511 | 0.660 | 0.0643 | 0.994 |
| 480 | 129085 | 14.048 | 5.217 | 0.663 | 0.0644 | 0.995 |
| 540 | 144996 | 14.245 | 5.145 | 0.652 | 0.0637 | 0.996 |
| 600 | 161055 | 15.872 | 5.303 | 0.650 | 0.0631 | 0.998 |
| 660 | 176982 | 14.892 | 5.470 | 0.655 | 0.0631 | 0.994 |
| 720 | 193027 | 12.875 | 4.956 | 0.658 | 0.0627 | 0.992 |
| 720, seed 100 | 193027 | 13.667 | 5.198 | 0.667 | 0.0627 | 0.992 |

The FD path is not monotone: 600 and 660 read worse than 480, then 720 set new bests on both FDs. The held-out
link BCE fell on every eval, which is why the stall rule now counts it (owner, 2026-11-20): a new best on any of
DINO FD, CLIP FD, struct AUC or BCE at 50% hidden (by at least 0.0003) extends the run. A stall needs 4 hourly evals
in a row with no new best, then a second seed on that checkpoint before the decision.

**Seed noise.** The 720 weights read twice (A and B draw seeds 0 and 100) differ by 0.79 DINO and 0.24 CLIP, so one
read is good to about ±0.55 DINO and ±0.17 CLIP. Part of the 480-to-660 wobble is that noise. Routine evals stay one
seed, and every decision gets a second.

## What the critics still see

**Statistics.** `probes/palette/critic_tells.py` fits per-statistic AUCs and two critics over 20 image statistics
(720, seed 100):

| tell | AUC | real | draw |
|---|---|---|---|
| area in regions of 256+ px | 0.622 | 0.379 | 0.495 |
| share of the top colour | 0.600 | 0.355 | 0.436 |
| area in regions of 17+ px | 0.371 | 0.165 | 0.122 |
| checker | 0.574 | 0.0145 | 0.0129 |
| all statistics, logistic | 0.682 | | |
| all statistics, boosted trees | 0.753 | | |

The draws merge too much into few large regions and lose the mid-size ones. That is the leak: one wrong join across a
boundary merges two regions (`link_errors.py`: area in 256+ px regions 0.553 drawn against 0.467 real).

**Scale.** `probes/palette/scale_probe.py` NEAREST-subsamples reals and draws and reruns the suite's linear probes.
At 64 px they read CLIP 0.979 and DINO 0.992, at 32 px 0.919 / 0.955, and at 16 px 0.827 / 0.875. The probes still
separate at 16 px, so layout and colour composition are a strong tell, not only pixel detail. Subsampling also throws
information away, so this does not split the tell cleanly between A and B.

## Repairs and why they are not the target

Two corrections run at draw time:
- `draw_c` forces every join to one colour and overrides cuts that a path of joins contradicts.
- The leak cut (`probes/palette/leak_cut.py`, `LEAK_CUT=32`) cuts a join that is a bridge between two parts of at
  least 32 px.

`probes/palette/link_corrupt.py` fits a corruption model of A's errors to real links: 0.4% of real cuts flipped to
joins and 4% of real joins to cuts match A's region statistics best. Under `draw_c` a B fine-tuned on such links
cannot undo a leak, since the leaked join is forced.

The owner's view (2026-11-20): both corrections treat the symptoms of an imperfect A. The target is an A whose maps
need neither, and a B trained on A's own outputs that copes with what is left. B might even read a contradiction as a
signal of a hard or detailed spot. So the corrections are re-tested at every decision point.

**Contradictions over training.** The share of cut links whose ends a path of joins connects (`link_errors.py`
`contradict`; 0 on real maps):

| train-min | 30 | 60 | 120 | 180 | 300 | 420 | 540 | 660 | 720 |
|---|---|---|---|---|---|---|---|---|---|
| contradict | 0.229 | 0.222 | 0.207 | 0.175 | 0.178 | 0.164 | 0.155 | 0.152 | 0.140 |
| 2x2 violations | 0.0069 | 0.0068 | 0.0062 | 0.0033 | 0.0040 | 0.0033 | 0.0032 | 0.0034 | 0.0032 |

A cures its own contradictions, but slowly: about one point every two hours late in the run. The local 2x2 violations
halved by 180 minutes and have stayed flat since. What is left is long-range, the leaks through merged regions.

**Do contradictions mark detail?** `probes/palette/contradiction_detail.py` bins 8x8 cells by the real window's cut
density (A draws on the real plan, so location pairs). At 720 the contradicted share of A's cuts is 0.155, 0.143,
0.145 and 0.120 from the flattest quartile to the most detailed (seed 100: 0.179 to 0.125). The cell correlation is
0.053 and 0.025 over 10,939 cells (±0.02). Within a band of drawn cut density, real detail does not predict them
either. So at the 8 px scale a contradiction does not mark a detailed spot. It is spread evenly, and the flattest
cells carry the most: there A draws 2.4 times the real cuts (0.115 against 0.047), and those spurious cuts get
contradicted.

The leak queue (`scratchpad/queue_leak.sh`) reads the 720 weights three more ways:
- uncorrected (`CONSTRAINED=0`, no cut, seed 0);
- with the cut, at seeds 0 and 100.

Each read is paired with a 720 read above. The cut becomes a fixed draw step only if it gains at least about 1 DINO
on both seeds. The statistics critics are rerun on all three. The results, and the cut not adopted, are in
[part 15](15-a-to-840-draw-order-and-the-oracle.md).
