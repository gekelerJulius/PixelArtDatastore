# Why the MDM stalls: the diagnosis plan and its first readings (2026-11-18, night)

previous: [The MDM part by part](10-mdm-architecture-and-deploy.md) · [index](../8-any-vs-raster.md)
next: [The edge-then-colour model: state and options](12-model-state-and-options.md)

The 180-min eval gained 1.6 DINO FD after 5.4 the hour before, and lone1 sits at 0.11 against the reals' 0.055. Before
changing anything, `probes/palette/mdm_diag.py` (env: `scratchpad/diag.sh`, card queue: `scratchpad/queue121.sh`)
measures where the error is. Each mode answers one fork.

## The three modes

- **`ce`** (CPU-capable). CE at 0.05-0.9 hidden on held-out windows, on train v1 rows and on train v2 rows, split into
  edge pixels (a 4-neighbour of the truth differs) and flat ones, with the plan right, dropped and rolled to another
  window, plus ECE and mean entropy.
- **`ladder`** (card). Real bench windows with a share (1-r) kept, the rest drawn: r 1.0, 0.9, 0.7, 0.5, 0.3, 0.1.
  Reports the five suite numbers per r, lone1 by commit decile, and how many lone pixels were committed after all
  four of their neighbours.
- **`sweep`** (card). Random order, confidence order, T 0.7, T ramping 0.5 to 1, twice the steps, confidence at T 0.7.

## What each reading would say, and the follow-up

| reading | means | next |
|---|---|---|
| ladder: lone1 and struct near the reals' by r 0.5, bad only at r 1 | the early, coarse steps are the problem | edge-then-colour hierarchy, colour-rank masking |
| ladder: lone1 high even at r 0.1 | the late conditionals are wrong | weight the loss toward low rates (weak point 1), wider head (4, 5) |
| lone pixels mostly committed last among their neighbours | the pixel chose to be an outlier with context | head or loss, not the order |
| lone pixels mostly committed before their neighbours | neighbours failed to join | order: structured masks, ReMDM |
| sweep: any sampler cuts lone1 and FD | the net is fine, the draw is the lever | adopt it; train on that mask shape |
| sweep: none moves FD by more than about 2 | the net, not the sampler | capacity or data, per `ce` |
| `ce`: calibrated, edge-dominated, train near held-out | the limit is the net's capacity or steps | train longer, wider full-res path |
| `ce`: train far below held-out | data-limited | more windows, augmentation |

## First readings: `ce` on the 180-min snapshot (n 96 windows a set, CPU)

Held-out CE matches the trainer's (0.463 at 0.1 hidden against its 0.4725), so the script reads the same thing.

| set | CE at 0.1 | CE at 0.5 | CE at 0.9 | edge CE at 0.1 | flat CE at 0.1 | edge share |
|---|---|---|---|---|---|---|
| held-out, plan | 0.463 | 0.605 | 1.044 | 0.823 | 0.022 | 0.55 |
| held-out, no plan | 0.468 | 0.616 | 1.116 | 0.832 | 0.023 | 0.55 |
| held-out, wrong plan | 0.470 | 0.623 | 1.165 | 0.835 | 0.023 | 0.55 |
| train v1, plan | 0.422 | 0.564 | 0.986 | 0.813 | 0.019 | 0.51 |
| train v2, plan | 0.258 | 0.353 | 0.660 | 0.699 | 0.009 | 0.36 |

- **Not overfitting.** Train v1 sits 9% under held-out at 0.1 hidden, 7% at 0.5. The first small sample read 0.18
  against 0.28 only because the pool also holds v2 rows, which are easier (36% edge pixels against 55%). The stall is
  not data-limited at this size.
- **Calibrated.** ECE 0.01 at most rates, 0.03 at 0.9, and mean entropy tracks CE within 0.03. Speckle is therefore
  not miscalibration, as weak point 3 had asked: the per-pixel conditionals are honest.
- **Edges are the whole loss.** At 0.1 hidden an edge pixel costs 0.82 nats and a flat one 0.02, and edges are 55% of
  hidden pixels in the held-out set. The model is at roughly a coin flip between two colours at an outline.
- **The plan barely helps locally.** CE falls 0.005 (1%) at 0.1 hidden, 0.012 at 0.5, and 0.07 (6%) at 0.9; a wrong
  plan is worse than none by about as much. The 10 DINO FD gap between the arms is a global effect (what the scene
  is), not something the per-pixel CE shows.

Reading: the net is honest and not memorising, so a stall means a capacity, steps or sampler limit, and `ladder` and
`sweep` decide which. If `ladder` shows lone pixels are chosen last with full context while the conditionals are
calibrated, the lone pixels are the real data's own rate of lone outliers under a model that cannot see enough to
know when not to make them, which points at weak point 4 (the thin full-res path).

## The 240-min diagnosis (`ladder`, `sweep`, `tgrid` on best.pt, plan arm)

The r 1.0 ladder and the random-order sweep both reproduce the eval (DINO FD 31.86).

| start rate (share hidden) | DINO FD (biased low) | struct_auc | lone1 |
|---|---|---|---|
| 1.0 | 31.86 | 0.893 | 0.116 |
| 0.9 | 16.96 | 0.847 | 0.078 |
| 0.7 | 7.20 | 0.757 | 0.060 |
| 0.5 | 3.25 | 0.610 | 0.055 |
| 0.3 | 1.05 | 0.469 | 0.053 |

- **The error is made early.** From half the window real, the redraw reads as real (lone1 0.055, struct 0.61, the raster
  oracle's 0.62). Only the first half of the draw, with 50-100% hidden, makes the tell. Lone1 is flat across commit
  deciles and lone pixels are no later than any pixel (0.21 against 0.20), so weak point 1 (late steps under-trained)
  and the order story are out.
- **Samplers.** Confidence order: FD 29.8 but lone1 0.179, clip 11.3 (it speckles, and with T 0.7 collapses to FD 61.7).
  512 steps: 29.6. Temperature is the lever, and it trades FD for the probes:

| sampler | dino | clip | struct | lone1 |
|---|---|---|---|---|
| T 1 | 31.9 | 8.7 | 0.893 | 0.116 |
| T 0.9 / 0.85 / 0.8 / 0.7 | 28.3 / 26.5 / 24.5 / 21.7 | 7.9 / 7.6 / 7.6 / 7.6 | 0.895 / 0.905 / 0.920 / 0.953 | 0.067 / 0.050 / 0.037 / 0.022 |
| ramp 0.8 to 1 | 25.9 | 7.5 | 0.888 | 0.052 |
| ramp 0.7 to 1 | 23.0 | 7.1 | 0.908 | 0.037 |
| ramp 0.6 to 1 | 20.4 | 7.3 | 0.937 | 0.026 |
| ramp 0.5 to 1 | 19.1 | 7.8 | 0.952 | 0.018 |

  Below lone1 0.055 the draws are too clean and the struct probe reads them more easily. The ramp 0.8 to 1 is the
  setting that keeps the reals' speckle (DINO 25.9, struct 0.888, the lowest). No sampler closes the gap to 3.8.
- **FD by hour (plan arm, T 1, draw noise about 0.25):** 41.0 (60), 35.6, 34.0, 31.8 (240), 31.05 (300). The last hour
  gained 0.8, below the 1.0 rule, so training stops as a stall. CE at 10/50/90% hidden: 0.4498 / 0.5856 / 0.9907.

**Next test (queue123, `RP=2`, out `scratchpad/mdm3`).** The ladder puts the error at high hide rates, and CE there is
twice the low-rate CE, while training draws the rate uniformly. `RP=2` draws it as U^(1/2), density 2r. One train-hour
from the 300-min checkpoint, eval at 360, against the plain curve's expected 30.3-30.8. A gain beyond that means high
rates were under-trained; none means capacity or the formulation (part 10's options 1-3).

**Result of `RP=2` (360 train-min, plan arm).** DINO FD 29.31 (31.05 at 300), CLIP FD 7.89 (8.24), noplan 39.55 / 11.53
(41.48 / 11.93), struct_auc 0.870, lone1 0.115 (unchanged). A gain of 1.7 against the plain curve's 0.5-0.8, with draw
noise about 0.25. Held-out CE at 90% hidden fell 0.9907 to 0.9676 and at 50% 0.5856 to 0.5786, while at 10% it rose
0.4498 to 0.4506. High hide rates were under-trained, and the skew buys FD without a late-step cost. Speckle is
unchanged, so the loss skew helps the coarse stage, not the tell that lone1 measures. Continued as queue124 (`RP=2`,
resumes mdm3, to 480 train-min, evals at 420 and 480).

**The RP=2 net at 420 train-min** (`ladder`, `tgrid` on last.pt). FD stopped at 29.3 (360) / 29.1 (420, two draws),
while CE kept
falling. The ladder's biased-low FD improved 12-18% at every start rate (r 0.9: 16.96 to 13.90, r 0.7: 7.20 to 5.95, r
0.5:
3.25 to 2.66), with the same shape, so the first half of the draw is still where it breaks. Samplers on it, plan arm:
ramp 0.8 to
1 gives DINO 22.1, CLIP 6.87, struct 0.868, lone1 0.052 (T 1: 29.4 / 7.90 / 0.868 / 0.118), so it is now a free 7 FD at
the reals'
speckle. T 0.9: 24.2 / 6.81 / 0.855 / 0.067, struct lowest seen. Ramp 0.5 to 1: 16.6 but struct 0.945. The run resumes
to 600 min
(queue126) while the next build is discussed.

## Edge-then-colour (owner, 2026-11-19): the build and the oracle arm

**RP=2 to 600 train-min** (plan arm, T 1): DINO FD 29.3 (420), 27.2 (480), 27.2 (540), 25.2 (600); CLIP 7.84, 7.40,
6.90, 6.76; lone1 flat at 0.115-0.119. The 420 plateau was a pause, and the net was still gaining 1-2 an hour.

**The split.** An edge is a same-colour *link*: a pixel equals its right or its down neighbour (two binary variables
a pixel, `links()` in `mdm.py`). The link map is the window's region partition, palette-free, so every outline and
speckle decision lives in it. Stage B colours the pixels given the links; stage A draws the links.

- **Stage B (`mdm.py`, `LINKS=1`, `INIT=` a warm start).** The same net with the two link channels added to the stem
  (zero-initialised from the RP=2 net), trained on the real links. Evaluated with the real links, it is the oracle arm:
  the best any link generator could give. Queue128, out `scratchpad/mdm4`.
- **Stage A (`links_mdm.py`, queue129, out `scratchpad/links1`).** `LinkNet`: the same trunk on (known links, known
  mask, inside) plus the plan, two logits a pixel, BCE on hidden links, the same `RP=2` skew, a linear random-order
  draw (rule 11). Its eval draws the links, colours them with stage B (the 30-min checkpoint, `stageB_30.pt`) and scores
  the full suite: the end-to-end A+B number, with the real plan and the oracle palette as before.

**Oracle arm at 30 train-min (plan arm, real links):** DINO FD 14.83 / 14.98 (two draws), CLIP FD 3.74 / 3.77,
struct_auc
0.882, stat_gap 0.29, lone1 0.065, clip_probe 0.929-0.937, dino_probe 0.967-0.969. Against 25.2 / 6.76 / 0.864 / 0.82 /
0.115 / 0.986 / 0.996 without links. The probes drop below 0.99 for the first time, and stat_gap and lone1 fall by
two thirds. Held-out CE at 10/50/90%: 0.104 / 0.170 / 0.482. It is still short of the floor (3.8 / 1.3) and of the
raster
oracle's 9.07 / 3.3, so colouring given a perfect partition still has an error, and the oracle was still improving at 30
min. Stage B was stopped there to start stage A.

**Stage A + B end to end (links1, 30 + 30 train-min).** DINO FD 31.1 at A's 30 min and 29.2 at 60 (CLIP 9.2, 8.5; struct
0.93; lone1 0.05-0.06; probes 0.995-1.0), against 25.2 without links and 14.8 for the oracle. A's drawn links are close
to
the real totals (link share 0.730 against 0.722 at 60 min) and its link BCE was still falling, so this is a start.

**CPU diagnosis (`links_diag.py`, 16 held-out windows, A and B at 30 min).** Where does the oracle gap sit?

| | real | A's links | B given real | B given drawn | constrained, real | constrained, drawn |
|---|---|---|---|---|---|---|
| link share | 0.782 | 0.763 | 0.732 | 0.706 | 0.788 | 0.805 |
| lone pixels | 0.034 | 0.036 | 0.040 | 0.048 | 0.034 | 0.036 |
| regions a window | 182 | 197 | 262 | 312 | 181 | 196 |
| area in regions of 256+ px | 0.50 | 0.61 | 0.30 | 0.23 | 0.50 | 0.62 |
| impossible 2x2 loops | 0 | 0.014 | | | | |
| links obeyed | | | 0.933 | 0.921 | 0.994 | 0.958 |

- **Stage B ignores about 6% of its joins**, even with the real links, so big flat regions fragment (0.50 of the area in
  big regions becomes 0.30). B is 30 min trained, and "copy my joined neighbour" is not yet learned. A's drawn links
  cost
  B little extra (0.921 against 0.933).
- **Drawn links are nearly right.** Totals and region count are close, with 1.4% impossible loops and too much area in
  big
  regions (0.61 against 0.50).
- **Enforce the links while drawing** (`draw_c`, no training): a committed pixel's colour goes to its whole joined
  region,
  and a cut forbids a committed neighbour region's colour for the whole region. Given the real links this reproduces the
  real partition almost exactly (181 regions, 0.504 big, lone 0.0335, 99.4% obeyed). The first version checked only the
  pixel's own four neighbours and over-merged (extra joins 2.6%), the region-level check fixed it. With drawn links the
  residual 4.2% is A's contradictions (a cut inside a joined region).
- **What is left is A's structure**: the 1.4% loops and big regions that are too big. The FD of the constrained sampler
  is
  the next card measurement.

**Card FD of the constrained sampler (`links_mdm.py` EVAL_ONLY, A at 120 min, B at 30 min, plan arm).**

| links | colour draw | DINO FD | CLIP FD | struct | stat_gap | lone1 | probes (clip / dino) |
|---|---|---|---|---|---|---|---|
| A, bias 0 | plain | 28.5 | 8.02 | 0.922 | 0.33 | 0.059 | 0.994 / 0.998 |
| A, bias 0 | constrained | 26.6 | 8.92 | 0.849 | 0.39 | 0.047 | 0.998 / 1.000 |
| A, bias -0.3 | plain / constrained | 32.1 / 34.0 | 9.7 / 9.0 | 0.96 | 2.7-3.0 | 0.21 | 0.997 / 1.000 |
| real (oracle) | plain | 15.0 | 3.77 | 0.883 | 0.29 | 0.065 | 0.937 / 0.969 |
| real (oracle) | constrained | **9.10** | **2.94** | **0.712** | 0.47 | 0.055 | 0.890 / 0.917 |

- **The ceiling is excellent.** Perfect links plus the constrained sampler give 9.1 / 2.94 from a stage B trained 30
  min,
  as good as the raster chain's oracle arm (9.07 / 3.31). Nearly all of the 26.6 against 9.1 is A's links.
- **A bias on the link logits is the wrong lever.** It compounds through the sequential draw (0.3 moved the link share
  from 0.73 to 0.51). A's totals are already near real at bias 0 (0.731 against 0.722), so calibration is dropped.
- **The constrained draw gains 1.9 FD and 0.07 struct** with real A links, and costs a little colour (CLIP, stat_gap).
- **Diagonals would add information** (`links_diag8.py`, 64 held-out windows): 7.1% of pixels have no same-colour
  4-neighbour, and 58% of those (4.1% of all pixels) have a same-colour diagonal (dither, thin diagonal lines).

**Arms in flight (2026-11-19).** links4 continues stage A from 120 min with the constrained eval, as the baseline for
+60 min. links5 (`links_mdm2.py`: `NL=4` diagonals, `SELF=1` self-conditioned soft links, warm-started from the 120-min
weights, verified to reproduce the old net's logits) trains 60 min from the same point. Both are scored with the
constrained draw, and links5 dumps its drawn link maps (`links_<step>.npz`) for CPU diagnosis. `draw_c` joins regions by
diagonal links and forbids a colour across any cut kind. If links5 wins, `links_mdm2.py` replaces `links_mdm.py`.

## Edge-then-colour: the queue of next steps and fixes (2026-11-19, ranked)

Owner-approved order is 1 to 6 to 9. Each line is a step with its test, so it can be picked up cold.

1. ~~Card FD of the constrained sampler~~ done (26.6 against 28.5 plain, oracle 9.1). Plan was: `draw_c` in
   `links_diag.py`) on A (120 min) + B (`mdm4/stageB_30.pt`), beside
   the plain B draw. Needs an eval-only mode in `links_mdm.py` (after links1 ends). Gate: A+B below the 25.2 of the
   no-links run (600 min) makes edge-then-colour the lead line. Compare at equal train time too (A+B total 150 min).
2. **Longer stage B.** The oracle was stopped at 30 min (FD 14.8, still falling, 93% of joins obeyed). Resume `mdm4`
   to 2 h. Its FD is the ceiling for any link generator.
3. ~~Draw-time calibration of A's links~~ dropped: a logit bias compounds through the draw, and the totals are already
   near real.
4. **More stage A training.** Link BCE fell 0.227 to 0.208 (50% hidden) from 30 to 60 min and was still falling.
5. **Soft self-conditioned links.** A is shown its own previous probabilities for uncommitted links, so the map
   sharpens step by step. B trains on a mix of hard and noisy-soft links and accepts a soft map. Not full continuous
   diffusion (worse than masked discrete on binary data, loses the clean commit of rule 11).
6. **Two-ended heads**: four logits a pixel (right, down, left, up), averaged per link at draw time. A free ensemble.
   Expected gain modest, both ends see the same window.
7. **Diagonal links** (down-right, down-left; longer reach for dither periods). A checkerboard has every 4-link cut,
   so the 4-link map cannot tell dither from noise. Costs twice the variables (more steps or a larger share a step).
8. **Contradictions in drawn maps** (1.4% impossible 2x2 loops, 4.2% of links not obeyed by `draw_c`): repair at
   draw time by confidence, or add diagonals so a broken triangle is a checkable constraint.
9. **Joint net**: one trunk, colour logits and link logits, independent hide rates for the two kinds, link schedule
   leading the colour schedule (lag infinity is today's A then B), loss weight between colour CE and link BCE,
   warm start from B with a new link head, soft links as self-conditioning. Do it after 1 shows the split pays.
10. **A's regions are too big** (0.62 of the area in 256+ px regions against 0.50): look at a region-size term or at
    the late steps of A once calibration (3) is in.
11. **Statistics loss** on the expected lone share, only if calibration (3) does not close it.

**Plumbing and deploy.** `mdm_diag.py` does not pass `lk` yet. The ramp 0.8 to 1 sampler (420-min FD 22.1 against 29.3)
should be a second eval setting beside T 1. The deploy gaps stay open: the real plan and the real palette are used in
every arm, so a plan prior and the palette sampler need an end-to-end arm. Restart the pipeline (`./run-all.sh`) when
the
card is released.

**Held back from part 10:** colour-rank masking, subject mask or recolour segments (measure the partial-recolour share
on
CPU first), ReMDM. The plain `RP=2` run (`mdm3/last.pt`, 600 min, gaining 1-2 FD an hour) can resume if the card idles,
and is the equal-time baseline.

## What holds the gap open, and the big-step plan (owner agreed, 2026-11-19)

The oracle's 9.1 is not a target that fixing A's flaws reaches. The real links carry the exact segmentation, so the
oracle's gap to A is the generation problem itself: A must invent every outline from a plan that holds one DINO
vector per 4x4 block. A+B at 150 min (26.6) matches the plain MDM at 600 min (25.2), so the split made learning about
4x cheaper but did not remove the hard part. Link fixes (diagonals, self-conditioning, loops) are expected to give 2-4
FD points each, not 15. The real-against-real floor is 3.8 DINO, so the end goal is near 4, not 9.1. Every arm still
uses the real plan and palette, so the deploy numbers will be worse.

Big-step levers, in order (each is a step 4 variant, so it slots in after the links5 read):

- **B1. Long stage A run.** A is palette-free and cheap, and had about 2 h of training. Keep training while it gains.
  Rule: continue while the hourly eval gains at least 1.0 DINO FD (about 4%) or the held-out link BCE falls 0.002 or
  more; stop after two evals in a row below that, then take B2. Resume from `last.pt` with a larger `TRAIN_S`.
- **B2. A larger A.** If B1 stalls with the BCE flat, widen or deepen the trunk (D 384 to 512, 8 to 12 layers) with a
  warm start, since the net has room before it is capacity-bound. Test: BCE at equal train time.
- **B3. A finer plan for A.** The plan is the only place outline position enters. Add a 2x2 contour or edge-density
  channel (from the real window in training; a plan prior or a coarse-to-fine plan at deploy). Test: A's
  link BCE and FD with the finer plan against the 4x4 plan. This adds a deploy gap, so it needs its own prior.
- **B4. Joint net** (step 9), once A and B are both long-trained, to remove joins B ignores and cuts that clash.
- **B5. Deploy arm.** Plan prior and palette sampler end to end, to get the honest number.

If links5 ties, keep the v2 code (free at draw time) and spend the card on B1. If it loses, run `NL=4 SELF=0` to
separate the two changes first.
