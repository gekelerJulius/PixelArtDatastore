# The prior's palette, plan cooling, A's region count, and where the image tell is (2026-11-21)

End-order step 4 asked whether the scene prior causes the chain's colour-count and value-range gap. This part reads
the prior's palette, then the plan statistics under the deploy sampler's cooling. Next comes the count A is given,
and whether A draws the region count that count implies. Last, it asks whether the image probes' tell lies in A's
structure or in B's colouring of it.

## The prior's palette matches real (`probes/palette/prior_palette_read.py`)

On the scorer's 512 held scenes (one window each, real caption), each drawn palette is paired with its scene's real
palette. Two seeds, T 1.0 and the deploy sampler (`COLD_P 0.8:0.3`, `COLD_PAL 1:0`) give the same picture.

| drawn − real, paired (95% CI) | T 1.0, seeds 1000 / 1001 | deploy, seeds 1000 / 1001 | real IQR |
|---|---|---|---|
| colour count | −0.33 ± 1.28 / +0.38 ± 1.29 | −1.29 ± 1.26 / −0.58 ± 1.24 | 14.0 |
| Oklab L range | +0.022 ± 0.020 / −0.003 ± 0.019 | +0.011 ± 0.019 / −0.007 ± 0.019 | 0.327 |
| L mean | +0.002 ± 0.008 / +0.006 ± 0.008 | +0.001 ± 0.008 / +0.003 ± 0.009 | 0.116 |
| chroma mean | +0.001 ± 0.003 / −0.000 ± 0.003 | +0.002 ± 0.003 / −0.000 ± 0.003 | 0.046 |

- **The palette is null.** The colour-count CI excludes a shift of about 0.1 of the real IQR, and the L-range CI one of
  about 0.06. Each side has fewer colours than real in about half the scenes, and more in the other half.
- **The chain's colour-count gap is B's**, as part 16 found from the other side. B's eval now prints it every hour.

## Plan cooling trades one statistic for another (`prior_palette_read.py`, `COLD_P` sweep)

At the deploy sampler the plan is too smooth: 0.552 of neighbouring cells hold the same code against 0.500 real. The
`COLD_P` spec is `T0:FRAC`, meaning temperature T0 until FRAC of the cells are committed, then T 1. Two seeds an arm:

| COLD_P | distinct codes | equal neighbours |
|---|---|---|
| 0.8:0.3 (deploy) | 29.6 | 0.552 |
| 0.85:0.3 | 31.0 | 0.537 |
| 0.9:0.3 | 32.5 | 0.517 |
| 0.9:0.15 | 33.7 | 0.504 |
| 0.95:0.3 | 34.3 | 0.498 |
| T 1.0 throughout | 36.6 | 0.471 |
| real | 30.9 | 0.500 |

- **No temperature matches both.** At 0.85:0.3 the code count matches but the plan is still smooth. At 0.95:0.3 the
  smoothness matches but the plan uses 3.4 codes too many. The prior puts its codes in the wrong places, a joint error
  that one scalar cannot fix.
- The chain read takes 0.8:0.3, 0.85:0.3 and 0.95:0.3 as arms and picks by image metrics. Distilling best-of-k into
  the prior is the trained lever. Best-of-k leaves the plan stats alone (part 18), so the fine-tune's guards have to
  watch them.

## A's region count is about right; an earlier over-fragmentation read was a bug (`count_use_read.py`)

A gets the window's colour count as a global token. Regions are the components of the drawn links (B's regions).

**The correction (20:00).** A first version of this section read A over-fragmenting: 256 regions a window against 149
real, mostly single pixels. A sweep of link biases then followed, with an every-step +0.3 bias matching the count.
All of it drew A with **16 steps, not 512**. `count_use_read.py` called the draw without a step count, and the default
is `DSTEPS`, B's 16 steps. A's evals, the chain reads and best-of-k draw through `links_mdm6.evaluate` with `ASTEPS`
512 and were not affected. The script now passes `ASTEPS`. The tell was the trainer's own saved draws (`links_*.npz`),
which read about real on the same checkpoint and windows.

At 512 steps, from the RP=3 trainer's eval draws (card, T 1, u², real plans and count, all 256 bench windows):

| A | regions a window | log(drawn / real), 95% CI | slope, log drawn on log real | corr | 1 px share |
|---|---|---|---|---|---|
| best.pt (180 min) | 135.2 | −0.16 ± 0.09 | 0.72 | 0.69 | 0.376 |
| 540 min | 143.7 | −0.10 ± 0.08 | 0.79 | 0.75 | 0.380 |
| real | 149.2 | | 1 | | 0.399 |

- **A draws slightly too few regions, not too many.** The single-pixel share is about real at every RP=3 eval (0.36 to
  0.41). No link bias is needed, and the bias arm is out of the chain read.
- **A compresses the per-window range** (slope 0.72 to 0.79): simple windows get a few regions too many and busy ones
  too few. That is the case a region-count input to A would address. It is small next to the 16-step artefact, so it
  waits for the chain read.
- **A uses the count where little is known** (the loss path, which the bug did not touch). Dropping the count costs
  +0.0137 ± 0.0011 held BCE at 100% hidden and +0.0001 at 50%.

## The image probes' tell is mostly in A's region layout (`link_critic_read.py`, `region_map_probe.py`)

A's suite reads clip_probe 0.91 and dino_probe 0.97 on A+B draws, with real plans. Is the tell in A's links or in B's
colouring of them? Both reads use the RP=3 trainer's saved eval draws (256 bench windows, 512 steps), so no new draws.

- **Link-level critics barely see it.** A logistic fit on nine per-window statistics (link density by kind, regions per
  pixel, 1 px share, largest region, mean log size, ≤3 px share) reads CV AUC 0.55 to 0.59 over four checkpoints. The
  strongest single statistic is mean log region size (0.58): A draws a few too few small regions. A small CNN trained
  from scratch on the link maps reads 0.50 to 0.52 at every checkpoint, even early ones with worse images: at 256
  pairs it has no power. Raw link inconsistency (links outside their own closure, which B's fill erases) is 0.2 to 0.4%.
- **Pretrained probes see most of it.** Each region of drawn and real links is painted one random colour, the same for
  the same label, and the suite's own probes read drawn against real. Probe AUC by checkpoint:

| region maps, random colours | clip_probe | dino_probe |
|---|---|---|
| best.pt (180 min) | 0.751 | 0.793 |
| 540 min | 0.722 | 0.798 |
| real vs real, 128 a side (null) | 0.38 to 0.50 | 0.47 to 0.56 |

- **The tell sits at mid to large scale.** Shuffling the 64 px canvas in t px tiles, with one permutation per window
  shared by drawn and real (180 min, whole canvas):

| tiles | clip_probe | dino_probe | real vs real dino |
|---|---|---|---|
| none (64) | 0.688 | 0.801 | 0.525 |
| 16 px | 0.669 | 0.678 | 0.542 |
| 8 px | 0.603 | 0.606 | 0.557 |
| 4 px | 0.525 | 0.564 | 0.530 |

  DINO's excess over its null falls from about 0.27 whole to 0.14 at 16 px, 0.05 at 8 px and 0.03 at 4 px. Most of
  the tell is in region shapes and layout above 8 px, where the ladder (part 17) put A's error: in its early decisions.
- **So most of the image gap is A's structure, not B's colouring** (0.80 of the 0.97 survives random colours). The
  levers that act on A's early, large-scale decisions come first. Drawn-context training (late, local) and fine-tuning
  B on A's links come after. The nulls are noisy at 128 a side, so the 4 px row cannot be told from zero.
- **Which windows (`WHICH=1`, out-of-fold DINO score of each draw minus its own real's).** The score barely follows
  the window's real region count (Spearman −0.09) or A's count error (−0.08, |error| −0.09). The 8 most flagged draws
  have too few regions (69 against 103 real): flat areas where the real window holds an object or detail. The 8 least
  flagged are over-fragmented (248 against 101), and the probe takes their noise for real texture. Thin one-pixel
  slivers (≥4 px long) are at real rates both ways (drawn 3.7 horizontal / 2.0 vertical a window, real 4.2 / 2.1), so
  the sheet's streaky look is not a sliver excess. The tell is not a count the region-count input would fix; it is
  what the regions depict.
- **A's training never moved it.** The same read on every saved checkpoint of the RP=3 fork, from its start (the
  weights it forked from) to 480 train-min. Real vs real at 128 a side reads clip 0.407 and dino 0.467:

| RP=3 step | 0 | 7636 | 15307 | 30582 | 45852 | 60966 | 76238 | 91448 | 106723 | 121997 |
|---|---|---|---|---|---|---|---|---|---|---|
| clip_probe | 0.672 | 0.720 | 0.693 | 0.722 | 0.688 | 0.754 | 0.675 | 0.721 | 0.680 | 0.682 |
| dino_probe | 0.781 | 0.795 | 0.755 | 0.782 | 0.801 | 0.789 | 0.762 | 0.784 | 0.763 | 0.767 |

  DINO stays at 0.755 to 0.801 with no trend, while RP=3's loss fell for six hours. More training on this recipe
  does not shrink the layout tell. The LR cooldown is the same objective with less noise, so expect little from it on
  this tell. Levers that change A's early draws (cold-start temperature, which the chain read crosses, then
  best-of-k on A) or what A is given come first.
- **At the plan's own resolution A is right; B is not (`plan_res_probe.py`).** The plan is 16x16 DINO codes, one a
  4 px cell. Drawn and real images are pixelated to c px cells (each cell its most common colour) and read by the
  same probes (180 min draws, real plans):

| pixelated to | A+B dino_probe | A's region maps dino_probe | real vs real dino |
|---|---|---|---|
| 1 px (as drawn) | 0.968 | 0.80 | 0.477 |
| 4 px | 0.689 | 0.475 | 0.43 to 0.47 |
| 8 px | 0.603 | 0.439 | 0.40 to 0.50 |
| 16 px | 0.513 | | 0.495 |

  A's regions at the plan's 4 px cells are at the null: A draws the layout its plan asks for. With the tile read,
  A's tell is **pixel-level region shape read in context**: it dies when the context is shuffled (tiles) and when
  the pixels are averaged out (4 px cells). This corrects the "layout above 8 px" reading above. A+B still reads
  0.69 at 4 px, which is B's colouring of A's links at the plan's scale. B on real links reads dino_probe 0.61 at
  full resolution, so part of this is B meeting A's links, which it never trained on. Plan guidance on A
  (`plan_cfg.py`, A trained with the plan dropped 10%) is in the chain read, though A already follows the plan.
  B fine-tuned on A's links (partial redraw) ranks higher than before.
- **The local tell is in 2x2 blocks (`shape_stats_read.py`).** Each window becomes a histogram of how its 2x2 blocks
  split into regions (15 partitions), after closure. A logistic fit on it reads CV AUC 0.73 (180 min) and 0.72
  (540 min), against 0.55 to 0.59 for the nine region statistics. 3x3 boundary patterns read 0.68 to 0.72. Shares
  of all 2x2 blocks, 180 min (540 min: corners 0.84 to 0.89, the rest alike):

| 2x2 partition | drawn | real | drawn / real |
|---|---|---|---|
| one pixel differs (an L corner), four kinds | 0.034 to 0.035 | 0.042 to 0.044 | 0.80 to 0.83 |
| checker (diagonals join, 01/10) | 0.010 | 0.0145 | 0.69 |
| vertical edge (01/01) | 0.079 | 0.071 | 1.11 |
| one diagonal join, two other regions (01/20, 01/12) | 0.0195 | 0.0152 to 0.0166 | 1.17 to 1.29 |
| flat (00/00) | 0.538 | 0.510 | 1.06 |

  Real against real (random halves of the real windows, 20 splits) reads 0.49, 95th percentile 0.57; drawn against
  real at the same 128 a side reads 0.72, 5th percentile 0.66. A draws about 18% too few region corners, and too many
  straight vertical edges and lone diagonal joins: its
  staircases and outlines are smoothed and broken where real ones turn. Each A draw links 4 kinds a pixel with
  separate Bernoullis, so a 2x2 block's joint comes from separately drawn links. The chain read saves each arm's
  links, and this read on them shows which lever (cold start, plan cooling, plan guidance) moves the corners.
- **The corner deficit is the draw schedule's (`shape_stats_read.py` with `CORNERS=1`, raw links, no closure).**
  Raw drawn corners are as scarce (0.79 at 180 min), so closure is not the cause; inconsistent 2x2 blocks are 0.15%.
  Over saved draws of earlier A runs, L corners drawn over real: linear 1.01 (ladder, KEEP 0), front (fast start)
  1.14, sig 0.92, ramp 0.91, cos 0.83 (these four on 32 CPU windows), knee:0.2:0.75 0.82 to 0.85, sq 0.77 to 0.78,
  u⁴ 0.74 to 0.79. Corners stay at 0.81 to 0.93 over every RP=3 checkpoint. The 2x2 partition critic reads 0.62
  under linear against 0.77 under sq. But the region-map DINO probe reads 0.81 linear, 0.80 sq and 0.79 knee: linear
  fixes the corners and loses the layout (part 17: 4 DINO FD points), and the probe sums both.
  `scratchpad/queue_sched3.sh` reads sig and ramp against sq on the current A: does a schedule keep sq's layout and
  linear's corners, and does the probe then drop?
- **The tell reaches the finished pixels, and B does not smooth it (`shape_stats_read.py` on a draws `.pkl`: each
  distinct colour is a region).** A+B images, L corners drawn over real and the 2x2 partition critic: links 90% real
  (ladder KEEP 0.9) 1.000 and 0.508, the null; linear 1.007 and 0.619; sq at 53155 0.795 and 0.764; sq on the current A
  (RP=3, 137212) 0.864 and 0.708. A schedule that fixes A's corners fixes them in the image.
- **No schedule keeps sq's layout and linear's corners (`scratchpad/queue_sched3.sh`, RP=3 best.pt at 45852, real
  plans, KEEP 0, 512 steps, seeds 0 / 100).** Raw link corners drawn over real, the pixel 2x2 partition critic and
  DINO FD:

| schedule | raw corners | pixel corners | 2x2 critic | DINO FD | CLIP FD | struct AUC |
|---|---|---|---|---|---|---|
| sq | 0.798 / 0.752 | 0.824 / 0.773 | 0.729 / 0.760 | 6.47 / 6.60 | 2.93 / 3.00 | 0.660 / 0.633 |
| sig | 0.836 / 0.820 | 0.839 / 0.839 | 0.692 / 0.704 | 7.02 / 7.36 | 3.11 / 3.06 | 0.641 / 0.625 |
| ramp | 0.843 / 0.835 | 0.861 / 0.861 | 0.682 / 0.680 | 7.49 / 7.71 | 2.97 / 3.00 | 0.650 / 0.606 |

  sig and ramp close a quarter to a third of sq's corner gap and cost 0.7 to 1.1 DINO FD points; sq stays the deploy
  schedule. The region-map tell (`region_map_probe.py`, DINO probe on A's links in random colours, null 0.47) reads
  sq 0.792 / 0.826, sig 0.768 / 0.806, ramp 0.750 / 0.790: at most 0.04 lower, inside the seeds' spread. Why a
  schedule moves corners at all: A's commit order is a random permutation under every schedule and A
  has no time input, so every link sees nearly the same committed context; part 15 found same-step commits harmless.
  What a schedule changes is how many passes the self-conditioning soft map (A's guesses for uncommitted links,
  carried step to step) gets per committed link: many early passes (slow starts) cost corners, many late passes
  (front 1.14) add them. Training shows A that map from one soft-free pass at the same mask, so the sampler runs it
  off its training distribution. `probes/palette/soft_off_read.py` (`scratchpad/queue_soft1.sh`) draws with the soft
  map off, fresh each step (as trained) or carried then fresh (hybrid); if the corner gap closes there, A is trained
  on the soft state its sampler feeds it (owner 2026-11-21).
