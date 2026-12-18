# The pixel commit rule: steps, an entropy budget, and how much parallel commits depend (2026-12-17)

previous: [what could still stop one3_pyr13](42-what-could-still-stop-pyr13.md) · [index](../8-any-vs-raster.md)

The 2026-12-16 review put the remaining gap in the draw's first pixel commits: L5 (the real plan and palette given)
still falls far short of the reals. The owner asked three things. Test more steps and slower starts, as model A
ended up with. Try an entropy-budget step that commits as many pixels as the image allows, ahead of the other arms.
Then say whether that cheap rule already takes the gain, or whether a learned head that predicts which pixels depend
on each other would add to it.

Every read here is one3_pyr13 `lr_x04_taste/last.pt` at about 3200 train-min. The bench is the ladder's L5 on its
first 32 caption rows, run on the container's CPU with `probes/palette/one3_ladder.py` (`--first 32 --rungs L5`),
and samplers are compared with `--pair` on the same rows. The base spec is `pclock=1,asteps=16,carry=0,cfg=2`.

## Steps and start (fixed schedules)

Pixels committed by step k are (k/steps)^ps of the image, in the trained random order. The temperature slides from 1
to 0.6 (tend 0.6).

| arm | passes | top5 | mrr | dino_fd32 | taste | CPU s |
|---|---|---|---|---|---|---|
| s32p2 (the eval's sampler) | 32 | .344 | .292 | 36.3 | 2.01 | 837 |
| s128p2 | 128 | .469 | .346 | 35.3 | 1.91 | 3315 |
| s128p4 | 128 | .531 | .292 | 38.0 | 1.81 | 3126 |

The reals read top5 .938 and mrr .769 on these rows. Paired by row, with bootstrap 95% CIs:

- **s128p2 minus s32p2**: top5 +.125 [.000, +.281], own +.019 [+.003, +.037], lone −.015 [−.023, −.007].
  Four times the passes renders each draw closer to its own real (own: the DINO cosine of a draw to its real) and
  with fewer lone pixels.
- **s128p4 minus s32p2**: top5 +.19 [+.03, +.34]. Its sheet is flat and textureless, though.
- **s128p4 minus s128p2**: top5 +.06 [−.13, +.22], own +.007 [−.004, +.018], lone −.017 [−.029, −.008].
  A steeper start only empties texture further. At n 32 the test cannot see a top-5 change smaller than about
  ±.2, about a third of the gap to the reals.

## The entropy budget at a fixed per-step size, and why it failed

`one3.Draw.eb` (EB-sampler, Ben-Hamu et al. 2025): each pass commits the next pixels in the random order until their
summed entropy reaches eb nats, and at least one. The error of sampling a set from its marginals is its total
correlation, which is at most its summed entropy, so the budget bounds each pass's error.

On teacher-forced real contexts, eb8 needs about 70 passes. On the model's own draws it hit the 512-pass cap in
every batch. Its last pass then committed every pixel still open, in one go:

| eb8 (T 1, cap 512) minus | top5 | own | lone |
|---|---|---|---|
| s32p2 | +.09 [−.06, +.25] | −.005 [−.024, +.012] | +.099 [+.052, +.164] |
| s128p2 | −.03 [−.22, +.19] | −.025 [−.042, −.009] | +.114 [+.066, +.179] |
| s128p4 | −.09 [−.28, +.09] | −.031 [−.053, −.012] | +.131 [+.078, +.204] |

The lone-pixel share is .141, against .01 to .04 for the fixed schedules, and the sheet is visibly speckled. It
also took 12,575 s of CPU. Two things confound it: the dump at the cap, and T 1 throughout (tend 0), against the
fixed arms' cooled tail.

The fix, `87e8ff2`: a step's budget is eb or the hidden pixels' summed entropy over the steps left, whichever is
more. The passes then spread the image's entropy evenly, and the last pass never dumps. `steps` becomes the pass
budget, and eb the tolerance under which a settled image finishes early. The ladder reports the share the cap
forced (0 by construction now). eb32 runs at s128p2's spec otherwise (128 passes, tend 0.6), so the pair against
s128p2 isolates the commit rule: picking each pass's set by entropy against by count on a curve.

The cap seemed to show something larger, and did not. The budget's pass count is the draw's summed entropy over
eb, and the dependence probe below put eb8 at about 70 passes on real contexts, so about 560 nats an image, against
over 4,000 on the model's own draws: a sevenfold gap. That 70 was wrong (see the correction below). On real
contexts the summed entropy is about 4,400 nats an image, the same order as the 4,100 the cap implies on own draws.
Whether the model is less sure in its own partial images is measured directly by `probes/palette/one3_own_h.py`.

## How much do pixels committed together depend on each other?

`probes/palette/one3_eb_dep.py` takes the real image's first c of a random order as the context, at 10 shares c from
0 to 0.95. This is the context a dependence head would train on. It forms one step's set S by each rule, samples it
from the marginals, and splits it at random into halves A and B. Revealing A, it re-runs the model and sums each B
pixel's KL(p(i | ctx, A) ‖ p(i | ctx)). That is one sample's estimate of the cross-half mutual information a
parallel pass ignores, read beside B's summed entropy, the budget's bound. Each read is split by how close i is to
A. eb8sp is the budget's count with no two pixels of S adjacent, the plainest dependence-aware pick, with no
training.

On 32 rows of 15,844 pixels, integrated over the draw:

| rule | dependence, nats an image | passes | realised share of the bound | adjacent / within 2 / further |
|---|---|---|---|---|
| s32p2 | 73.7 | 62 | .021 | .34 / .19 / .47 |
| s128p4 | 17.0 | 732 | .005 | .63 / .16 / .21 |
| eb8 | 7.7 | 70 | .017 | .34 / .12 / .53 |
| eb8sp | 7.0 | 82 | .015 | .00 / .38 / .62 |
| eb2 | 0.8 | 241 | .003 | .13 / .10 / .77 |

- **The budget takes nearly all of it.** eb8 commits with a tenth of s32p2's dependence (7.7 nats against 73.7).
  It does not do so at a similar pass count: the eb rows' passes are wrong (see the correction below). The fixed
  rows' passes are rough too, from the grid of shares: s32p2 reads 62 for its true 32, s128p4 732 for 128.
- **What is left is too small for a head to matter.** 7.7 nats an image is 0.0005 nats a pixel, 0.3% of the held
  pixel CE (.167). That bounds what a perfect dependence head could take away. Only 34% of it is between adjacent
  pixels: forbidding adjacency moved it to within two pixels and saved 9% (7.7 to 7.0). The 53% further away is the
  part only a learned head could aim at, at most about 4 nats an image.
- **The bound is loose.** Real dependence is 1.5% to 2% of summed entropy, so a budget sized as an error bound is
  about fifty times stricter than it needs to be.
- **The dependence sits at the start.** Per committed pixel, it is highest at c 0, at .014 nats for eb8 and .096 for
  s32p2, and it falls seven to eight times by c 0.1. That matches the review's finding that the first commits decide.

Caveats:
- The contexts are teacher-forced. On the model's own draws the dependence can differ in nats, though the
  comparison between rules should hold.
- The cross-half split counts only dependence between the halves, so it undercounts S's total correlation by up to
  about 2x. One sample of A gives a noisy but unbiased estimate.

## What this means

Version 1, the budget, takes most of the gain (withdrawn: counted per row, it does not; see the re-run at the end); on
these reads a learned dependence head would add at most about 4
nats an image, and is not worth building. Parallel-commit error is small even for s32p2, 3% of the pixel CE. eb32 at
128 passes, against s128p2, reads whether allocating by entropy pays on the bench as well: not as first run (below).

## A correction: the budget's passes, and the gap that was not

The probe pooled each rule's step size over rows before inverting it. A budget's step varies by row: an image of
flat background takes thousands of pixels a step, a busy one tens, and the pooled mean is set by the flat ones. So
the eb rows' passes were far too few, and the entropy beside them was the easy rows' entropy. On two rows, counted
per row, eb8 takes about 184 passes, not 70. The fixed rows, whose sets are random pixels of a fixed count, give
the unbiased summed entropy on real contexts: 4,419 nats an image (s32p2) and 4,472 (s128p4). The "sevenfold gap"
compared that pooled 560 with the 4,100 the cap implied on own draws, and is withdrawn.

`one3_eb_dep.py` now counts passes, dependence and the hidden entropy per row. It re-runs on 32 rows with eb8,
eb32, s32p2 and s128p2 (the bench's schedules), and the warm-up below. The dependence totals above are pixel
weighted, and the per-row ones replace them when it lands.

## A warm-up for the budget

The dependence per nat is highest at the first commits (realised share .05 at c 0 for eb8, .01 to .03 after), and
a wrong early commit also spreads into what is drawn after it, which this probe does not count. `Draw.ebw` halves a
step's budget at the start and ramps it to full by the share ebw of the pixels; the steps after take up what it
saved. A modelled linear ramp over the whole draw lost (it starves the middle, where dependence per nat is still
.02 to .03), so the ramp is short: eb8w0.01 is in the re-run. It needs the 252-row GPU bench to be seen on the
judges: a 32-row ladder resolves top5 to about ±.2.

## eb32 on the bench, and a slide that ran hot

eb32, paced to 128 passes at s128p2's spec, forced nothing at the cap and took 4,012 s. It lost on the bench
(L5, 32 rows, paired by row):

| eb32 minus | top5 | mrr | own | lone |
|---|---|---|---|---|
| s128p2 | −.09 [−.28, +.09] | −.075 [−.171, +.013] | −.040 [−.060, −.022] | +.082 [+.062, +.105] |
| s128p4 | −.16 [−.31, .00] | −.021 [−.103, +.054] | −.047 [−.066, −.031] | +.099 [+.073, +.131] |
| s32p2 | +.03 [−.09, +.16] | −.020 [−.119, +.061] | −.021 [−.043, −.001] | +.067 [+.045, +.092] |

Its lone share is .109, four times s128p2's .027, and the sheet's flat grounds are speckled. The arms were not
matched on temperature. tend slides with f, and a fixed schedule's f is the step's share, so at ps 2 a pixel
committed at share c is drawn at 1 − .4·c^½. eb's f was the bare share c. Averaged over the pixels that is .73
against .80, eb hotter all draw, and lone pixels track temperature (eb8 at T 1 drew .141). Since this commit the
slide reads c^(1/ps) under eb, the fixed schedule's own curve, so the two rules differ only in which pixels a pass
takes. eb32t re-runs it. If eb32t still loses, the budget's gain on dependence is too small to show on the bench.

eb32t (3,571 s) against eb32 halved the lone pixels, .109 to .059 (−.050 [−.070, −.035]), and raised own by +.017
[+.003, +.034]. So the hot slide was a real part of eb32's loss. At matched temperature the budget still loses to
the fixed curves:

| eb32t minus | top5 | mrr | own | lone |
|---|---|---|---|---|
| s128p2 | −.06 [−.25, +.13] | −.037 [−.146, +.071] | −.023 [−.042, −.005] | +.032 [+.021, +.047] |
| s128p4 | −.13 [−.28, +.03] | +.017 [−.080, +.118] | −.030 [−.048, −.013] | +.049 [+.033, +.071] |
| s32p2 | +.06 [−.06, +.19] | +.018 [−.087, +.122] | −.004 [−.020, +.013] | +.017 [+.003, +.033] |

At 128 passes, choosing each pass's set by entropy does worse on own and lone than a fixed slow start. Its
tenfold lower dependence on real contexts (rule 94) does not carry to the bench. The budget leaves the sampler
sweep, and s128p4 (lone .0095, own .819) stays the fixed schedule to beat.

## Is the model less sure of its own partial images?

`probes/palette/one3_own_h.py` runs three pixel paths on the same rows, order and schedule (s32p2): teacher-forced
on the real image, the model's own draw, and the own draw's finished image re-scored teacher-forced. Each gives the
summed entropy at T 1 (and the CE of the committed value where there is one), by tenth of the order. Own against
real says whether there is an exposure gap, and the tenths say whether it grows as the draw goes on, which is the
mark of errors compounding.

On 16 rows (s32p2, tend 0.6, cfg 2, the real plan and palette given, last.pt at 2970 train-min), in nats an image:

| path | H | CE | by tenth of the order (H) |
|---|---|---|---|
| real | 4,895 [2,748, 7,549] | 4,841 | 1084 658 533 463 419 389 363 345 328 313 |
| own | 8,113 [5,509, 11,007] | | 1641 1189 960 821 742 659 591 551 498 460 |
| rescore | 7,083 [4,730, 9,738] | 7,557 | 1430 974 808 714 637 583 528 504 470 436 |

- **The model is less sure on its own partial images.** Own minus real is +3,218 nats [+817, +6,084]. Per row the
  ratio's median is 1.69, and its mean 2.96 [1.75, 4.37].
- **The gap compounds over the first half of the draw, then holds.** Pooled sums hide it, because busy rows, with
  large entropy and small ratios, dominate them. Per row (geometric mean of own over real), the ratio by tenth is
  1.56, 2.19, 2.51, 2.69, 2.95, 2.84, 2.82, 3.06, 2.94, 3.06. The last fifth against the first, in log ratio, is
  +.48 [+.04, +.97]; the last fifth against tenths three to five is +.10 [−.13, +.36]. So the gap is already open
  in the first tenth, doubles by the middle, and then stops growing.
- **The finished draws hold pixels the model itself rejects.** On reals, CE over H is .96 [.91, 1.01]: calibrated.
  On the rescored own draws it is 1.10 [1.04, 1.18], although they were sampled cooler than T 1, which alone would
  put CE below H. Some committed pixels are unlikely given the whole image around them. These are early commits
  that the context drawn later did not agree with.
- Rescored, a finished draw reads .87 [.85, .89] of its in-draw entropy, and still about 2.6 times a real image's
  per row.

A stronger model narrows the gap, but the shape argues for a fix at draw time as well. Errors made in the first half
persist, and the model can see them once the image is filled. That is what remasking corrects: ReMDM (Wang et al.
2025) hides committed tokens again and redraws them with the context drawn since. Rule 49 keeps revision a
draw-time rule, and rule 87 says how to choose what to hide without CLEAR absorbing the redraws. Training on its
own guesses lost (rule 26).

## Remasking at draw time

`one3.Draw.remask` (R): each pixel step hides each committed pixel again with chance R / steps, and the same step
redraws it from the context drawn since, so a pixel committed at the start is redrawn about R times. The redraw
costs no pass. A re-hidden pixel's rank is inside the step's count, so that step's commit takes it again. Pixels
are chosen at random, not by the net's read of their committed value. The loss reads only hidden pixels, so that
read is untrained (`Draw.revise` uses it). A hidden pixel redrawn is a Gibbs step on what was learned, and there is
no cut for CLEAR to absorb (rule 87). Given pixels (`start`) are never hidden. `one3_own_h.py --remask R` draws the
own path the same way.

rm2 (s128p2's spec with remask 2, 3,207 s) read top5 .562, mrr .443, own .826 and lone .0185, the best top5, mrr
and own of any arm so far:

| rm2 minus | top5 | mrr | own | lone |
|---|---|---|---|---|
| s128p2 | +.09 [−.13, +.28] | +.096 [+.002, +.191] | +.014 [+.002, +.025] | −.009 [−.020, +.002] |
| s128p4 | +.03 [−.13, +.19] | +.150 [+.058, +.252] | +.007 [−.006, +.019] | +.009 [+.005, +.013] |
| eb32t | +.16 [+.00, +.31] | +.134 [+.012, +.256] | +.037 [+.021, +.054] | −.040 [−.063, −.024] |

Against its own schedule, s128p2, remasking raises own and the caption match at no extra passes. Against s128p4's
slow start, own ties within ±.019, and the caption match is higher, but lone pixels come back (.0095 to .0185).
mrr on 32 rows is the noisiest read here, so its lead wants the 252-row bench before it is quoted as a gain. The
slow start and the remask fix different things: one commits fewer pixels while the context is thin, the other lets
the image take back what it committed then. So the next arms combine them: rm2p4 (remask 2 on s128p4) and rm4
(remask 4 on s128p2), queued after the own-draw probe with remask 2.

The own-draw probe with remask 2 (same 16 rows, 32 steps; `one3_own_h.py --vs ownh.json ownh_rm2.json`, per-row
geometric means, the change as a log ratio):

| read | no remask | remask 2 | change |
|---|---|---|---|
| rescore CE over H | 1.092 | 1.048 | −.041 [−.056, −.026] |
| rescore H over real H | 1.81 | 1.50 | −.186 [−.340, −.035] |
| rescore H over own H | .868 | .777 | −.111 [−.137, −.085] |
| own H over real H (the path) | 2.08 | 1.93 | −.075 [−.224, +.068] |

The finished draws hold fewer pixels the whole image disowns: CE over H closes about a third of its gap to real's
.97. They are also surer of themselves in a fresh order, but still 1.5 times as unsure as the reals, so the redraw
has not smoothed them past the data. The doubt along the path barely moves, which is expected: remasking corrects
what was committed, it does not make the early context any richer. Redrawing more (rm4) is the next read on the
remaining two thirds.

**The slow start and the remask do not stack.** rm2p4 (s128p4's spec with remask 2, 3,233 s) read top5 .500, mrr
.341, own .817 and lone .0172 (`one3_ladder.py --pair`):

| rm2p4 minus | top5 | mrr | own | lone |
|---|---|---|---|---|
| rm2 | −.06 [−.22, +.09] | −.102 [−.205, −.009] | −.010 [−.021, +.002] | −.001 [−.013, +.018] |
| s128p4 | −.03 [−.25, +.16] | +.049 [−.026, +.131] | −.003 [−.017, +.010] | +.008 [−.002, +.025] |
| s128p2 | +.03 [−.16, +.22] | −.005 [−.098, +.088] | +.004 [−.009, +.016] | −.010 [−.023, +.004] |

Adding remask 2 to s128p4 moves nothing past ±.017 on own, and the combination loses mrr to rm2. Once the image
can take back its early commits, committing fewer of them early buys nothing more, so rm2's ps 2 stays the leader.

**Remasking more trades the caption match for fewer lone pixels.** rm4 (remask 4 on s128p2, 3,244 s) read top5
.500, mrr .404, own .819, lone .0130, DINO FD32 33.2 against rm2's 32.2:

| rm4 minus | top5 | mrr | own | lone |
|---|---|---|---|---|
| rm2 | −.06 [−.19, +.06] | −.038 [−.097, +.015] | −.007 [−.018, +.003] | −.0055 [−.0086, −.0029] |
| s128p2 | +.03 [−.13, +.19] | +.058 [−.020, +.131] | +.007 [−.007, +.019] | −.014 [−.026, −.004] |
| rm2p4 | .00 [−.16, +.16] | +.063 [−.023, +.160] | +.003 [−.009, +.014] | −.004 [−.022, +.007] |

A second pair of redraws takes a further 30% of the lone pixels away, and gives nothing back on own (within
±.018) or the caption match. rm2 stays the leader. rm4 is the setting to reach for if lone pixels become the gap.

## The per-row re-run of the dependence probe

`one3_eb_dep.py`, counting per row, on the same 32 rows (2970 train-min). It replaces the pixel-weighted table
above:

| rule | dependence, nats an image | passes (per row) | realised share of the bound | adjacent / within 2 / further |
|---|---|---|---|---|
| s32p2 | 73.9 | 32 (reads 62) | .021 | .34 / .19 / .47 |
| s128p2 | 14.1 | 128 (reads 624) | .004 | .48 / .12 / .39 |
| eb32 | 30.3 | 141 | .037 | .39 / .17 / .44 |
| eb8 | 25.8 | 582 | .017 | .34 / .12 / .53 |
| eb8, warm-up .01 | 10.3 | 595 | .014 | .32 / .30 / .38 |

The fixed rules' pass counts come from the grid of shares and read high, so their true counts are given.

- **The budget does not commit with less dependence than the slow start.** At about the same passes, eb32 carries
  twice s128p2's dependence (30.3 against 14.1 nats). The "tenth of the dependence" above compared eb8 at 580 passes
  with s32p2 at 32, and the pooled count hid the passes. Spending passes where the image is thin, as ps 2 does,
  beats spending them by entropy. That is the bench's result for eb32 and eb32t, and it is now a mechanism.
- **A dependence head is still not worth building.** At 128 passes, s128p2 leaves 14.1 nats an image, 0.0009 nats a
  pixel, or 0.5% of the held pixel CE (.167). Half of it is between adjacent pixels. A learned head could aim at
  the other half, about 7 nats an image.
- **The warm-up's dependence is in the first steps.** eb8 with a .01 warm-up cuts eb8's dependence by 60% (25.8 to
  10.3), because the first share's per-pixel dependence halves (.0143 to .0073). The early commits hold most of the
  dependence, as before.
