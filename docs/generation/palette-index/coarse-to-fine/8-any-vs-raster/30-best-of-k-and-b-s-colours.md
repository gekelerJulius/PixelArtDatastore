# Best-of-k on partial redraws, the turn gap, and B's rare colours

previous: [A step back on A](29-options-for-a.md) · [index](../8-any-vs-raster.md)

Runs 2026-11-26. The owner asked for best-of-k with a Rand ranker on partial redraws and 64-step drafts, a
fix for MALIS's straight borders, and cheap deploy-time features for B.

## bok1: do 64-step drafts and a Rand pick pay

`probes/palette/bok_gate.py`, hold1 redrawing half of each real window's links, B ddo_b2 colouring.
* **64 steps against 512:** the means are level (DINO 4.805 / 4.782, CLIP 1.480 / 1.481). The two step counts
  rank the windows' difficulty alike (Spearman 0.92), and they rank the best-of-8 error alike (0.94). Drafts can
  be 64 steps.
* **Best-of-8 by Rand error at 512:** DINO 5.00 to 4.29, CLIP 1.35 to 1.30, struct 0.558 to 0.548, pixel 0.618 to
  0.598. The worst of the 8 reads DINO 5.49 and CLIP 1.59. Best-of-8 at 64 steps: DINO 5.44 to 3.69, CLIP 1.60 to
  1.27.
* **Whole draws ranked by Rand** (hold1, CPU read): DINO 5.60 to 6.08 and struct 0.630 to 0.661 get worse, while
  CLIP 2.51 to 2.37 gets better. This is MALIS's trade from part 29 again. A Rand ranker pays where it sees a real
  half of the window, and the refit uses it only there.

## The turn gap: where the stroke tell lives

`probes/palette/turn_gap.py` measures drawn minus real for three stroke features, in units of the real spread:
border turns per link, runs of two, and dangling ends.

| draws | turn | run2 | dangling |
|---|---|---|---|
| hold1, whole windows | -0.15 | -0.14 | +0.20 |
| half redraw, 64 steps | +0.03 | -0.04 | +0.06 |
| half redraw, 512 steps | +0.01 | -0.03 | +0.05 |

With half the real links in hand, A draws turns at the real rate. The deficit is in the whole-window layout,
where A errs early (ladder, part 29), and not in the step count or in local shape. `train.corner` (below) is
queued anyway as the cheap test, and a style token for A waits.

## Two knobs, both off in every recipe

* **`train.corner`** (`nets.turns`): marks the four axis links around each lattice corner where the real border
  turns. The term adds the mean BCE over the hidden turn links at this weight. Turn links are 21 % of the axis
  links, and 39 % of them are cut. At 0.2 the term weights them about 3x. Run: mc1, MALIS 0.1 + corner 0.2.
* **`arch.regn`** (`nets.colstats`): B reads each colour's region count beside its share, and how many regions it
  still owes against the hidden regions left. The share says how much of a colour to paint, and the count says in
  how many pieces. Run: bshare2.

## bcol1: is the pink B's sampling?

`scratchpad/queue_bcol1.sh`, ddo_b2 on the real links, seeds 100-200, `probes/palette/rare_colours.py`. Real
windows paint 1.3 % of their pixels in colours that cover under 0.5 % of the window.

| B on real links | rare colours vs real | DINO | CLIP |
|---|---|---|---|
| as deployed | x12.8 | 1.98 | 0.69 |
| temp 0.5 | x12.0 | 1.43 | 0.48 |
| largest region first | x12.5 | 2.03 | 0.63 |
| 64 steps | x13.6 | 1.81 | 0.74 |

No sampling change moves the overpaint, so the pink comes from what B is given and knows: bshare1 (shares) and
bshare2 (+ region counts) test that. B at temp 0.5 is a large free gain on real links. On the owner's order it is
read on the winning B (an extra arm in bshare1's read), not on ddo_b2 first.

## refit1: positive-only self-training on the best drafts

`pad/gen/edgecol/pool.py --k 8 --keep 0.5 --steps 64`: on each of 4096 training windows hold1 redraws half the
links 8 times. The pool keeps the draft with the lowest Rand error against the real labels, and also the worst.
`train.refit` fills `refit_share` of each batch (0.5) with the best drafts under the plain loss, which makes it
filtered self-training. From hold1, 1 h at 1e-4, read on seeds 100-800. If it wins, the next steps are a longer run,
then a pairwise loss against the worst draft. If it loses, the pairwise loss alone.

**Result: a loss.** Paired against hold1last on 6 seeds: DINO +0.63 ± 0.10, CLIP +0.15 ± 0.02, stat_gap
+0.059 ± 0.012, lone +0.011, stroke +0.014, struct level. The pool's best and worst drafts have the same lone share
(0.036, bench reals 0.055), so specks are not the cause. Two causes fit: the pool was about 60 epochs (4096
windows at half of each batch, and held bce50 rose), and Rand ranks regions only, blind to stroke and colour.

## crank1: rank drafts by a critic too

`probes/palette/critic_rank.py`, on the owner's suggestion. A ConvNeXt-T critic learns refit1's real windows
against their pool drafts (held AUC 0.853), then re-ranks bok1's 8 drafts of each bench window. Within a window
its ranks barely track Rand's (Spearman 0.11 at 64 steps, 0.06 at 512). Judges without the pixel critic, 256
windows:

| 512 steps | DINO | CLIP | struct | stroke | stat_gap | colour |
|---|---|---|---|---|---|---|
| first draft | 5.04 | 1.36 | 0.558 | 0.439 | 0.148 | 0.633 |
| Rand | 4.30 | 1.31 | 0.548 | 0.438 | 0.126 | 0.601 |
| critic | 4.44 | 1.28 | 0.543 | 0.428 | 0.112 | 0.593 |
| Rand + critic ranks | 4.16 | 1.25 | 0.538 | 0.425 | 0.100 | 0.578 |
| critic's worst | 5.31 | 1.75 | 0.579 | 0.460 | 0.190 | 0.671 |

The rank sum beats Rand on every judge. At 64 steps Rand keeps DINO (3.70 to the sum's 4.18), and the sum wins
the rest. `pool.py --critic` ranks this way, and B colours all 8 drafts. refit2: 8192 fresh windows (seed 12),
a refit_share of 0.125 (about 8 epochs), otherwise as refit1.

## bshare1: B reads colour shares

ddo_b2 forked with `arch.share`, 4 seeds of 100-400. On the real links B's overpaint of rare colours falls from
x13.0 to x1.8, but every judge gets worse (DINO 2.02 to 2.93, CLIP 0.69 to 0.92, stat_gap 0.15 to 0.31). On
hold1's links DINO reads 7.22, and 6.48 at temp 0.5. By eye bshare1 keeps the real global palette (a red sofa,
blue sea) where ddo_b2 recolours whole images, but it scatters owed colours over small regions. bshare2 adds
each colour's region count, which says how many pieces a colour is painted in.

`probes/palette/b_step_acc.py` follows B's 16 draw steps on the bench's real links. bshare1 colours more pixels
right than ddo_b2 at every step (step 0: 0.61 against 0.33), and over-paints 0.12 of the window's share against
ddo_b2's 0.45. But its last step paints rare colours at 0.072 of its pixels, where the regions' real share is
0.013, and every earlier step is near real. In training B's known regions carry their real colours, so what it
still owes is exact, and B learnt to put what is left on the last regions. `train.bself` (off in every recipe)
recolours a U(0, bself) share of the known regions with B's own one-shot draw before the loss. Run: bshare3,
bshare1 forked with bself 1.0. bshare2 is held, as its region counts are the same exact bookkeeping.

## mc1: MALIS + corner

hold1 forked with MALIS 0.1 and `train.corner` 0.2. At 30 minutes every judge was worse than at step 0: stroke
0.60 to 0.78, stat_gap 0.19 to 0.51, lone 0.057 to 0.073, DINO 5.5 to 6.8. The share of joined links fell from
0.73 to 0.68 (real 0.72). Re-weighting the hidden turn links makes A cut too many of them. Stopped; its read
agreed (DINO 8.6 and 8.7 on the first seeds).

## pick7: whole-draw best-of-8 on the deploy chain

`probes/palette/critic_pick.py`, VIEW rgb, seed 2: an RGB critic (bench AUC 0.883) picks one of 8 full draws of
hold1 + ddo_b2. The pixel judge reads a pixel ranker's pick a little high.

| draws | DINO | CLIP | struct | stroke | stat_gap | lone | colour | pixel |
|---|---|---|---|---|---|---|---|---|
| first draw | 5.76 | 2.28 | 0.634 | 0.590 | 0.159 | 0.067 | 0.648 | 0.623 |
| critic's pick | 4.93 | 2.10 | 0.605 | 0.623 | 0.160 | 0.048 | 0.590 | 0.544 |
| critic's worst | 6.64 | 2.74 | 0.701 | 0.648 | 0.273 | 0.065 | 0.654 | 0.764 |

The pick stacks on ddo_b2. It is -0.83 DINO here, against -0.41 on coolb1 (pick2/pick4), and only stroke gets
worse. Best-of-8 at deploy is the owner's call. It costs 8 draws, about 6.5 s an image at 512 steps.

## bshare3: B on its own bookkeeping

bshare1 forked with `train.bself` 1.0, 1 h. b_step_acc: the last step's rare share falls from 0.072 to 0.016
(real 0.013), and step 0 is right on 0.63 of the pixels. Rare colours over all: x1.5 on real links, x2.1 on hold1's
(ddo_b2 x14.9). The judges disagree. On real links DINO 2.81, CLIP 0.82, stat_gap 0.32 and colour 0.649, against
ddo_b2's 2.02 / 0.69 / 0.15 / 0.588. On hold1's links DINO 7.31 against ddo_b2's 5.83.

The owner's reading (2026-11-27): the chain is no test of a share-reading B yet. Its shares are the real window's,
and A's regions do not hold them. No deploy-time source exists until the scene prior gives shares that fit the scene
it draws. B is judged alone on real links until then. The fair base is the plain-loss B, coolb1 (real links DINO 2.37),
not ddo_b2, which is coolb1 plus DDO, so a share B owes DDO too. Run: bshare4, bshare3 plus DDO as ddo_b2. Next is
tolerance of inexact shares: noised shares, or B on A's drawn links with each region's majority real colour.

## refit2: the refit with a critic-ranked pool

8192 fresh windows (seed 12), drafts ranked by the sum of Rand and critic ranks, refit_share 0.125 (about 8 epochs),
hold1 forked 1 h at 1e-4. Held bce50 stays flat, so the pool is not learnt by heart, unlike refit1's. Paired against
hold1last on seeds 100-800: DINO +0.46 ± 0.32, CLIP +0.20 ± 0.06, stat_gap +0.079 ± 0.044, lone +0.004 ± 0.001;
struct, stroke, colour and pixel level. A loss again, near refit1's. With fewer epochs and a better ranker, the
best of 8 half-redraws is still a worse target than the real window A already trains on. Positive-only
self-training on drafts is dropped. What is left of best-of-k for A is the pairwise term, which uses only the
difference between the best and worst draft, never a draft as a target, or best-of-k at deploy (pick7).

## bshare4 and bshare5: DDO and noised shares on the share B

B alone on real links, seeds 100-400. **bshare4** (bshare3 + DDO as ddo_b2): DINO 2.21, CLIP 0.64, stat_gap 0.22,
colour 0.616, rare colours x1.5, against coolb1's 2.37 / 0.79 / 0.21 and ddo_b2's 2.02 / 0.69 / 0.15 / x14.9. DDO
pays on the share B as on the plain one. **bshare5** (bshare3 forked, `train.bnoise` 1.0): real links 2.81 to 2.55,
CLIP 0.82 to 0.76; hold1's links 7.31 to 6.80, CLIP 3.05 to 2.72. Inexact shares help on both, not only on A's
links. Run: bshare6, bshare5 + DDO.

## malis8 and the style hedge

**malis8** (hold1 + plain BCE + MALIS 0.1, one run, 1 h) against hold1last on seeds 100-800: DINO -0.06 ± 0.27,
CLIP +0.03 ± 0.07, stroke +0.038 ± 0.017, lone +0.004; against soup3: CLIP +0.17 ± 0.09, the rest level. Training
both losses together does not give the soup's gain; the weight average stays the better route.

`probes/palette/style_hedge.py` asks whether A hedges between drawing styles, which a style token could remove. It
does not: over 2048 windows the drawn spread of the turn rate is the real one (0.98, malis7 1.05) while the mean is
low (-0.15 real spreads, malis7 -0.41). The turn deficit is a bias on every style, so a token is dropped for it.
`train.corner_bal` (off) weights the corner term's cut and joined turn links to the window's cut rate, so it cannot
move A's cut rate as mc1's term did. Run: mcb1, malis8's recipe + corner 0.2 balanced, read against malis8.

**mcb1, stopped at 30 min:** joined 0.731 to 0.706 as mc1's, though the balanced term leans to joins. Against malis8
on seeds 100-800: DINO +1.95 ± 0.25, stroke +0.115 ± 0.020, every judge worse. The cut rate moves however the term
is weighted, so the rate was not mc1's cause: extra weight around turns makes A fragment there. A direct corner
loss is dropped; the soup stays the way to spend MALIS's stroke cost.

## B on merging and on A's links

bshare6 (bshare5 + DDO), seeds 100-400, against ddo_b2: real links DINO -0.09 ± 0.19, CLIP -0.10 ± 0.03, stat_gap
+0.08 ± 0.07, rare colours x1.4; hold1's links DINO -0.05 ± 0.26, colour +0.03, pixel +0.06. The best B on real
links, level on the chain. Runs: **bmshare1**, bshare6 under bmerge1's recipe (cut 0.5, merge on) with bnoise and
bself; **bdrawn1**, the same with `train.bdrawn`: half of each batch on hold1's redraws of real windows (pool.py
--links, keep 0 / 0.25 / 0.5 / 0.75), each drawn region's target its majority real colour (`nets.majority`).

**bmshare1** against bshare6, seeds 100-400: real links DINO -0.03 ± 0.09, CLIP -0.03 ± 0.03, stroke 0.378 to
0.515, lone 0.054 to 0.046 (real 0.055); hold1's links DINO -0.11 ± 0.46, CLIP -0.12 ± 0.27, lone 0.062 to 0.052;
cut links 3.80 (bmerge1 3.34). Against ddo_b2 on the chain: 5.68 / 2.25 against 5.83 / 2.34. The best B on the chain,
inside the noise. Merging over-merges good links and helps on A's over-split ones.

**bdrawn1** (2026-11-28, 1 h; pool 4096 redraws by hold1, seed 5) against bmshare1, seeds 100-400, paired:

| links | DINO | CLIP | stat_gap | stroke | colour | pixel |
|---|---|---|---|---|---|---|
| real | +0.17 ± 0.09 | level | level | +0.019 | +0.009 ± 0.002 | level |
| cut | +0.22 ± 0.03 | +0.03 ± 0.01 | level | +0.017 ± 0.005 | +0.010 ± 0.002 | +0.02 ± 0.02 |
| hold1's | +0.19 ± 0.13 | +0.04 ± 0.04 | **+0.163 ± 0.026** | **+0.037 ± 0.006** | level | +0.05 ± 0.03 |

Rare colours x1.1 on hold1's links (bmshare1's similar). The paired sheet on seed 100
(`scratchpad/bdrawn1/compare_hold1_s100.png`) is a tie by eye; the judges agree, so they decide: **dropped**, the
deploy B stays bmshare1 for the chain. A majority-colour target on A's drawn regions is not what a real window looks
like when A over-splits it, so B learns flatter regions where the reals have structure (stat_gap, stroke).

## The deploy chain on the prior's inputs (chain2, chain3)

arp3c prior + hold1 + ddo_b2, seeds 100-400 (means): both from the prior DINO 6.40, CLIP 3.13; the prior's plan
alone 6.26 / 2.82; its palette alone 6.25 / 2.95; against 5.83 / 2.34 on the real window's plan and palette. The
prior costs about 0.6 DINO; A's links cost about 3.8 (B reads 1.9 on real links, 5.7 on hold1's). A stays the gap.

## ddo_a3: option 4, DDO on A with the rate held

ddo_a1/a2 made A's draws unlikely by shifting its link rate. `train.ddo_rate` (off) adds, under DDO, w times the
squared drift of each window's mean join probability per link kind from the frozen ref's, on both batches and the
same masks (`a_loss(per_rate=True)`); the log prints the signed drift. ddo_a3 is ddo_a2 with w = 1000 (a 0.01 drift
costs 0.1, ten times DDO's push on the rate), one change, 30 train-min, read against ddo_a2's 8.31 and step 0. If
DDO still loses with the rate pinned, the free-cell route is not only the rate and option 4 is closed.

**ddo_a3, closed.** The hold held: the logged per-kind drift stayed within ±0.0002 and d_fake reached only -1.7
(ddo_a2 -10.7). But the drawn link share still moved, 0.726 to 0.744 (real 0.722), the other way from ddo_a2. Against
hold1 under coolb1 on seeds 100-400, paired: DINO +0.35 ± 0.16, CLIP +0.36 ± 0.08, stroke +0.039 ± 0.004, pixel
+0.077 ± 0.013, colour +0.016 ± 0.010; stat_gap -0.034 ± 0.020 and lone -0.004 ± 0.002 better. The sheet
(`scratchpad/ddo_a3/compare_s100.png`) shows thin one-pixel outlines where the reals have filled shapes. A one-step
constraint does not hold a draw statistic: the 512-step draw compounds a move the teacher-forced rate cannot see.
Part 29's options 1-4 for A are spent; what is left changes how A draws (5-7).
