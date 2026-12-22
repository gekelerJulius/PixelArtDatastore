# Hypotheses and the tests that split them

[index](../idea-survey.md) · previous: [moonshots](07-moonshots.md) · next: [the gap,
audited](09-the-gap-audited-2026-12-06.md)

The moonshots in [part 7](07-moonshots.md) bet on different answers to one question: why does A draw wrong local
shape when every one-step test passes? This part names the candidate answers as hypotheses and the cheapest test
that separates them. It then says which moonshots, and which combinations of them, each outcome favours. T1-T7 have
run (results at the end); the rest has not.

## The hypotheses

| | hypothesis | if true, A's error comes from | favours |
|---|---|---|---|
| H1 | **entropy placement**: most of a window's bits sit in A, along boundaries | asking a factorised sampler for correlated bits | M1, M2, M4, M8 |
| H2 | **compounding**: A's conditionals are right on real states and drift on its own | exposure, not misspecification | M5, M10, M3, I14, I15 |
| H3 | **misspecification**: the conditionals are wrong even on real states, in a way one-step loss does not weigh | the loss, not the sampler | M3 (memory), M4, I19 |
| H4 | **convention mixing**: draws mix image-wide styles that reals keep apart | context that is too short or too local | M6 |
| H5 | **missing line rules**: boundary runs are irregular in a way no 13x13 average reads | the absence of a sequence-level statistic in any loss | M7 as a reward, M4, M8 |
| H6 | **lookup suffices**: a non-parametric A draws as well as a learned one | the learned A adds little beyond retrieval | M3, M4 |

H2 and H3 are rivals. The others can all be true at once.

## The tests, cheapest first

| test | what | compute | separates |
|---|---|---|---|
| T1 | **entropy accounting**: arl1's exact NLL in bits a window, against the scene prior's bits for plan and palette, and arl1's per-token entropy mapped onto boundaries and interiors | the logs, plus one forward pass over held reals | H1 |
| T2 | **the exposure ladder for the AR**: keep a real window's raster prefix down to row r, let arl1b draw the rest, and read the critic's AUC and DINO against r ∈ {56, 48, 32, 16, 0} | card, about 20 min | H2 against H3 |
| T3 | **the pixeliser oracle**: an A conditioned on a degraded real window (blur, jitter, colour noise), trained 2-4 h, read in the chain | card, 4 h | M1 and M2 live or die |
| T4 | **style spread**: a contrastive patch encoder (two patches of one image are positives), then the within-window embedding spread for reals against draws on matched plans | CPU and card, about 2 h | H4 |
| T5 | **run regularity**: on traced boundary chains, the entropy of successive run-length differences, the double count and the slope-break count, for reals, hold1 and arl1 | CPU, minutes | H5 |
| T6 | **motif coverage**: the share of 4x4 cells covered by the top 4k, 32k and 128k canonical partition motifs, and where the misses fall (boundaries? critic heat?) | CPU, minutes | whether M4 is buildable |
| T7 | **the depixelise round trip**: reals to curves with libdepixelize, then back with a plain rasteriser (a lower bound) and later a learned one | CPU | whether M8 is buildable |
| T8 | **description length**: a greedy decompile into a small pixel-art DSL; the bits of reals against hold1's draws | CPU, a day of code | whether M9 encodes the tell |
| T9 | **Efros-Leung as A**: a non-parametric raster draw of the link tokens given the plan | CPU, hours | H6 |

T2 also says something about hold1. Learning 39's link ladder is the masked version, and it already put 70% of the
gap in the first 30% of the draw. That looks like compounding from early commits. Run T2 on arl1 before choosing
between M5 and M3.

## Reading the outcomes

* **T2 shows a steep rise with r** (the AUC stays low with a short drawn suffix and climbs fast as it grows): H2.
  The conditionals are good and the draw compounds. Train on visited states: M5 for the AR, I14 or M10 for hold1. M3
  helps as a pull back toward real contexts.
* **T2 is high even for a short suffix**: H3. The conditionals themselves are wrong. RL is then polish. Change what
  is modelled: M3's memory, M4's motifs, or I19's strokes.
* **T1 puts most of the bits along boundaries in A**: H1. Move them: M4 if T6 says motifs cover, M1 if T3 says a
  guide pins them, M8 if T7's round trip holds.
* **T5 separates reals from draws**: H5. Add the statistic to every reward (I14, I15, M5). Make it the eval that M1,
  M4 and M8 must pass. Test whether it explains the critics: regress the critic's logit on T5's numbers.
* **T4 shows mixing**: H4. Build M6. It is cheap and stacks with all of the above.
* **T9 reads near arl1**: H6. The learned AR is mostly lookup. Weight M3 and M4 up, and the AR's capacity down.

## Combinations worth building whole

**C1. The AR line done properly** (H2, or H6 with H5).

* arl2, with valid partitions by construction (I1).
* Plus a kNN-LM memory of real contexts (M3).
* Trained in the CoopNets loop: critic energy, suffix and region MCMC, MLE on the chain states (M5).
* With the run-regularity statistic (M7) in the energy beside the critic.

Every part is AR-native. Training states are draw states. Nothing at deploy is a correction: the deploy draw is the
plain AR with its datastore.

**C2. Neural WFC with a style** (H1 with good T6 coverage, H4 or not).

* A style code (M6).
* Then the scene prior draws the palette, the plan *and* 4x4 partition motifs under an exact adjacency mask (M4).
* Then a small A fills the escape cells.
* Then B colours.

The chain's entropy then lives in one AR that is known to work, and A shrinks to an inpainting with everything
around it known.

**C3. A bought layout** (H1 with T3 passing; the owner's call).

* A large generator's image.
* Then M1's pixeliser, with the I1 mask on its output.
* Then B colours.

M7's statistic is the gate, and the owner's side-by-side is the judge, since DINO FD changes meaning when the
content does.

**C4. The critics come back** (T7 holding).

* Depixelise to curves (M8).
* Then a continuous diffusion over curves, with DUO-style pathwise critics, which worked on smooth outputs (learning
  57).
* Then a learned artist rasteriser.

It is the only route by which "the critics know" becomes "the critics' gradients help".

**C5. GRPO with dense verdicts** (H2 on hold1).

* I14's group-relative RL.
* The reward is a full-view critic that outputs a fake map, a verdict per region rather than one logit. Learning
  58's warning is about critics that *see* part of the image, and this one sees all of it and only *answers* per
  region.
* Credit then lands on the region that was wrong, not spread over 16k links. That is the variance I14 fears.

## Order

1. **T1, T5, T6.** CPU or logs, an hour all told. They decide H1 and H5 and whether M4 is buildable.
2. **T2.** Card minutes. It decides H2 against H3, which picks between the RL line and the representation line.
3. **T4 and T9.** A few hours. They decide H4 and H6.
4. **One combination**, picked from the outcomes above. T3, T7 and T8 are run only when their combination is the
   pick, because each costs hours to days before it says anything.

Parts 2-6's cheap reads (G1-G4) run alongside step 1, since they share the saved draws. The plan breaks no learning
outright. M1 and M2 revisit learning 28 (finer conditions) with a condition at pixel resolution. M5 revisits
learning 17 (picks fed back) under an MCMC that keeps the target fixed. Each says why its case differs.

## Results of step 1-2 (2026-11-28, CPU only)

Scripts: [`hyp_ar.py`](../../../probes/palette/hyp_ar.py) (T1, T2) and
[`hyp_shape.py`](../../../probes/palette/hyp_shape.py) (T5, T6). The window is the 256-window bench. A is arl1 at
step 15707 (`t245.pt`) unless named.

**T1: H1 holds, strongly.** arl1 spends 1,419 bits on a real window's links (0.366 nats a token). The scene prior
spends 280 bits on the plan and 112 on the palette (arp3c's last held eval). So A holds 78% of the chain's bits,
before B's colour bits, which are not measured. Boundary tokens (at least one cut among the pixel's existing
backward links) are 51% of the tokens and carry 95.1% of A's bits (95% CI 94.7-95.4): 0.98 bits a token against
0.05 inside regions. The model is miscalibrated on real context in two directions. On boundaries its entropy (0.89
bits) is below its NLL (0.98), so it is overconfident there. Inside regions its entropy (0.14) is almost three times
its NLL (0.05), so it keeps mass on cuts that reals do not have. That is a misspecification sign (H3) that a
one-step loss does not penalise.

**T6: the off-support test is null, and M4 at 4x4 is not buildable as an exact vocabulary.** There are 797k distinct
canonical 4x4 motifs in 9.2M cells from 40k real training windows. On the bench reals, the top 4k, 32k and 128k
motifs cover 70%, 79% and 84% of the cells (58%, 71% and 77% of the cells that are not uniform). 11.8% of real cells
have a motif never seen in the 9.2M: 59% of six-part cells, against 0.2% of two-part cells. Draws sit on the reals'
support, paired over the bench windows. Each draw's never-seen share minus the reals':

* hold1, seed 100: -0.007 (95% CI -0.026 to +0.012).
* hold1, seed 200: +0.003 (-0.016 to +0.021).
* arl1 at T 1: +0.001 (-0.019 to +0.020).

So the bound is ±0.02, which is 17% of the real rate. arl1 at T 0.9 reads -0.08: cooling simplifies cells (2.3 parts
against 3.0) and does not make them more real. I23's gate says no. M4's motifs would need an escape path for about a
fifth of the cells, the busiest ones.

**T5: H5 is refuted for hold1, and the effect is small for arl1.** The table gives the bench reals, with 95% CIs
over windows. Disjoint training reals are not a matched floor, because the bench is busier (72% of its cells are
not uniform, against 51%), and their doubles read 0.107.

| | doubles (minor runs > 1) | entropy of run differences (bits) | small differences, &#124;d&#124; ≤ 1 | slope breaks |
|---|---|---|---|---|
| bench reals | 0.075 (0.067-0.082) | 2.13 (2.05-2.20) | 0.85 | 0.25 (0.22-0.28) |
| hold1, seed 100 / 200 | 0.061 / 0.065 | 1.54 / 1.80 | 0.93 / 0.90 | 0.16 / 0.21 |
| arl1 at T 1 | 0.091 (0.083-0.099) | 2.23 (2.15-2.30) | 0.82 | 0.27 |

hold1's boundaries are *more* regular than real ones: fewer doubles, steadier runs and fewer slope breaks. Its two
seeds differ by more than the window CI, so seed noise is wide. arl1's are slightly less regular, by 0.016 doubles
and 0.1 bits. Neither is the irregular-line tell H5 posited. A line-rule reward (M7) would push hold1 the wrong way.

**T2: both H2 and H3, measured by bad cuts.** The per-band lone-pixel share, link share and unseen-motif share do
not separate arl1's full draw from the reals band by band (every ratio CI spans 0), so they cannot carry T2. The tell
that does separate them is the *bad cut*: an existing link cut although the drawn joins connect its two pixels. A
partition never has one, and reals read 0.

* **In a full draw, bad cuts grow with depth.** At T 1, arl1 makes 4.2 per 1,000 links in rows 0-3 and 15.5 in rows
  60-63, although the bottom rows have the fewest later rows to close a loop through.
* **The ladder.** 64 windows with a real prefix down to row r ∈ {56, 48, 32, 16}, then 16 drawn rows. Both arms are
  cut at the same stop row, so loops are closed equally.
  * Pooled over r ≥ 32, the first four drawn rows make 6.5 per 1,000 against the full draw's 17.7 on the same
    rows: a ratio of 0.37 (95% CI 0.14-0.93).
  * At r = 16, the full draw's rate at those rows is itself low (5.6), and the prefix draw matches it.
  * Within 16 drawn rows the rate does not visibly climb.

So real context removes about 60% of the deep rows' excess, which is compounding (H2). The first drawn row after a
real prefix still errs at the rate of a fresh draw's top rows, which is misspecification (H3), matched by T1's
interior over-entropy. The CIs are wide (64 windows, and bad cuts are rare and clustered). DINO and the RGB critic
were not read, because the card stayed with Strata.

**What it changes in the order.**

* H1 picks the moves that relocate boundary bits.
* H3's floor says on-policy RL alone (M5, I15) cannot reach the reals: the first-row error is in the conditionals.
* The bad cut is exactly what I1's valid-partition mask removes by construction. So arl2 (I1) is the step that
  answers both halves, and T2's tell is its gate: bad cuts 0, then DINO.
* M7 is dropped as a reward for hold1. M4 needs an escape path for the busiest fifth of the cells.

## Results of the first night run (2026-11-29, card and CPU)

**T3: the oracle guide buys a quarter of A's gap and none of the pixel tell; M1 and M2 fail the gate.** A is
hold1 with the `arch.guide` knob on: it reads the real window blurred at sigma U(0.5, 2), shifted by up to half a
pixel and given Oklab noise 0.03. It trained for 3.5 h at lr 1e-4 from hold1's weights (`scratchpad/guide1`, 8.2 GB),
with B as ddo_b2 and revise 0.3. Training DINO went 5.51, 5.75, 5.57, 5.29, 4.51 and 4.67 at 0-210 min, so A learnt
to read the guide only after two hours. The read is best.pt (180 min) on 8 seeds, paired against hold1:

| | DINO FD | CLIP FD | pixel AUC | struct AUC | lone links (real 0.055) |
|---|---|---|---|---|---|
| hold1 | 5.80 | 2.36 | 0.589 | 0.612 | 0.063 |
| guided, sigma 1, shift 0.5 | 4.83 (4.50-5.15) | 1.75 | 0.599 | 0.633 | 0.045 |
| guided minus hold1 | **-0.97 +- 0.15** | -0.61 +- 0.04 | +0.011 +- 0.014 | +0.021 +- 0.011 | -0.018 |
| B on the real links | 2.05 (1.86-2.17) | 0.72 | 0.538 | 0.493 | |

The ladder, on seeds 100-400 (sigma 1 there reads 4.73): sigma 0.5 reads 4.49, shift 1.0 reads 5.02 and sigma 2
reads 5.90. DINO tracks how much the guide gives away without a model (its link AUC is 0.73, 0.61 and 0.54 at
sigma 0.5, 1 and 2, above). The guide that training used most stays above the 4.5 line, and the mildest reaches it.
The sheet at 180 minutes follows each real's layout (the bird, the penguin, the boat), with B's colours and regions
more broken than the reals'.

So knowing the layout closes a quarter of A's gap to B-on-reals (0.97 of 3.75 DINO). It leaves the pixel critic
where it was: the 95% interval of the change is [-0.017, +0.039], which is at most 45% of hold1's distance from
chance. The rest of A's error is how it draws boundaries and single pixels, which a pixel-level guide carries only
below sigma 0.5. A big model's draw would carry it no better. M1 and M2 are dead as a fix for local shape, and so
is a pretrained backbone feeding A (asked 2026-11-29: Iris-3B's x0 as the guide). C3 stays only as a layout aid
worth about 1 DINO, behind any idea that moves the pixel critic. The curve was still falling at 3.5 h, so a longer
run would gain some DINO, but nothing suggests it would move the pixel AUC.

**T7: the round trip sits at the kill line, and its cost is the single pixels.** Script:
[`t7_roundtrip.py`](../../../probes/palette/t7_roundtrip.py). libdepixelize is not installed, so the curve is each
colour's blurred indicator at its 0.5 level set (a boundary under curvature smoothing at scale sigma), and the plain
rasteriser is the argmax at pixel centres. The 256 bench reals are judged against themselves, so the floor is 0
(learning 1). Sigma up to 0.55 never flips a pixel.

| sigma | pixels changed | lone pixels (real 0.055) | DINO FD | CLIP FD | pixel AUC | struct AUC |
|---|---|---|---|---|---|---|
| 0.6 | 0.7% | 0.047 | 0.17 | 0.10 | 0.51 | 0.50 |
| 0.8 | 5.6% | 0.017 | 1.02 | 0.60 | 0.77 | 0.80 |
| 1.2 | 15% | 0.005 | 3.86 | 1.91 | 0.95 | 0.96 |

At 0.6 only some lone pixels go, and no judge sees it. At 0.8, the first scale that smooths one-pixel stairs, the
round trip costs 1.0 DINO, and the pixel critic splits it from the reals at 0.77. Two thirds of the lone pixels are
gone by then. So a smooth curve keeps the layout and loses the tell, which is the deliberate single pixel and the
stair (learning 46 found the same tell by painting regions out). M8 is buildable only with a rasteriser that puts
the detail back, and the detail is what A gets wrong today. Kopf-Lischinski keeps one-pixel features as small
blobs, so it would cost less than this lower bound. Until it is installed and read, C4 waits behind C3.

**T4: the draws keep one style per window; H4 is out.** Script: [`t4_style.py`](../../../probes/palette/t4_style.py).
A small CNN learnt, contrastively and from the links and the inside mask alone, which 32 x 32 quadrants share a
real training window: 3,000 steps, and 39% top-1 in its batch of 256. At lr 1e-3 every embedding collapsed to one
point, and 3e-4 with a warmup learnt. On the 99 bench windows whose four quadrants are all inside, the mean cosine
over a window's six quadrant pairs reads 0.613 for the reals. Swapping two quadrants in from the next real window,
the positive control, drops it by 0.397.

| | within-window cosine | draw minus real, paired by window | same-window top-1 |
|---|---|---|---|
| reals | 0.613 | | 0.758 |
| hold1 drawn, 8 seeds (100-800) | 0.573-0.604 | -0.023 +- 0.004 (seeds -0.009 to -0.040) | 0.771 (0.742-0.816) |

The gap is real but small: at most -0.031 (mean minus two standard errors), which is 8% of the positive control's
effect. Retrieval does not separate draws from reals at all. So within a window the draws do not mix conventions
the way two real images would, and a one-style code (M6) can buy at most that 8%. M6 is dropped from the plans
below. The window is 64 x 64, so mixing across a whole scene stays untested.

**The arl2 gate: the local rule removes nothing.** Script: [`arl2_gate.py`](../../../probes/palette/arl2_gate.py).
I1's table among a pixel's four backward neighbours was built behind a knob (`arch.valid_part`), tested and then
removed on this read. On arl1's saved draws it would forbid 0-40 tokens in about 650k, against 5.8k-34k bad cuts (2.2
per 1,000 links at T 0.7, 12.7 at T 1). A token that breaks the rule always makes a bad cut. So nearly all of arl1's
bad cuts close through paths longer than one step, between pixels that are not neighbours. An exact I1 needs the
union-find over the drawn prefix, with each pair of touching regions kept known-different. Doing that only in the
draw is a draw-time correction, which the owner has ruled out unless approved. Doing it in training too means
masking every real pixel by its prefix's components, so a batch runs a raster union-find. arl2 is not trained until
the owner picks one.
