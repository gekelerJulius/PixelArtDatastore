# What could still stop L4 learning the data (review, 2026-11-15 night)

previous: [T 0.9 closes the curve, and L4 conditions on the crop's
nouns](03-t-0-9-closes-the-curve-and-l4-conditions-on-the-crop-s-nouns-20-30.md) · next: [The pixel model's
fixes](05-pixel-model-fixes.md) · [index](../8-any-vs-raster.md)

## Where the run stands

L4 (queue56, `scratchpad/l4n`) has trained 16 h and 66k steps. Since hour 5 its image metrics have stayed in their
seed noise, while held-out CE sits flat at about 0.5445 on data v2. Noun adherence still rises.

| metric | L4 → L2 → G9 | real 4 px → L2 → G9 | real-vs-real floor |
|---|---|---|---|
| dino FD32 | 32.7 | 19.9 | 7.9 |
| clip FD32 | 14.9 | (not read) | (not read) |
| clusters | 0.400 | 0.650 | 1.05 |
| struct | 0.683 | | 0.59-0.64 |

Stage isolation ([6-chain-review](../6-chain-review.md)) puts most of the remaining gap in L4. Given real 4 px
maps, L2 and G9 reach FD32 19.9. Given L4's maps, the chain reads 32.3. The draws
(`scratchpad/l4n/draws_ema_65800.png`) are flat colour patches in plausible bands, sky over ground, with no objects,
some raster streaks and one black draw.

## The measurement: L4 reads context but plans nothing

`probes/palette/l4_context.py` read held-out CE with attention cut to the last W tokens (64 tokens are one row of
4 px blocks). It used the EMA weights on the unconditional path, over 32 held-out v1 windows and 90,912 inside
blocks. 12.1% of blocks copy neither their left nor their upper neighbour ("new" blocks).

| window | ce | ce on new blocks |
|---|---|---|
| full | 0.5159 | 2.744 |
| 1024 (16 rows) | 0.5374 | 2.904 |
| 256 (4 rows) | 0.5926 | 3.240 |
| 128 (2 rows) | 0.6349 | 3.573 |
| 64 (1 row) | 0.7270 | 4.204 |
| 16 | 1.6701 | 7.196 |

- **L4 is not a local texture model.** Cutting it to 16 rows costs 4% of the loss, 4 rows 15%, 2 rows 23%.
- **The new blocks carry the loss**: they are 12% of blocks and about 64% of the nats (0.121 × 2.74 / 0.516).
  Each of them is a decision, made one block at a time in raster order. Nothing in the input says where an object
  goes, so each decision is made with no plan.
- CE cannot see a missing plan. Teacher forcing hands the model the true upper rows, so a plausible continuation
  scores well. Free-running sampling has to commit to a layout and never has one.

This is the known failure of raster pixel-level AR (PixelCNN, Image Transformer): sharp locally, objectless globally.
DiGIT ([2410.12490](https://arxiv.org/abs/2410.12490)) fixed it for ImageNet by k-means'ing DINOv2 patch features
into 16×16 tokens, generating those with an AR, and rendering pixels from them. Unconditional FID went from 24.4 with
VQ tokens alone to 9.7 with the semantic tokens added. RCG and ReDi (papers/README) are the same idea with a vector
or a latent.

## The suspicions, ranked

Value is the share of the remaining gap a point could explain, divided by the hours its fix costs. Each line gives
the point, the evidence, the mechanism and the fix with its cost.

1. **No plan above the raster.** Evidence: the probe and the stage isolation above, and every draw sheet so far without
   one
   object. Mechanism: 4096 raster decisions with no layout. Fix: a semantic plan, DINOv3 k-means codes per 16 px,
   given to L4, then an AR over the 256 codes (DiGIT). Cost: about 80 lines and a warm start; **built as the gate**,
   below.
2. **The nouns enter only as one bias at the input.** Evidence: they explain 0.39% of CE. Mechanism: a bias added
   once cannot say where a noun goes. Fix: the plan carries the where, and the nouns condition the plan's AR. Cost:
   comes with 1.
3. **cfg 3 acts on the caption, which only v1 rows train with.** Evidence: 94% of data v2 rows have the "pixel art"
   caption. Mechanism: guidance amplifies a weak, narrowly trained direction. Fix: guide on the nouns and the plan,
   once those are read. Cost: an eval flag.
4. **Capacity is spent.** Evidence: 30.2M params have seen about 7x their compute-optimal tokens, and CE has been flat
   for 11 h. Mechanism: no more is learned at this size from this signal. Fix: none alone. Rule 10 says capacity was
   not the lever; this rule was measured on the diffusion student, so it is a fallback only if 1 fails.
5. **Exposure bias.** Evidence: the raster streaks and the black draw (28). Mechanism: a sampled error is copied
   forward, because copying is 88% of blocks. Fix: a plan bounds the drift. Scheduled sampling is the fallback.
6. **The window has no wider scene.** Evidence: 42% of scenes are over 256 px. Mechanism: the crop is a cut of a
   layout L4 never sees. Fix: geo already says where the crop sits; a plan of the whole scene is later work.
7. **REPA aligns block 4 to DINO, but only as a feature target.** Evidence: dino cos 0.79-0.82, flat. Mechanism: an
   aligned feature does not mean a committed layout. Fix: with a plan input, REPA becomes partly redundant. Cost:
   none now.
8. **The eval noun sets come from other windows and may conflict with the scene.** Evidence: the sheet's found sets
   match part of the given ones. Fix: per-draw bench crop nouns. Cost: small, next restart.
9. **The REPA SigLIP target is the scene's vector, not the crop's.** Mechanism: a 256 px crop of a big scene is
   aligned to the whole scene's meaning. Fix: the crop's vector. Cost: small, next restart.
10. **noun_f1 is one number over all noun types.** Fix: a breakdown by type (objects, figures, ground). Cost:
    eval only.
11. **The 4 px block's commonest 2 px slot drops thin lines**, such as outlines. Evidence: the L2 stage repairs some.
    Mechanism: a one-pixel outline loses the vote. Cleared for now: L2 given real 4 px reaches 19.9.
12. **Pointer head over palette entries**: the slot order is per scene. Cleared earlier by the sorted-slot fix.
13. **Taste in geo**: read, as the cfg arms showed. Cleared.
14. **Constant LR** is settled. Not raised.
15. **EMA 0.9995** has a horizon of 2000 steps, short against 66k steps, so the EMA tracks the plateau. Cleared.
16. **The CLUW mix** matches v1's scene mix. Measured (TV 0.34 against 0.62 unweighted). Cleared.
17. **Data v2 rows are mostly not scenes.** Weighted by strata. Cleared.
18. **cfg's unconditional half zeroes the nouns.** This is intended, so the nouns are guided. Cleared.
19. **The KV cache path equals teacher forcing**, which the check asserts. Cleared.
20. **The bench crop is the centre window**, and so is L4's draw. It is a fair sample. Cleared.
21. **dino FD32 is noisy at 1-2 per seed.** The plateau is inside it, so the plateau holds. Cleared.
22. **A plan in DINO space may flatter dino FD32** (rule 18). Mechanism: the plan is DINO codes, and the judge reads
    DINO. Guard: read clip FD32, struct and the pixel critics as the out-of-space judges.
23. **The oracle plan is an oracle** (rule 4). The gate is a stage test like real4, not a result. The deployed chain
    needs the plan's own AR.
24. **Inside-only patches**: a patch under 50% inside gets the "no plan" code. Harmless, since such patches are edges.
25. **The plan codebook is fitted on 0.9M patches from the training mix**, and K 1024 may be too coarse or too fine.
    The used-code count is logged. A sweep of K is a follow-up only if the gate is close.
26. **DINO patch features at 16 px for pixel art**: DINO sees the clean canvas at 256 px, so a 16 px patch is 4×4
    blocks. This matches DiGIT's 16×16 grid.
27. **The black draw** shows that a draw can fall into the all-outside or a dark mode. A plan should bound it; watch
    the sheet.
28. **Raster order itself**: ANY order tied raster (part 2). Cleared.
29. **Eval cost**: one hourly eval of 128 draws through L2, plus the suite. That is under the 10% budget at
    EVAL_S 3600. Cleared.
30. **Throughput**: L4 draws a window in about 2 s. A plan AR over 256 tokens adds about 6% of that. Cleared.

## Built: the PLAN gate (queue57, 2026-11-15 night)

`PLAN=1` in `scratchpad/l4_ar.py`:
- A codebook of K 1024 is fitted once with spherical k-means: 25 iterations over DINOv3 patch features of about 120
  batches from the training mix, saved as `scratchpad/plan_k1024.npy`.
- Each 16 px patch gets its nearest code, and a patch under half inside gets code K. The code's embedding, initialised
  at zero, is added to its 4×4 blocks' positions. The whole plan is dropped 10% of the time.
- Training reuses the DINO forward pass that REPA already makes.
- Evaluation reads held-out CE with and without the plan ("plan explains X%"). The draws use the bench reals' own
  plans, which makes this an oracle, as real4 is for L2.
- The run warm-starts from queue56's `last.pt` into `scratchpad/l4p`. queue56 was stopped with `stop_run.sh`.
- queue57 ran out of card memory at its first backward, at 10.0 of 11.6 GB. The plan embedding now broadcasts over
  its 4×4 blocks instead of repeating, and queue57b runs the gate at 9.7 GB.

**Expectation:** held-out CE falls from about 0.545 toward 0.48. Oracle dino FD32 falls from 32 toward the real-4px
chain's 17-20, clusters rise toward 0.65, and clip FD32 and struct improve with it (they are the out-of-space check).

**Kill rule:** if oracle dino FD32 is still at or above 28 after about 2 h of train time, the plan is not the lever.
Capacity (point 4) or sequence length is next.

**If it passes:** build P16, an AR over the 256 plan codes conditioned on nouns, geo, taste and cluster, as cheap as
L4. Then judge the deployed chain P16 → L4 → L2 → G9 with no oracle.

## 00:55: the first gate eval (1 h of plan training, step 69650)

| eval | ema ce | plan explains | dino FD32 | clip FD32 | struct | clusters | noun_f1 | shuf |
|---|---|---|---|---|---|---|---|---|
| queue56, 23:30 (no plan) | 0.5445 | | 32.73 | 14.85 | 0.683 | 0.400 | 0.190 | 0.104 |
| queue57b, oracle plan | 0.5422 | 0.47% (raw 1.39%) | 31.32 | 14.64 | 0.700 | 0.400 | 0.185 | 0.103 |

- **CE moved past the old plateau**: 0.5422 against 0.5445, with the raw weights reading the plan at 1.39% against the
  EMA's 0.47%. The EMA has seen about 3,000 steps of an input that started at zero, so it lags.
- **The suite has not moved yet**: every number is inside its seed noise.
- **The sheet has changed**: draws now follow their real's layout. Draw 4 is a framed dark-red interior where the
  real is a throne, 13 a busy coloured scene under an axolotl, 14 a black-and-white building, and 2 a tree on
  green. The old sheets held only bands. Objects are still shapeless blobs.

**Then:** the kill rule reads the 2 h eval (about 01:55). Oracle dino FD32 at or above 28 there stops the gate.

## 02:00: the 2 h eval fails the kill rule

| eval | ema ce | plan explains | dino FD32 | clip FD32 | struct | clusters | noun_f1 | shuf |
|---|---|---|---|---|---|---|---|---|
| queue57b 2 h, oracle plan | 0.5357 | 1.56% (raw 1.96%) | 33.60 | 15.26 | 0.744 | 0.350 | 0.191 | 0.099 |

- **CE keeps falling** (0.5445 → 0.5357), but the plan explains only 1.6% of it, against the 12% expected. A 16 px
  DINO code says little about which palette slot each block takes.
- **The suite is no better, and slightly worse** (dino FD32 33.6, clusters 0.35). The kill rule (FD32 ≥ 28 at 2 h)
  stops the gate. The plan is not the lever for realism, even as an oracle.
- **The sheet shows that shape follows the plan**: silhouettes sit where the real's figures are (a scorpion shape in
  15, a robot in 29, a standing figure in 11). Yet the surfaces are flat blobs and raster streaks, with no outline or
  shading. The gap now looks local: it is the 4 px texture, not where things go.

**Next (queue58):** split that local gap into drift and distribution. `TF=1` draws every block from p(x_i | the real
blocks before it), through the same L2 → G9 → suite, for l4n and l4p. If FD32 lands near real4's 19.9, the gap is
drift (exposure bias), and the fix is in sampling or training on the model's own context. If it stays near 33, the
per-block distribution itself is wrong, which points at capacity or the token (point 11: the commonest slot drops
thin lines).

## 02:16: real context does not rescue the draws (queue58)

| TF draws, cfg 3 T 1.0 | stat_gap | dino FD32 | clip FD32 | struct | clusters |
|---|---|---|---|---|---|
| l4n (no plan) | 0.245 | 31.23 | 13.32 | 0.773 | 0.450 |
| l4p (oracle plan) | 0.233 | 30.63 | 13.09 | 0.764 | 0.400 |

Every block was drawn from p(x_i | the real blocks before it), so the layout is the real one. FD32 still reads 31,
against free-running's 33 and real4's 19.9. The sheet (`scratchpad/l4tf/draws_ema_66350.png`) shows the reals'
layouts with their outlines and fine detail broken into scattered wrong blocks.

The test is not clean: blocks drawn one at a time are independent, so even a perfect model would scatter some
noise. What it does show is that **scattered wrong blocks cost FD32 as much as the missing objects**, so the
per-block error rate is the lever the suite reads first.

**Next (queue59):** TF at argmax, to see whether the model's likeliest block given real context rebuilds the real
map. Then free-running l4n with min-p 0.05, 0.1 and 0.2 at T 1.0 (`MINP`, Nguyen et al. 2024), to see whether
cutting each block's unlikely tail removes the speckle without T's flat copies. T alone was swept in part 3.

## 02:50: the gap is the per-block distribution, and min-p cannot cut it (queue59)

| l4n draw | dino FD32 | clip FD32 | clusters | stat_gap |
|---|---|---|---|---|
| free-running, T 1.0 (queue56) | 32.7 | 14.9 | 0.40 | |
| TF, T 1.0 | 31.2 | 13.3 | 0.45 | 0.25 |
| TF, argmax | 25.8 | 10.5 | 0.53 | 0.82 |
| free-running, min-p 0.05 | 60.1 | 27.6 | 0.25 | 15.7 |
| free-running, min-p 0.1 | 69.7 | 30.9 | 0.20 | 20.6 |
| free-running, min-p 0.2 | 76.2 | 33.2 | 0.18 | 30.6 |
| real 4 px tokens | 19.9 | | | |

- **Drift is small.** Real context instead of its own buys 1.5 FD32.
- **The model's best guess, given the real context, still misses** by 6 FD32 (argmax 25.8 against 19.9). That part
  is the per-block distribution itself. Sampling it adds another 5.
- **Every min-p collapses the draws into one flat fill** (`scratchpad/l4mp0.1/`). At almost every block, copying a
  neighbour is the likeliest choice. A new colour or an edge is always a tail choice, and min-p cuts the tail. L4
  does not know where an edge goes, so it spreads a little "change here" over every block. Sampling then places
  edges at random, which is the speckle; truncation removes them all.
- No sampler setting fixes this. The per-block prediction has to get sharper about where edges go.

**Next (queue60): is it capacity?** Train CE (about 0.45) sits below held-out (0.536), but held-out is v1's split,
so that gap is not a clean overfit reading. The cheap test is to grow l4n from depth 12 to 24, with the new blocks
interleaved and zero-initialised as identities (`blocks.{2j}` ← old `j`). The grown net then starts as the old
function, and runs with a fresh AdamW at constant LR (59.4M params). **Expect:** if capacity is the lever, held-out
CE falls below 0.535 within 2 h of train and dino FD32 below 30. **Kill:** CE at or above 0.540 or FD32 at or above
31 at 2 h ends it, and capacity joins rule 10. **Then:** if it passes, keep training while evals improve. If it
fails, the lever is the token or the order: a token that keeps edges (point 11), or ANY order, which led at T 1.0.

## 05:20: depth 24 fails its gate (queue60)

| l4g (depth 24, batch 12) | raw ce | ema ce | dino FD32 | clip FD32 | struct | clusters | noun_f1 | shuf |
|---|---|---|---|---|---|---|---|---|
| 0.9 h | 0.5552 | 0.5450 | (draws ran out of memory) | | | | | |
| 1.7 h | 0.5560 | 0.5461 | 31.90 | 14.63 | 0.708 | 0.400 | 0.166 | 0.116 |

Doubling the depth leaves CE where it was and FD32 where it was (l4n: ema CE 0.5445, FD32 32.7). The kill rule
holds, and capacity joins rule 10. Fixes the run needed: L4 and L2 take their depth from `L4_DEPTH` and
`L2_DEPTH` (G9 and L2 read the shared `DEPTH`), batch 12 for memory, and an eval draw chunk of `16 * 12 // DEPTH`.

**Next (queue61): is L4 noise-limited?** The raw weights read 0.01 above the EMA's in every eval, and CE was flat
for 11 h at a constant LR. `ACCUM=4` steps once every 4 batches (64 windows, 262k tokens), which cuts the gradient
noise 2x at the same LR. It resumes from l4n. **Expect:** if noise is the floor, raw CE closes on the EMA's within
the hour and ema CE goes under 0.540 by 2 h, with FD32 under 30. **Kill:** ema CE at or above 0.542 at 2 h. **Then:**
if it fails, capacity and noise are both out, and the lever is the token or the order (point 11, ANY).

## 07:40: less gradient noise fails too (queue61)

| l4a (ACCUM 4) | raw ce | ema ce | dino FD32 | clip FD32 | struct | clusters | noun_f1 | shuf |
|---|---|---|---|---|---|---|---|---|
| 1 h | 0.5495 | 0.5478 | 32.11 | 14.72 | 0.733 | 0.350 | 0.180 | 0.091 |
| 2 h | 0.5449 | 0.5444 | 32.86 | 14.78 | 0.717 | 0.425 | 0.184 | 0.113 |

Raw CE closed on the EMA's (the gap fell from 0.01 to 0.0005), so the noise was real. But the EMA had already
averaged it away, and ema CE stays at 0.5444. The kill rule holds. Layout, sampling, depth and gradient noise are
all out, and about 0.544 is L4's floor on this token.

**Where the gap is.** Real 2 px cells → G9 read FD32 1.5, real 4 px tokens → L2 → G9 about 19, and L4's draws about
32 (part 7/01, this part). About 17 of the 32 is lost at the 4 px hand-off: the commonest-slot token drops every
1-2 px line, outline and highlight, and L2 must invent them with no hint of place. L4 learns from that same
outline-free map, so where an edge goes is not in its sequence at all.

**Proposed next (owner's call, 07:40):** one model over 2 px cells. L4's trunk keeps its 64x64 steps, and a small
depth head (RQ-Transformer 2203.01941, MEGABYTE 2305.07185) emits each block's four 2 px cells in turn, each its
own palette pointer. L2 goes; G9 and the fill stay, since they sit at the floor. The trunk warm-starts from l4n.

## 09:30: one model down to the pixel (queue62, owner: build it)

The owner asked for every pixel to be decided by a model that sees everything, rather than G9's local, two-colour
hop. `PIX=1` in `l4_ar.py`: the trunk's step is still a 4x4 block, but it reads the previous block's 16 pixels,
and a 3-layer depth head (width 256, 2.4M params) emits this block's 16 pixels one at a time as palette pointers.
The old token input stays, computed from the pixels, and the pixel input starts at zero, so step 0 is l4n exactly.
L2 and G9 go: draws are cut to the bench's centre crop and filled. `check` (CPU) shows argmax draws equal teacher
forcing at cfg 1 and 3. The head trains on 4,096 inside blocks per batch: L4 alone peaks at 10.0 GB, and 16,384
ran out of memory. Same step speed as L4. Out: scratchpad/l1p.

**Expect:** pixel CE falls fast in the first hour, and the draws regain the 1-2 px lines and outlines the chain lost.
**Gate at 2 h:** dino FD32 under 28 (the chain reads about 32), or objects on the sheet. **Then, if it fails:** a
coarse map the model predicts first, then its pixels; or the ANY order.

## 11:40: the pixel model learns fast but trails the chain at 2 h (queue62)

| l1p (PIX) | raw ce/px | ema ce/px | dino FD32 | clip FD32 | struct | stat_gap | clusters | noun_f1 | shuf |
|---|---|---|---|---|---|---|---|---|---|
| 1 h | 0.442 | 0.537 | 61.69 | 28.76 | 0.975 | 6.13 | 0.200 | 0.105 | 0.089 |
| 2 h | 0.398 | 0.409 | 36.67 | 24.36 | 0.933 | 1.03 | 0.250 | 0.125 | 0.076 |

At 1 h a fifth of the EMA was still the untrained head, and the sheet was flat fields under speckle. At 2 h the sheet
holds shapes, a rock texture and figures, with speckle left in a few draws. The gate (FD32 under 28) fails, but every
number moved a lot, so the run goes on with fixes instead of a fallback. Draws took 618 s an eval, the same as the
chain's 368-806 s, so the head is not the slow part.

**Next (queue63, l1q), resumed from l1p:** the trunk saw a loss at only the head's 4,096 of ~65k blocks, so the 4 px
token loss comes back on every block (`TOKW` 0.25). The head's blocks favour those with more than one colour
(`HARDW` 4). The head reads the 9 pixels above, left and at the corner of its block (zero-init), against speckle and
seams. `lone1`, the share of pixels no 4-neighbour matches, measures the speckle. Evals every 2 h keep the eval at
about 9% of the card. **Expect:** lone1 near the reals' and FD32 under 33 at the first 2 h eval. **Then:** a
colour-free plan on the pixel model, with real plans first (owner to discuss what the plan carries).
