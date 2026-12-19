# Coarse to fine, part 1: G6, G8 and G9: the last hop (2026-11-11)

[index](../coarse-to-fine.md) · next: [G10 to G10f: flow on the 2 px map (2026-11-11 - 11-12)](2-g10-to-g10f.md)

Part of [the native palette-index model](../../palette-index.md). **G6 and G8 failed; G9 passes from 2 px, fails from 4
px** (2026-11-11).

**Idea (owner; first recorded as the quadtree of [multiref-and-tokens.md](../../multiref-and-tokens.md) § T, restated
2026-11-11).** Assign one token to a large block. Then split the block and change only the parts where that
token is wrong, down to single pixels. A block that is already right is never visited again, so most pixels are
never decided one by one.

**What § T already measured** (CPU gates, no model trained):
* T0, a quadtree over an exact patch vocabulary: 0.27 symbols/px. 80% of non-flat 8x8 blocks are not in a 65k
  vocabulary, so patches above 4x4 are not reused.
* T5, colours by role: 56% of pixels are "same as left", 22.5% "copied from above". A real colour choice happens
  at about 5% of pixels.
* T6, BPE merges of role tokens along rows: 0.095 symbols/px, and bits fall only 16%. **Merging saves steps, not
  difficulty.**

**Measured today** (1,000 training scenes, the 64 tokens of [tokens](../tokens.md); a pyramid of block modes from 32
px down to 1 px, descending only into blocks that are not uniform):

| level (px) | visited / px | colour changes / px | stops / px |
|---|---|---|---|
| 32 | 0.0010 | 0.0010 | 0.0001 |
| 16 | 0.0035 | 0.0012 | 0.0003 |
| 8 | 0.0126 | 0.0038 | 0.0019 |
| 4 | 0.0430 | 0.0123 | 0.0097 |
| 2 | 0.1334 | 0.0413 | 0.0509 |
| 1 | 0.3302 | 0.1357 | 0.3302 |
| all | **0.524** | **0.195** | |

One colour decision for every five pixels; the rest are keep or stop marks. A strict quadtree that splits every
non-uniform block has 0.41 leaves/px (2,000 scenes), and 75% of pixels already equal their 4x4 mode (g3d's
underfit check), so "fix what is wrong" saves more than "split what is mixed".

**Assessment.**
* It is a speed gain, not a quality gain. The hard decisions are the same 5-20% of pixels where a new colour
  starts: outlines, highlights, object edges, which is what the masked models missed.
* It needs G5's answer first: whether deciding in sequence, each decision seeing the ones before it, fixes
  flat-or-speckle. The hierarchy depends on the same thing.
* The top-down form fits better than BPE tokens: a fixed grid, the layout-then-detail design as its first level,
  convolutional. BPE has fewer symbols (0.095) and needs a 64k vocabulary, variable-length sequences and a
  transformer.
* **The trap:** keep / change marks within a level must see their already-decided neighbours. Decided
  independently they are the masked models' speckle again.

**When.**
* G5 passes: build this next, as G5's fast form. A 512 scene is about 260k sequential steps in G5; this visits
  about half the nodes and decides a colour at a fifth.
* G5 drifts or speckles: build this next, as the quality attempt. Each level has less to invent, and the coarse
  levels fix structure before any pixel is drawn.

Pass, either way: DINO on the real's own 32x32 layout under Iris's 0.895, edge density and isolated pixels near
the reals', and the measured steps per scene beside G5's.

**G6** (`g5_ar.py` with `F=2 LEVELS=1,2`, out `scratchpad/g6/`). G5 read chance on the named stats and
DINO 0.999 with garbled objects, so this runs as the quality attempt. G5's net, 13.4M, with a level embedding;
one set of weights draws both hops, 4 -> 2 px and 2 -> 1 px. Each level's cell is the mode of its block, a
training crop is 64 cells a side at either level, and steps alternate. At 2 px a cell reads 30 px of drawn
context, and the 1 px hop only chooses between what a 2x2 block already narrowed down. Every cell is still
visited: skipping the uniform blocks is the speed-up and comes after the quality result.

Expect: the 2 -> 1 hop near-deterministic (CE well under G5's 0.414), the 4 -> 2 hop carrying the difficulty,
objects readable where the 4 px layout shows them. If DINO stays near 1.0 with clean texture, the missing piece
is above 4 px: add the 8 and 16 px levels and give the parent net a whole-image view.

**Result so far (2026-11-11).** 10,050 steps in 1 h. Held-out CE a cell: 0.505 for 4 -> 2 px and 0.316 for
2 -> 1 px. The fine hop is not near-deterministic, and the two together are 0.316 + 0.505 / 4 = 0.442 a pixel
against G5's 0.414, with each level on half the steps: a tie at best. The caption gap is 0.0003 at both levels.
On the real's own layout at T 1.0: DINO 1.000, named 0.441, edge 0.211, isolated 0.053, run 3.9 (reals 0.181 /
0.026 / 4.7), G5's row again. 1,078 s for 128 crops through two hops. T 0.9: DINO 0.998, named 0.655, edge 0.139,
isolated 0.018, run 6.3 (G5: 0.994 / 0.590). The sheet
(`scratchpad/g6/sheet.png`) is G5's: big shapes follow the layout with clean edges, and anything with parts (a
knight, a handheld console, a chair's carving) is garbled, with horizontal streaks. Two hops
of this net below 4 px do not add structure.

**Which hop garbles (2026-11-11).** `START=2` draws only the 2 -> 1 px hop, from the real's own 2 px map
(`scratchpad/g6/sheet_from2.png`):

| start | T | DINO | named | edge | isolated | run |
|---|---|---|---|---|---|---|
| real 4 px layout | 0.9 | 0.998 | 0.655 | 0.139 | 0.018 | 6.3 |
| real 2 px map | 0.9 | **0.957** | 0.520 | 0.170 | 0.025 | 5.17 |
| real 2 px map | 1.0 | 0.977 | 0.409 | 0.198 | 0.044 | 4.25 |
| reals | | | | 0.181 | 0.026 | 4.72 |

From 2 px the objects are readable (the knight, the console, the throne) with small faults: stray streaks, smeared
lettering. So the garbling is made in the 4 -> 2 px hop, where one cell of a 30 px face has to be invented from 7
layout cells and the masked convs see 15 rows up and nothing else of the drawing. The 2 -> 1 hop is not finished
either: 0.957 is still above Iris's 0.895.

**G8** (`scratchpad/g8_hop.py`, out `scratchpad/g8/`): the 4 -> 2 px hop as a transformer. A causal transformer
(19.0M) over the 32x32 parent cells of a 128 crop; each position emits its 2x2 children one after another through
a small head, so the joint is exact, and every block reads all blocks drawn before it plus the whole parent layout
(two bidirectional layers). 1 h, then the bench's 2 px maps are finished by G6's 2 -> 1 hop (`g5_ar.py bench` with
`LAY=`). Yardstick: held-out CE a 2 px cell against G6's 0.505, and the chain's DINO against the two rows above
(0.998 is no gain, 0.957 is the most this hop can give).

Expect: CE 0.45-0.48 and a chain DINO of 0.97-0.98 at T 0.9, objects mostly readable. Then:
* **chain near 0.957:** the hop is solved at 128; the same change goes into the 2 -> 1 hop, and the hop needs a
  window scheme for scenes over 128 px.
* **CE lower but the chain still ~0.998:** the fault is not the view but what a 4 px layout leaves undetermined;
  sample at lower temperature only in this hop, or train it longer and larger before changing the design.
* **CE no lower than 0.505:** the conv net was not short of context; look at the objects' size in 4 px cells and
  move the detail model's start to a finer real layout (the layout stage then draws at 2 px).

**G8 result (2026-11-11): failed, and it rules the view out.** 9,250 steps in 1 h. Held-out CE a 2 px cell 0.6958
at 10 min, 0.5206 at 40, **0.5055** at the end: G6's conv net to the fourth digit (0.505), not the 0.45-0.48
expected. The drawn 2 px maps (`scratchpad/g8/sheet2px.png`, 86 s for 128) are G6's: big shapes follow the layout,
and the knight, the throne's carving, the console and the sunset's power lines are garbled or gone. The chain
bench was stopped unrun (owner: the draws already say it). A conv net with 15 rows of view and a transformer with
all of it land on one CE and one failure, so what the hop lacks is not sight of the drawing. Left: what a 4 px mode
layout leaves undetermined and how lines are carried, which is the next measurement and G9.

**If G8 does not close it: the other root causes, planned ahead (owner, 2026-11-11).** In the order they would be
tested, each with the check that tells it apart:

| cause | what it would look like | check | fix |
|---|---|---|---|
| slow start, not a ceiling | CE above 0.505 and still falling at 1 h | the curve's slope at the last two evals | convs for the local part with attention on top, same budget; then a longer run |
| drift on its own draws (exposure bias) | CE under 0.505, chain still ~0.998 | the model's NLL on its own draws against reals; a draw continued from a real top half | lower temperature or top-p in this hop only; train the next hop on noised or drawn parents |
| too small or too short for objects | CE falls with size and time, held-out tracks train | a 2x time, 4x size run: is the curve still bending? | scale it; the draw cost is the limit |
| too little data | held-out CE stalls while train CE falls | the train/held-out gap | pretrain on gated pixel art beyond the 50,920 scenes |
| the mode pyramid hides what objects are made of | CE fine, thin parts (outlines, a sword) wrong at every size | NLL split by cells on a 1 px line against the rest | learned coarse codes instead of the block mode, or a lossless pyramid (a child block keeps its parent pixel) |
| likelihood does not weigh coherence | CE at its floor, DINO still high | none cheaper than the result itself | critic fine-tune by policy gradient (todo 195): an exact AR model has the log-probabilities it needs |

What stays limiting for the approach whichever way G8 lands: the layout has no source of its own yet (no condition
is followed, [caption pressure](../caption-pressure.md)), exact AR is slow on a 512 scene, and the palette is a
separate stage.

**What the block mode hides (2026-11-11, `scratchpad/pyr_loss.py`, the 128 bench crops, CPU).** A thin pixel is one
that differs from both neighbours on at least one axis: 21.2% of pixels.

| | all pixels | thin pixels |
|---|---|---|
| G6's 2 -> 1 px CE a pixel | 0.328 | **1.073**, 69.2% of the nats (the rest: 0.128) |
| equals its 2 px parent: mode / NEAREST | 0.831 / 0.799 | 0.493 / 0.444 |
| token shows in the parent cell or one beside it (2 px): mode / NEAREST | | 0.763 / 0.770 |
| equals its 4 px parent: mode / NEAREST | 0.752 / 0.661 | 0.299 / 0.305 |
| token is one of its block's top two: 2 px / 4 px | 0.973 / 0.918 | 0.897 / 0.704 |

* **The lines are where the last hop's uncertainty is**: a fifth of the pixels, two thirds of the nats, and a
  quarter of them have a token the 2 px parent does not show anywhere nearby.
* **NEAREST subsampling is not the fix.** It shows a thin pixel no more often than the mode does, at either size,
  and the upscaled parents read the same to the judges (2 px: DINO 0.992 both, named 0.851 / 0.838).
* **A second token a block would be**: with the block's two commonest tokens the 2 px parent names 89.7% of thin
  pixels' tokens (97.3% of all), leaving their place among four. 58.9% of 2 px blocks are uniform (36.0% at 4 px),
  which is also the skip that makes the draw cheaper.
* The pyramid does not remove nats, it moves them between hops. What a rule can change is which hop has to
  invent a line and how much of the drawing it sees when it does.

**Compute where the detail is (owner, 2026-11-11).** The coarse level can say which blocks are flat before the
fine one is drawn: with two tokens a block, "uniform" is one of its answers, and a uniform block is never opened
again (a quadtree). A transformer takes the remaining blocks as a sparse sequence with 2D positions; a conv net
cannot. Measured on the 128 bench crops, the share of blocks that are not uniform: 32 px 0.966, 16 px 0.896,
8 px 0.793, 4 px 0.640, 2 px 0.411. The last hop draws a median 6,144 of 16,384 pixels (p90 10,874) and the whole
tree from 32 px a median 10,116 cells (p10 5,604, p90 16,068) against about 21,800 dense: **2.7x on the last hop,
2.2x overall**, and attention's cost falls with the square. Not an order of magnitude: these scenes are not that
flat in tokens that keep lightness. Runs with the two-token blocks, after G8.

**G9** (`scratchpad/g9_tree.py`, out `scratchpad/g9/`): two tokens a block and the
quadtree in one net (about 20M). A block is (commonest, second-or-uniform); only mixed blocks are opened. Dilated
convs read the dense parent map, a causal transformer with cached keys runs over the mixed blocks alone, and each
emits its four children's (a, b) a symbol at a time, masked to the palette. One set of weights draws 8 -> 4 -> 2
-> 1 px on 128 crops, 90 min, the last hop on half the steps. Bench from the real's own two-token map at 2, 4 and
8 px, with each level's drawn share of mixed blocks beside the reals' (a wrong "uniform" cannot be repaired).

Expect: from 2 px DINO at or under 0.93 (G6 from the 2 px mode: 0.957), since the parent now names nine in ten
line tokens; from 4 px 0.97-0.99 (G6 0.998); mixed shares within 0.03 of the reals'. Then:
* **from 2 px passes, from 4 px does not:** the hop to 2 px is the weak one. Run the drift check (the model's NLL
  on its own draws, a draw continued from a real half) before scaling it.
* **both pass:** move the start up: the 32 and 16 px levels with the caption, on whole scenes.
* **from 2 px no better than 0.957:** naming the tokens was not the limit, placing them is; the critic
  fine-tune (todo 195) is next, on this net.

**G9 result (2026-11-11): the last hop is solved, the hop to 2 px is not.** 25,350 steps in 90 min, 20.7M.
Held-out nats a crop from the real 8 px map 11,955 / 8,963 / 8,361 / **8,196** at 10 / 40 / 70 / 90 min; from the
4 px map (hops to 2 and 1 px, the exact likelihood of the 1 px image) **6,728 against G6's 7,246**.

| start (real two-token map) | T | DINO | named | edge | isolated | run_px | mixed share drawn / real |
|---|---|---|---|---|---|---|---|
| 2 px | 0.9 | **0.652** | 0.361 | 0.184 | 0.028 | 4.56 | |
| 2 px | 1.0 | 0.717 | 0.378 | 0.188 | 0.031 | 4.50 | |
| 4 px | 0.6 | 0.959 | 0.601 | 0.142 | 0.011 | 6.04 | 2 px 0.282 / 0.377 |
| 4 px | 0.8 | 0.984 | 0.483 | 0.165 | 0.022 | 4.94 | 2 px 0.339 / 0.377 |
| 4 px | 0.9 | 0.985 | 0.441 | 0.182 | 0.026 | 4.49 | 2 px 0.368 / 0.377 |
| 4 px | 1.0 | 0.998 | 0.456 | 0.201 | 0.039 | 4.09 | 2 px 0.388 / 0.377 |
| 8 px | 0.9 | 1.000 | 0.448 | 0.170 | 0.027 | 4.65 | 4 px 0.614 / 0.609 |
| reals | | 0.59-0.64 | | 0.181 | 0.026 | 4.72 | |

* **From 2 px it nearly passes** (G6 from the 2 px mode: 0.957): the second token was the last hop's missing
  information, and the stats sit on the reals'.
* **From 4 px nothing moved** (G6 0.998): the knight, the throne's carving, the power lines and the text are garbled
  as before (`scratchpad/g9/sheet_from4.png`). A better likelihood did not buy objects.
* **Not drift, not sampling noise.** The garbling starts with the first blocks drawn, at the top of the crop, and
  T 0.6 draws flatter blobs with the same broken objects: the model's own most likely 2 px map is wrong. Left of the
  root-cause table: too small or short, too little data, likelihood not weighing coherence.
* **"Uniform" is calibrated**: drawn mixed shares within 0.01 of the reals' at T 0.9 on both levels, so no
  per-level bias on U is needed at that temperature.

**G9 finishing Iris (2026-11-11): Iris's tell is in its 2 px map.** Iris's 128 bench draws, tokenised, are
DINO 0.867 (0.895 raw). Through G9's last hop from their 2 px two-token map: **0.926** (T 0.9) / 0.936, named 0.740,
edge 0.221, isolated 0.047, run_px 3.39 (`SRC=` on the bench, `scratchpad/g9/s128_gen33_25h_retr_c3s6/`). The
objects hold (knight, penguin, skyline) and G9 renders Iris's speckle faithfully: Iris's 2 px map has 0.485 of its
blocks mixed against the reals' 0.377. Keeping only Iris's 2 px colours and letting G9 choose second tokens and
uniform calls from Iris's 4 px map (`FORCE_A=1`) is worse, 0.990, mixed 0.502: the speckle is in the colours
themselves. Iris + G9 is not the generator; G9 needs its own structure.

**Data is not the limit.** best.pt on 509 train images against the 509 held out: 8,288 against 8,196 nats a crop
(`GAP=1`), no gap, and the curve was still falling at the end. Cause 3 next.

**G9 big** (`scratchpad/g9big.sh`, out `scratchpad/g9big/`): the same net at d 768 (80.6M), half batch, 3 h, ~3.6
steps/s, about G9's crops seen. Expect the hop to 2 px under 3,600 nats a crop (3,942) and from 4 px DINO under
0.95. Then:
* **nats down and DINO under 0.95:** size is the lever; find the cheapest size that holds it, then the 32/16 px top.
* **nats down, DINO unmoved:** likelihood does not buy coherence here; the critic fine-tune (todo 195) on this net.
* **nats barely down:** the two-token hop to 2 px is near its floor at this data; change what the 4 px level
  carries (more tokens or learned codes) rather than the net.

G9 big at 10 / 40 min: 11,752 / 8,939 nats a crop from the 8 px map (G9 11,955 / 8,963), hop to 2 px 5,238 /
4,158 (G9 5,435 / 4,234): level so far, on a schedule whose rate is still high at 40 of 180 min. At 70 min 8,177 (hop to
2 px 3,877), already under G9's
final 8,196 / 3,942, and stopped there: **its best.pt from 4 px is DINO 0.987 / 0.994 at T 0.9 / 1.0** (G9 0.985 /
0.998), named 0.453, the same garbled objects, mixed share 0.369 against 0.377. 4x the weights bought 3% of the
hop's nats and nothing a judge sees: size is not the lever at any size we would draw with.

**AUC saturates, so it cannot judge a stop on its own** (owner, 2026-11-11). A linear probe pins any consistent tell
at ~0.99 until the draws are close, then falls fast. `scratchpad/graded.py` (CPU) adds two graded numbers per bench:
the C2ST's mean margin (fake minus real decision value) and the Frechet distance on DINO features in 32 PCA dims fitted
on the reals (FD32; at 128 a side it has a sampling bias, so read it between rows, not as an absolute):

| from | T | AUC | margin | FD32 |
|---|---|---|---|---|
| G9, real 2 px | 0.9 | 0.652 | 1.55 | 1.6 |
| Iris + G9, Iris 2 px | 0.9 | 0.926 | 5.30 | 9.1 |
| G6, real 2 px | 0.9 | 0.957 | 6.14 | 7.0 |
| G9, real 4 px | 0.6 | 0.959 | 7.47 | 11.7 |
| G9, real 4 px | 0.9 | 0.985 | 8.66 | 16.1 |
| G9 big (70 min), real 4 px | 0.9 | 0.987 | 8.54 | 15.3 |
| G6, real 4 px | 0.9 | 0.998 | 9.61 | 23.5 |
| G9, real 8 px | 0.9 | 1.000 | 10.79 | 31.6 |

The graded numbers show progress the AUC hid: G6 to G9 from 4 px is FD32 23.5 to 16.1, a third of the way to the
from-2 px row, under an AUC that went 0.998 to 0.985. G9 big moved 0.8 of the remaining ~14.5, which is 5% for 4x
the weights. That supports the stop, but on a single checkpoint: a run that is still learning shows up as a falling
FD32 between checkpoints well before the AUC moves. From here a stop is decided on FD32 and margin across
checkpoints, together with held-out nats; AUC is the final pass/fail test.
