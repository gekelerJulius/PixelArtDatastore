# Layout first, then detail (G3, 2026-11-11)

Part of [the native palette-index model](../palette-index.md).

**Idea (owner, 2026-11-11, after G2).** G2 drew no layout and ignored its caption. Split the job: a layout model
draws the 32x32 layout of a 128 crop (the most common token of each 4x4 block) from the caption, and a detail model
draws the 128x128 tokens on that layout. Scripts: `scratchpad/g3_layout.py` (layout), `g2_index.py LAYOUT=1`
(detail), `g3_scene.py` (whole scenes by overlapping 128 tiles), `g3_sweep.py` (samplers), `lay_gate.py` (the gate).

**Correction (2026-11-11 05:25): the conditioning was misaligned in training.** `g2_index.crops` drew each crop from a
random member of the batch's rows, so crop k was not row k. Every caption (G2, g3a, g3b) and every retrieved reference
(G4) was paired with another image's crop, and the models learned to ignore them. "The caption is ignored" and the zero
caption gaps are that bug, not a finding. The texture results (DINO 1.000, blobs or speckle) do not depend on it. Fixed
in `crops`; g3a is retrained, G4 is open again.

**The gate: where is Iris's tell?** (`lay_gate.py`, CPU.) Iris's 32x32 layouts read DINO 0.742 against 0.635-0.708
for three sets of other reals' layouts; at full resolution Iris is 0.895 against 0.590-0.637. So Iris's tell is
mostly finer than 4x4 and its layouts are a near-floor source. The detail stage was trained first.

**Detail stage, g3b** (7.8M, 60 min, 20,923 steps at 5.5 steps/s):
* fed the layout as appended tokens it ignored it (CE 0.896, G2's level). Added pixel-aligned at the input, held-out
  masked CE is 0.645 at 30 min and 0.594 at 60, still falling;
* the caption gap is zero. With the layout given, the caption adds nothing the CE can use.

**Draws on the real's own layout, 128 crops, the real's palette** (`scratchpad/g3b/score.log`, `sweep.log`,
`sweep2.log`; reals: edge 0.181, isolated 0.026, run_px 4.72, Lrange 0.762, named-stats C2ST floor about 0.5-0.6):

| sampler | DINO | named | edge | isolated | run_px | Lrange |
|---|---|---|---|---|---|---|
| confidence order, 32 rounds | 0.998 | 0.949 | 0.070 | 0.002 | 11.9 | 0.798 |
| random order, T 1, 32 rounds | 1.000 | 0.881 | 0.270 | 0.089 | 3.2 | 0.949 |
| entropy order, T 1, 128 rounds | 1.000 | 0.885 | 0.178 | 0.049 | 4.6 | 0.947 |
| the same, tokens limited to the real's palette | 1.000 | 0.586 | 0.169 | 0.040 | 5.0 | 0.769 |
| the same + 32 Gibbs passes over 15% | 0.999 | 0.559 | 0.174 | 0.038 | 4.8 | 0.787 |
| the same, T 0.85 | 0.997 | 0.903 | 0.083 | 0.004 | 10.2 | 0.733 |

Iris on the same footing is DINO 0.895. CFG 1 against 3 and the palette source (`_cap`, `_val`) change nothing.

**What that says:**
* **The named statistics can be matched and DINO still reads 1.000.** With the palette's tokens given, 128
  entropy-ordered rounds put every texture statistic near the reals' and the stats classifier near its floor. The
  sheet (`scratchpad/g3b/sweep_sheet.png`) shows why: the large shapes follow the layout, and below it the model
  draws texture where the real has structure. Thin lines, faces, text and outlines are missing.
* **Temperature has a cliff.** T 1 is noise in complex regions, T 0.85 is already flat blobs. The marginals are
  broad because the model is unsure, so no sampler setting sits between.
* **Knowing the palette's tokens is worth a lot** (named 0.885 -> 0.586) and costs nothing.
* **The cause is in the network.** Its transformer runs at 1/4 resolution, which is the layout's resolution. All
  structure finer than the layout was left to seven 64-channel conv blocks.

**Whole scenes** (`g3s`, tiled, the bench's full-size reals, so SigLIP / R@1 / KID are valid): on Iris's layout with
the confidence sampler: pixel 0.750, SigLIP 0.992, R@1 0.656, DINO 0.999. Objects carry over from Iris's layout
(R@1 near Iris's own ~0.72); realism does not.

Scene rows so far (`scratchpad/g3s/bench.log`; pixel / SigLIP / R@1 / DINO): Iris tokenised and refilled 0.592 /
0.600 / 0.891 / 0.880; detail on the real's layout, confidence 0.795 / 0.985 / 0.680 / 0.994, random order 0.590 /
0.998 / 0.531 / 0.999.

**Layout stage, g3a** (15.1M transformer over the 32x32 layout, 30 min): **failed twice.** The first run had
misaligned captions (the correction above; `scratchpad/g3a_misaligned/`). Retrained aligned, held-out CE is 2.29 ->
1.87 -> 1.70 and the caption gap opens only to 0.004 (1.7005 with, 1.7044 without). Its draws at 32
confidence-ordered rounds, CFG 3, are flat fields (`scratchpad/g3a/sheet.png`). Two causes are left and untested:
a random 128 crop has little to do with a whole-scene caption, and the confidence order collapses to the mode as
it did for the detail stage. The next layout model sees whole scenes pooled to a fixed grid and is drawn in
entropy order. Until the detail stage passes, Iris's layouts are the source: near the floor, and they carry R@1.

**A crop bench is valid for DINO and the pixel critic only.** `bench.py`'s SigLIP, R@1 and KID read stored
whole-image vectors, so on `scratchpad/scene128c` they compare a crop with a scene.

**g3d** (`TRES=2 PRES=1`, 6.7M, 60 min on 64 crops at batch 96, 12,750 steps; at 128 crops the 4,096-token
transformer ran 1.9 steps/s in 11 GB): **no better.** Held-out CE 0.6425 at 30 min and 0.6033 at 60, against g3b's
0.645 and 0.594. The caption gap with aligned captions is 0.0005: given the layout, the caption adds nothing.
* Drawn at 128 in one pass it speckles badly (entropy order, 128 rounds, palette tokens: isolated 0.220, edge 0.397,
  named 0.925; Gibbs passes make it worse, 0.411). It never saw 4,096 tokens in training. `g2_index.tiled` draws
  in overlapping 64 tiles; `g3_tilecheck.py` compares the two.
* **The model is underfit** (`best.pt` on 64 bench reals, CPU). 75.2% of pixels equal their layout token. With 98%
  masked the model gets 77.5% right, so it adds almost nothing to copying the layout. With 10% masked it gets
  87.1%, and CE on the pixels that differ from the layout is 1.11 nats.

| masked | CE | accuracy | CE where pixel != layout |
|---|---|---|---|
| 0.98 | 0.778 | 0.775 | 2.40 |
| 0.7 | 0.501 | 0.832 | 1.52 |
| 0.3 | 0.394 | 0.862 | 1.19 |
| 0.1 | 0.363 | 0.871 | 1.11 |

**Tiles do not fix the sampler** (`g3_tilecheck.py`, g3d, 16 bench reals, 32 rounds, CPU). Drawing in tiles of
the training size cuts the speckle by two thirds and still misses on both sides:

| draw | order | edge | isolated | run px |
|---|---|---|---|---|
| reals | - | 0.136 | 0.014 | 6.2 |
| 64 tiles | entropy | 0.257 | 0.075 | 3.6 |
| 64 tiles | confidence | 0.071 | 0.001 | 13.1 |
| one 128 pass | entropy | 0.398 | 0.208 | 2.3 |
| one 128 pass | confidence | 0.071 | 0.003 | 12.8 |

**g3e** (the same, `D0=96 D=384 DEPTH=8`, 18.5M, batch 64, 2.5 steps/s): **stopped at its 30-minute eval.**
Held-out CE 0.6536 against g3d's 0.6425. It saw 2.2x fewer crops by then, so this does not say size never helps,
but it does not help per hour, and the sampler misses at any CE.

**What the three masked models say together.** A masked model commits many pixels a round, each drawn alone. The
confidence order keeps only likely picks and draws flat fields; any order that samples honestly draws speckle,
because neighbours committed in one round do not see each other. More rounds, Gibbs passes, temperature, tiles and
18.5M parameters did not move that. The next model draws one pixel at a time.

**G5** (`scratchpad/g5_ar.py`, out `scratchpad/g5/`): the detail stage as an autoregressive model in raster
order, 13.4M.
* the pixel stack: a 7x7 masked conv, then 12 masked 3x3 blocks at width 256, so a pixel reads 15 rows up and 15
  columns to each side;
* the layout: given whole, through six dilated convs at 1/4 resolution (56 px of reach), added in every block. The
  caption and the palette's tokens come in as one vector;
* fully convolutional: trained on 64 crops (batch 40, 2.8 steps/s, 7.6 GB), drawn at any size with no tiles;
* the draw: one forward a pixel on a 16x31 window; 128 images at 128 in 694 s.

**Result (2026-11-11): the texture is real, the objects are not.** Held-out CE a pixel 0.522 / 0.426 / 0.414 at
10 / 40 / 60 min; the caption gap is 0.0006. On the real's own layout and palette at temperature 1:

| | DINO | named C2ST | edge | isolated | run px |
|---|---|---|---|---|---|
| reals | - | - | 0.181 | 0.026 | 4.7 |
| g3b, best masked sampler | 1.000 | 0.559 | | | |
| G5, T 1.0 | 0.999 | **0.484** | 0.228 | 0.058 | 3.9 |
| G5, T 0.9 | 0.994 | 0.590 | 0.150 | 0.018 | 5.8 |

The named statistics cannot tell it from the reals at T 1, and the two temperatures bracket the reals' edge
density and isolated pixels with no cliff between them (the masked models fell from noise to blobs inside 0.85-1). The
sheet (`scratchpad/g5/sheet_t1.png`) shows why DINO
still can: outlines, flat fills and clean 1 px lines are there, and every object bigger than the window is
garbled, with horizontal streaks where a row ran on. A 30 px figure is 7 layout cells, and nothing sits between
that and a pixel that reads 15 px. Sequential drawing fixed flat-or-speckle; it did not give the model the
object. Next is the chain of 2x hops: [coarse to fine](coarse-to-fine.md).
