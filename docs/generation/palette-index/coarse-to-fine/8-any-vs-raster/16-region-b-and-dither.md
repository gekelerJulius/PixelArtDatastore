# Region fill as part of B, and how B should handle dither (2026-11-20)

Follows [part 15](15-a-to-840-draw-order-and-the-oracle.md).

## Region fill is B's definition, not a correction

`draw_c` (`probes/palette/links_diag.py`) commits a colour to a pixel's whole joined region and forbids a cut
neighbour's colour. On the real links there are no contradictions, so there it does nothing but fill regions: the
oracle's 7.1 DINO FD is B with region fill, and 27.6 is B colouring pixel by pixel. A join means one colour, so the
owner decided (2026-11-20) that fill becomes part of B: B is trained and sampled region by region. Only the flooding
of colour through A's wrong joins is a symptom, and A's region features address it (part 15). The general rule: give
every stage any input that can plausibly help, as long as it is not cheating and exists at deploy draw time.

## Dither in the link graph (`probes/palette/dither_probe.py`)

Stage A's four link kinds include the diagonals, so a two-colour checker is two interlocking regions, each filled
with one colour. On the 256 bench windows' real links, right and down links alone give 269 regions a window, 148 of
them single pixels; with the diagonals it is 149 and 59.5. So the diagonals absorb 60% of the lone pixels, and 40% of
the regions are still single pixels (2.2% of the pixels).

`dither_probe.py` reads, per image, the 8-connected same-colour regions and their dots (regions of at most 4 px):

| image set | regions | dots enclosed by one host | coherent dots | stray dots | dither tiles | Bayer share |
|---|---|---|---|---|---|---|
| real | 149.0 | 0.192 | 0.882 | 0.443 | 0.038 | 0.036 |
| B fill on real links (oracle) | 143.8 | 0.205 | 0.565 (AUC 0.64) | 0.677 (AUC 0.80) | 0.031 | 0.033 |
| B pixelwise on real links, 64 steps | 322.1 | 0.058 | 0.659 | | 0.007 | 0.024 |
| A720 + B fill, seed 100 | 141.7 | 0.283 | 0.548 | | 0.027 | 0.021 |
| fork 60 min + B fill | 142.7 | 0.189 | 0.563 (AUC 0.63) | 0.729 (AUC 0.85) | 0.022 | 0.004 |

- *coherent*: the share of enclosed dots whose colour is the most common dot colour of their host (hosts with 2+ dots).
- *stray*: the share of dots whose colour appears nowhere within 2 px outside the dot.
- *dither tiles*: 4x4 tiles of exactly two alternating colours. *Bayer share*: of those, the share that a 4x4 Bayer
  threshold at some phase and polarity reproduces exactly.
- AUCs are real against draw, per image; 0.5 is no tell, and below 0.5 the draws read lower.

**What it says:**
- **The dots are B's tell, even on perfect links.** B's small regions take a colour from nowhere nearby 68% of the
  time against 44% real (AUC 0.80), and dots inside one host disagree (0.56 against 0.88). This is the speckle on the
  sheets. A's links do not cause it: the oracle has the real ones.
- **Fixed patterns cover little.** Only 3.6% of real dither tiles are an exact Bayer pattern. Real dither is drawn by
  hand.
- **Dither area is a weak tell** (AUC 0.47-0.54): the draws hold a bit less of it (0.022-0.031 against 0.038).

## Options for dither, ranked by expected quality

1. **B colours dots last.** `draw_c` commits pixels in random order, so a dot is often coloured before anything
   around it. Committing by region size, largest first, gives each dot its surroundings. It costs no training and no
   draw time. Test: `probes/palette/b_order_probe.py` (`BORDER=size`) on the real links, seeds 0 and 100, against
   random order. The chain is `scratchpad/cpu_an/oracle/order.sh`.
2. **Region-native B sees its regions.** Region size, extent and the host of each dot as inputs, as A's region
   features do. B could then learn that dots in one host share a colour. This goes into the B fine-tune.
3. **A two-colour region.** A third link value, *alternate* (different colour, same region): a region becomes the
   pixels joined by joins or alternates, it gets a colour pair, and each pixel's colour follows the parity of the
   alternates on a path to it. It covers any two-colour pattern, including irregular dither and density gradients,
   and makes dot coherence exact. But only 19% of real dots are enclosed by one host, A's links become three-valued,
   and 2 may give most of the gain.
4. **A pattern codebook** (region + pattern id + phase + two colours). Lossy: 96% of real dither tiles fit no
   standard pattern. Dropped.

## Region-native B (options 1 and 2, owner-approved; `probes/palette/b_region.py`)

- **What changes:**
  - B colours regions: the components of all four link kinds.
  - It pools its pixel features over a region and draws one colour per region.
  - A known touching region's colour is never offered, which is exact on real links.
  - Training hides a share of regions, not pixels, and its CE gives one term per region, so a dot weighs as much as a
    sky.
- **New inputs, all known at draw time:**
  - per pixel: the diagonal links; region size, extent and a random id; the host's id and known colour;
  - per candidate colour: whether it is known within 2, 4 or 8 px of the region; its density within 4 px; how often
    the host's known dots use it; how common it is in the window.
- **The run:** warm from `stageB_30.pt` with the new inputs at zero, on real links, RP=2, 16 steps. The commit order is
  `BORDER`, set from the order test. It runs on the card while the fork is paused at 120 minutes
  (`scratchpad/handoff_breg.sh`, `scratchpad/queue_breg.sh`). Each eval also prints the dot statistics.
- **Expected:**
  - DINO FD under the 7.1 oracle;
  - stray AUC from 0.80 toward 0.6;
  - coherent dots from 0.56 toward 0.8.
- **Next:**
  - If it does better, read A+B with region B on the fork's links, then the partial-redraw pairing.
  - If the dot statistics do not move, the two-colour region (option 3) is next.

## Results

| B on real links, fill | seed | DINO FD | CLIP FD | struct AUC | coherent | stray |
|---|---|---|---|---|---|---|
| random order | 0 (CPU) | 7.146 | 2.546 | 0.590 | 0.565 | 0.677 (AUC 0.80) |
| size order | 0 | 7.805 | 3.094 | 0.669 | 0.668 | 0.538 (AUC 0.64) |
| size order | 100 | 8.323 | 3.172 | 0.673 | 0.679 | 0.537 (AUC 0.64) |
| random order | 100 | 7.409 | 2.639 | 0.597 | 0.662 | 0.579 (AUC 0.69) |

The size-order rows and random seed 100 ran on the card (`scratchpad/queue_breg.sh`); random seed 0 is the CPU oracle.
On the one seed where both ran on the card (100), size order costs 0.9 DINO FD, 0.5 CLIP FD and 0.08 struct AUC, and
buys only a little on the dots (stray 0.54 against 0.58). The seed-0 random dots row is far from seed 100's (0.565
against 0.662 coherent), so the dot statistics vary a lot between draws, and the large dot gain against seed 0 is
mostly that variation. Committing the big regions first with no context hurts the whole image more than dots-last
helps the dots. **Option 1 as a pure order is rejected.** Region B trains with random order (`BORDER auto -> rand`).
A random order that holds back only the dots (≤4 px) is still open.

### Region-native B, first eval (30 train-min, step 7752)

| run | DINO FD | CLIP FD | struct AUC | DINO probe | coherent (AUC) | stray (AUC) |
|---|---|---|---|---|---|---|
| region B on real links, plan | 3.869 | 1.395 | 0.521 | 0.736 | 0.779 (0.44) | 0.526 (0.63) |
| region B on real links, no plan | 7.644 | 3.260 | 0.598 | 0.900 | 0.789 (0.44) | 0.539 (0.65) |
| fork A 117 min + pixel B fill | 13.241 | 4.698 | 0.614 | 0.993 | | |
| fork A 117 min + region B, seed 0 | 12.065 | 3.680 | 0.613 | 0.982 | 0.800 (0.47) | 0.582 (0.71) |
| fork A 117 min + region B, seed 100 | 11.697 | 3.580 | 0.609 | 0.983 | 0.801 (0.46) | 0.559 (0.68) |

On real links region B is near the 3.55 floor and the speckle is gone; dot coherence is no longer a tell. On A's links
it is the best A+B yet (11.7-12.1 against A's best 12.875 with pixel B), but about 8 of the 8.5 FD points left are in
A's links: long stripy regions and single wrong-colour areas. (The "share 0.73 against 0.68" this line first quoted
compared the drawn right and down links with all four real kinds; like for like, A's share is right, see part 17.)
Run by `probes/palette/ab_region.py` (`scratchpad/queue_abreg.sh`).
Next: the fork trains on, its evals coloured by region B (`scratchpad/queue_rf2.sh`).

### Which critics see B's colour errors (`probes/palette/colour_blind_probe.py`, 2026-11-21)

Region B only assigns colours, and DINOv3 trained with colour-jitter and greyscale augmentation, so DINO FD may be the
wrong yardstick for B. The probe recolours the 256 real bench windows (every region keeps its shape) and reads each
critic against the same reals; the scale is the chain dump `draws_60693_scene_coldPc8e240_s0.pkl`. The pairs share
layouts, so a recolour's FD is biased low (an unchanged copy reads 0), and the probe's DINO FD is CLS + mean patch in 32
PCs, not the evals' `gen_metrics.Suite` construction (the chain reads 15.5 here against 7.5 there): read each critic's
move as a share of its own chain reading.

| recolouring | DINO FD | CLIP FD | DINO probe | CLIP probe | stat_gap | worst stats |
|---|---|---|---|---|---|---|
| chain draws (scale) | 15.54 | 3.59 | 0.971 | 0.927 | 0.46 | Lrange −0.46, run_px +0.44, colours −0.40 |
| light jitter (hue ±18°, sat ±30%, value ±15%) | 0.04 | 0.09 | 0.043 | 0.175 | 0.16 | Lrange −0.16 |
| hue turned 60-300° | 2.76 | 2.73 | 0.762 | 0.906 | 0.14 | chroma +0.14 |
| another window's palette, by luminance rank | 4.76 | 2.34 | 0.741 | 0.872 | 0.49 | colours −0.49, soft −0.28 |
| colours swapped between regions | 9.05 | 3.60 | 0.918 | 0.931 | 0.27 | dither −0.27, soft −0.27 |
| greyscale | 2.91 | 8.37 | 0.984 | 1.000 | 1.99 | chroma −1.99 |

- **DINO FD barely sees hue.** A wrong hue costs it 18% of the chain's reading, and greyscale 19%. CLIP FD moves 76%
  and 233%. These are DINO's training augmentations, so the owner's doubt holds for hue.
- **DINO sees colours on the wrong regions.** Swapping colours between regions breaks the value contrast between
  neighbours, and that costs DINO 58% and CLIP 100%. So DINO guards B's worst error, a right palette on the wrong
  regions.
- **The stats miss hue.** stat_gap reads 0.14 on a turned hue, under the light jitter's 0.16. A hue error needs CLIP FD
  or a hue-histogram stat.
- The linear probes split the same way. The DINO probe reads 0.76 on a turned hue and the CLIP probe 0.91, but even the
  DINO probe catches greyscale (0.984): the cue survives in the features and FD's 32 PCs discard it.

So B's yardstick is CLIP FD, the colour stats and held per-region colour accuracy, with DINO as the guard for
regions coloured against their neighbours, as the owner set.

## Region B's checkpoints on the colour critics (`probes/palette/b_colour_read.py`, 2026-11-21)

Every B checkpoint on the CPU, on the 256 bench windows' real links (plan arm). INIT is step 0, the pixel B warm
start; 7752, 15394, 30789 and 38735 are the saves at 30, 60, 120 and 152 train-min; 46740, 61274, 76585, 91873,
107168, 122438, 137851 and 153276 the evals at 183,
240, 300, 360, 420, 480, 540 and 600. *Starred columns are read by B's own eval on the card,
one draw (`b_region._bench_hook`'s `colour:` line, owner 2026-11-21), which replaces these CPU reads. Two numbers in a
cell are seeds 0 / 100. The dumps are the older models for scale. *REAL tokens* puts the real windows through the same
crop, tokens and fill: every number reads 0, so the encoding loses nothing and every gap below is the model's.

| | INIT | 7752 | 15394 | 30789* | 38735* | 46740* | 61274* | 76585* | 91873* | 107168* | 122438* | 137851* | 153276* | real vs real | pixel B, real links | old chain dump |
|---|---|---|---|---|---|---|---|---|---|---|---| --- |---|---|---|---|
| held CE at 10/50/90% hidden | 1.613 / 2.083 / 2.644 | 1.069 / 1.505 / 2.258 | 1.040 / 1.464 / 2.219 | 1.121 / 1.462 / 2.152 | 1.111 / 1.449 / 2.140 | 1.102 / 1.439 / 2.130 | 1.087 / 1.426 / 2.116 | 1.079 / 1.413 / 2.106 | 1.067 / 1.406 / 2.097 | 1.067 / 1.400 / 2.088 | 1.063 / 1.389 / 2.080 | 1.053 / 1.383 / 2.074 | 1.047 / 1.379 / 2.067 | | | |
| held accuracy at 10/50/90% | 0.482 / 0.357 / 0.222 | 0.648 / 0.519 / 0.312 | 0.655 / 0.529 / 0.321 | | | | | | | |  | | | | | |
| CLIP FD32 | 2.82 / 2.73 | 1.362 / 1.263 | 1.278 / 1.183 | 1.167 | 1.107 | 1.064 | 1.064 | 1.031 | 0.996 | 0.986 | 0.892 | 0.928 | 0.908 | 1.21 | 2.546 | 3.586 |
| colour critic AUC | 0.712 / 0.669 | 0.644 / 0.637 | 0.643 / 0.633 | 0.616 | 0.616 | 0.610 | 0.616 | 0.611 | 0.636 | 0.616 | 0.615 | 0.613 | 0.617 | 0.564 | 0.699 | 0.741 |
| CLIP probe AUC | 0.90 / 0.88 | 0.728 / 0.699 | 0.723 / 0.674 | 0.672 | 0.662 | 0.658 | 0.653 | 0.628 | 0.642 | 0.615 | 0.615 | 0.600 | 0.609 | | 0.859 | 0.927 |
| Lrange gap | −0.221 | −0.09 | −0.052 / −0.067 | −0.099 | −0.087 | −0.099 | −0.087 | −0.099 | −0.045 | −0.061 | −0.052 | −0.052 | −0.055 | 0 | −0.045 | −0.462 |
| colour-count gap | −0.145 | −0.145 | −0.070 / −0.108 | −0.145 | −0.145 | −0.145 | −0.145 | −0.145 | −0.070 | −0.108 | −0.070 | −0.108 | −0.070 | 0 | −0.108 | −0.398 |
| DINO FD32 (guard) | 8.26 / 8.21 | 3.69 / 3.88 | 3.62 / 3.41 | 3.216 | 2.995 | 2.990 | 2.924 | 2.779 | 2.781 | 2.805 | 2.712 | 2.671 | 2.613 | 3.55 | 7.146 | 7.462 |

- **30 minutes moved everything**, so B was stopped while it still learned.
- **CLIP and DINO FD sit below the real-vs-real column, and that is no floor.** Real vs real compares two different
  sets of scenes (part 9, n = 256: DINO 3.55 to 4.01). The plan arm redraws the bench's own scenes on their real links
  and plan codes, so its floor is near 0, and a read under 3.55 means the draws sit closer to their own scenes than
  other real scenes do. FD still steers B in the plan arm; the 3.55 floor holds only for new scenes (the noplan arm,
  the chain). B's eval now prints the retrieval rank of the own scene, which reads this directly.
- **The colour critic, the CLIP probe, held CE and Lrange still have headroom**, so B trains on to a stall judged on
  them.
- **The colour-count gap is B's, not the encoding's.** It reads the same at step 0 and 7752 because the stat is the
  log of an integer count and its median is quantised. At the median B leaves about one of the window's colours
  unused. That fits drawing one colour per region with nothing that asks for every colour to appear. Training on
  will show whether the gap moves; if it does not, the lever goes into B's training, not a fix at draw time.
- **60 and 120 minutes (2026-11-21):** held CE at 50% and 90% hidden, CLIP FD and the probes kept falling, and the
  colour critic reached 0.616 at 120 min, 0.05 above real vs real. The Lrange and colour-count gaps did not close
  (one draw at 120 min, seed noise about 0.03), so they are the gaps left to watch.
- **183 and 240 minutes:** held CE kept falling (1.4258 at 50% hidden), and DINO and CLIP FD with it; the colour critic
  holds at 0.61 to 0.62. The share of scenes that use fewer colours than their palette fell from 0.56 (180 min) to 0.44,
  and no scene uses more, so the coverage input (`COVER=1`, `scratchpad/queue_bcover.sh`) waits for B's stall. The
  pixel critic, fixed at 240 min, reads 0.553 [0.503, 0.604] on real links. Dither (−0.34 IQR, paired) and edges
  (+0.17) are the gaps that did not move.
- **300 minutes:** held CE 1.4134 at 50% hidden, CLIP probe 0.628 and DINO FD 2.779 are new bests; the colour critic
  (0.611), Lrange (−0.099) and the colour count did not move, nor did dither (−0.32) or edges (+0.16). Pixel critic
  0.567 [0.519, 0.613], inside the 240-min interval. B trains on; the sheet reads clean.
- **360 minutes:** held CE 1.4060 at 50% hidden and CLIP FD 0.996 are new bests, and Lrange (−0.045) and the colour
  count (−0.070) moved for the first time; the colour critic (0.636) and the CLIP probe (0.642) rose, within the
  one-draw
  noise these reads show. Pixel critic 0.560 [0.511, 0.606]. Dither (−0.41) and edges (+0.17) still did not move. B
  trains on; the sheet reads clean.
- **420 minutes:** held CE 1.3997 at 50% hidden, CLIP FD 0.986 and the CLIP probe 0.615 are new bests; the colour
  critic is back to 0.616. Pixel critic 0.552 [0.507, 0.600]. B trains on; the sheet reads clean.
- **Correction to 360:** the Lrange and colour-count rows are one draw's unpaired gaps, which jump by 0.04 between
  evals. The paired gaps (each draw against its own scene) are steadier: the colour count closed slowly, −0.066,
  −0.058, −0.054, −0.048 and −0.048 from 183 to 420 min (±0.010), while Lrange held at about −0.03 (±0.02). So the
  count moves with training and Lrange does not. Dither (−0.41) and edges (+0.17) still do not move.

- **480 minutes:** held CE 1.0634 / 1.3893 / 2.0797, CLIP FD 0.892 and DINO FD 2.712 are new bests; the colour critic
  (0.615) and the CLIP probe (0.615) hold. Paired gaps: colour count −0.045 ± 0.009, Lrange −0.025 ± 0.020, dither
  −0.38, edges +0.16, so dither and edges still do not move. Pixel critic 0.552 [0.501, 0.601]. B trains on; the sheet
  reads clean.
- **540 minutes:** held CE 1.0530 / 1.3827 / 2.0736, the CLIP probe 0.600 and DINO FD 2.671 are new bests; the colour
  critic holds (0.613). Paired gaps: colour count −0.047 ± 0.010, Lrange −0.025 ± 0.019, and dither (−0.31 ± 0.12) and
  edges (+0.15 ± 0.05) at their smallest yet, inside the noise of earlier evals. Pixel critic 0.533 [0.483, 0.581],
  which now holds 0.5. B trains on; the sheet reads clean.

- **600 minutes:** held CE 1.0474 / 1.3788 / 2.0668 and DINO FD 2.613 are new bests, so B trains on, but held CE
  fell 0.004 in the hour, its smallest step yet, and the colour critic (0.617), CLIP probe (0.609) and paired gaps
  (colour count −0.047, Lrange −0.026, dither −0.31, edges +0.16) have not moved since 420 min. Pixel critic 0.569
  [0.520, 0.621]. B pauses 40 minutes for the schedule read (part 19) and resumes from its save; the sheet reads clean.
