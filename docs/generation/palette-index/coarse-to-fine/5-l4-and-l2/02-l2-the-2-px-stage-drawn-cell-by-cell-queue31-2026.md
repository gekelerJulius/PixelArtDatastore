# L2: the 2 px stage drawn cell by cell (queue31, 2026-11-14)

previous: [Step back after G10t (2026-11-14): one failure seen nine
times](01-step-back-after-g10t-2026-11-14-one-failure-seen-n.md) · part 2 of [Coarse to fine, part 5: Step back, then L4
and L2 (2026-11-14)](../5-l4-and-l2.md) · next: [Step back while L4 REPA trains (2026-11-14): one model, data, speed,
metrics, code](03-step-back-while-l4-repa-trains-2026-11-14-one-mode.md)

The ceiling check above puts named and struct in G10l: from a real 4 px map, G10l + G9 score 0.764 / 0.874, while
G9 alone from a real 2 px map scores named 0.53 and FD32 1.6 (evaluation.md's first readings). So L2 replaces
G10l with L4's recipe one level down (`scratchpad/l2_ar.py`). It is the same decoder (L4's block, now shared through
`block_cls`), 384 wide and 12 deep, with:
- **A token per 2 px cell.** The token is a pair: `a`, the commonest slot, then `b`, the second slot or U, drawn given
  `a`. That
  is G9's own `two`, which is what G9 reads.
- **Only the 64 x 64 cells G9 reads.** These are the bench's centre, or a random crop of the window in training. The
  crop's place is added to the geo input.
- **The 4 px parent seen ahead of the raster front.** A 5x5 conv runs over the whole window's 4 px map, and each cell
  gathers its parent's feature from it. So the layout below and to the right is known, as it is to G10l.
- **CE on both heads**, the same optimiser and EMA as L4, the 10% caption drop, and checkpoints on the 30-min clock.

L4 stops at its 14,200+ save (copied to `scratchpad/l4/eval8.pt`; it resumes from `last.pt`). Every L2 eval scores two
layouts:
- `real4`, the bench reals' own 4 px maps. This is the stage's own score, against G10l's 18.9 / 0.764 / 0.874.
- `l4`, eval8's draws at cfg 3. This is the whole chain from the caption, against L4 + G10l's 34.0 / 0.711 / 0.894.

`real2` (EVAL0) scores the bench's own 2 px cells through G9 alone, which is the ceiling.

**Expected.**
- `real2` near 1.6 / 0.53.
- `real4` worse than G10l at the 10-minute eval. Below it on named and struct within a few hours (named ~0.6, FD32
  ~10-14), because an AR model drawing 4096 cells has the decisions G10l takes all at once made in order.
- `l4` follows `real4`, with L4's layout gap on top.

**Next.**
- *L2 beats G10l on `real4`:* the chain is AR at both levels. Alternate the card between L4 and L2 by which one's gap is
  larger: FD32 points over the floor on `real4`, against the extra on `l4`.
- *L2 ties G10l:* the gap is in G9 or in what a pair can say. Read which named stat leads in the `real2` row and
  in `real4`.
- *L2 is worse and its CE is flat:* the parent feature is too weak. Give each cell cross-attention to the 4 px map
  around it.

**L2 evals 1-2** (EMA 0.9995, so eval 1's EMA is still near its init and only the raw row reads; L4 stopped at step
16,400 with EMA held-out CE 0.5845, FD32 37.4, named 0.758, struct 0.902):

| eval | step | held-out CE (a) | layout | FD32 | named | struct | worst stat |
|---|---|---|---|---|---|---|---|
| ceiling: real 2 px cells, G9 only | | | | 1.5 | 0.558 | 0.414 | soft |
| 1 raw | 700 | 1.615 (0.649) | real4 / l4 | 44.6 / 50.5 | 0.798 / 0.779 | 0.931 / 0.932 | edge |
| 2 raw | 2,800 | 1.266 (0.519) | real4 / l4 | 38.5 / 42.8 | 0.910 / 0.905 | 0.956 / 0.944 | edge |
| 2 EMA | 2,800 | 1.524 (0.624) | real4 / l4 | 39.9 / 45.0 | 0.873 / 0.869 | 0.957 / 0.947 | isolated |
| 3 raw | 4,900 | 1.159 (0.472) | real4 / l4 | 35.1 / 42.0 | 0.860 / 0.898 | 0.909 / 0.936 | isolated |
| 3 EMA | 4,900 | 1.215 (0.498) | real4 / l4 | 35.05 / 42.45 | 0.807 / 0.809 | 0.911 / 0.900 | isolated |
| 4 raw | ~7,000 | 1.049 (0.415) | real4 / l4 | 33.2 / 40.1 | 0.862 / 0.859 | 0.900 / 0.896 | isolated / edge |
| 4 EMA | ~7,000 | 1.118 (0.454) | real4 | 34.3 | 0.777 | 0.898 | edge |
| 5 EMA, T 0.85 | 7,000 (resumed from 4,900) | 1.095 (0.443) | real4 / l4 | 24.4 / 37.8 | 0.594 / 0.610 | 0.587 / 0.614 | run_px |

Eval 4: every EMA number is still moving the right way, and isolated has dropped from the worst statistic to edge.
Shuffled-caption CE is within 0.002 of the true caption's, so the caption carries almost nothing at this stage (the
4 px map and palette already say it). queue32 meant to pause L2 at eval 4's save but counted saves wrong (it missed
step 700's) and stopped it mid-eval, so L2 resumes from step 4,900 and ~30 min of train time is lost; the sweep reads
step 4,900's EMA, whose cfg 1 T 1 baseline is eval 3. The pause is for a sampler sweep (cfg 1 T 0.9/0.8,
cfg 2, cfg 3) and a timing of local/global FlexAttention at 4/2/1 px (`scratchpad/flex_bench.py`), then resumed with
the loss-only raw eval. The bench asks whether one AR model can draw the whole 256 px window at 1 px, replacing L2 + G9:
expected ~7 s/window at 2 px and ~30 s at 1 px with local attention, which fits the one-minute budget; full attention
at 1 px should not.

The ceiling settles where the gap is. With the right 2 px cells, G9 lands at the floor or under it on every metric.
So everything from G10l's 18.9 down to 1.5 belongs to the 2 px stage. At 40 minutes, L2 is still far from G10l, and
its excess is speckle (isolated, edge). L4 showed the same thing in its first hour. If isolated still leads after two
more evals, the next step is a temperature and guidance sweep at a save point.

**L2 sampler sweep** (step 4,900 EMA, real 4 px layouts, `scratchpad/l2_temp.py`; the cfg 1 T 1 row is eval 3; mixed =
share of 2 px cells with two colours, lone = isolated-cell share; reals: mixed 0.408, lone 0.061):

| cfg | T | mixed | lone | FD32 | named | struct | stat_gap | worst stat |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.0 | | | 35.05 | 0.807 | 0.911 | 1.05 | isolated |
| 1 | 0.9 | 0.454 | 0.081 | 30.9 | 0.669 | 0.752 | 0.27 | hf |
| 1 | 0.8 | 0.374 | 0.043 | 26.5 | 0.729 | 0.633 | 0.83 | run_px |
| 2 | 1.0 | 0.628 | 0.173 | 36.0 | 0.824 | 0.928 | 1.55 | isolated |
| 3 | 1.0 | 0.694 | 0.189 | 35.6 | 0.873 | 0.944 | 2.10 | isolated |
| G10l (for scale) | | | | 18.9 | 0.764 | 0.874 | | |

Temperature was most of L2's gap. At T 1 the sampler's own speckle compounds cell after cell (an AR model's tail mass
lands in every one of 4,096 draws); T 0.9 is still over the reals' mixed and lone shares, T 0.8 is under them (runs
too long), and the reals sit between. At 0.8 struct is 0.633 - far under G10l's 0.874, and the first stage in this
line to beat it - and FD32 26.5. Guidance goes the wrong way: cfg 2 trebles the isolated cells. L2 resumed (queue33)
with its evals drawn at T 0.85. Next: if FD32 stays above G10l's 18.9 while struct and named lead, the gap is DINO's
texture read - try a per-step temperature matched to the reals' mixed share, or top-p, before anything structural.

**Hybrid-attention timing** (`scratchpad/flex_bench.py`: L4's block size, D 384, depth 12, H 6, train step with
activation checkpointing, FlexAttention; local = causal 2D neighbourhood radius 8, hybrid = local with full causal
attention every 4th layer):

| tokens | hybrid | all full |
|---|---|---|
| 4,096 (4 px window, L4/L2 today) | 30 ms/sample, 2.6 GB | 38 ms/sample |
| 16,384 (2 px window) | 210 ms/sample, 2.6 GB | 387 ms/sample |
| 65,536 (1 px window) | 1,521 ms/sample, 2.6 GB (local only: 827 ms) | not run |

Local only at 16k: 128 ms/sample. With the compiled mask, 1 px fits in 2.6 GB.

Memory is not the limit: checkpointing plus fused attention hold 2.6 GB at every length. Compute is: the hybrid's
three full layers already dominate at 16k (7x the 4k cost for 4x the tokens), and at 65k they would be ~16x again,
so a 1 px model cannot keep global self-attention over pixels. Its long range has to come from somewhere cheaper -
cross-attention to the 4 px layout (4,096 tokens, fixed), or SSM layers - with only local self-attention over the
pixels. That is the design for the next step; the 65k run gives the local-only cost.

**Eval 5 (T 0.85).** On real 4 px maps L2 is at FD32 24.4, named 0.594, struct 0.587, cooc_tv 0.113 (floor 7.9 /
0.45 / ~0.5 / 0.165): struct and named are near the floor, cooc under it. On L4's layouts the whole chain is 37.8 /
0.610 / 0.614 / 0.214, against L4 + G10l's 34.0 / 0.711 / 0.894: structure and the named critic are far better, and
FD32 and cooc_tv are now L4's gap (L2 on real maps has 24.4 and 0.113). The worst statistic is run_px (runs too long),
so 0.85 may be a little cold for these weights; the best temperature should rise as training goes on.

**What eval 5 looks like** (`scratchpad/l2_show.py`, sheet `scratchpad/l2/sheet5.png`, 8 bench windows: real | L2 T 0.85
on the real map | L2 T 1 | L4 map + L2 T 0.85):
- On real maps L2 keeps the composition and the colour regions, and nothing else at 1 px: thin lines and outlines break
  up (the sunset's power lines, the pigeon's eye, the chair's ornament, the knight's armour), flat shading turns into
  dither-like texture (the face), and horizontal streaks and dashed runs run along rows - a raster-order artefact, each
  row drifting from the one above.
- T 1 is visibly noisier than T 0.85 - the sweep's speckle, by eye.
- The whole chain from the caption is not a picture: blobs of the palette's colours with no object, plus a few stripe
  textures. L4's layouts are where it fails.
- So the suite is blind here. struct 0.614 and named 0.610 on the whole chain read as near the floor, and no person
  would take these for art; only FD32 (37.8) sees it. The critics measure local statistics, not whether there is an
  object. Before trusting struct and named as the stop signal, the suite needs a trained critic on DINO/SigLIP
  features of whole windows.

**1 px cost.** Local-only attention at 1 px is 0.83 s a window a train step, 27x L4's 4 px window and 6.5x a 2 px
window; hybrid is 1.5 s. At L2's batch of 16 that is ~4.5 steps a minute against L2's 70, so a 1 px model sees 15x
fewer windows an hour. It is affordable for drawing, but as a trainer it is the slow end; the case for it is the
thin-line and row-streak failures above, and it should be built only once L4's layouts carry objects, which is the
larger gap.

### L4's sampler through the new chain (queue35, 2026-11-14)

L4 step 16,400 EMA drawing the layout, L2 step 7,250 at T 0.85 on it, G9's hop; 128 bench windows each
(`scratchpad/l4_chain.py`, sheet `scratchpad/l2/l4sheet.png`).

| L4 setting | stat_gap | named | cooc_tv | FD32 | struct | cap_r1 |
|---|---|---|---|---|---|---|
| cfg 3, T 1 | **0.31** | **0.632** | **0.221** | 35.6 | **0.650** | 0.023 |
| cfg 3, T 0.9 | 3.16 | 0.827 | 0.309 | **34.2** | 0.869 | 0.031 |
| cfg 3, T 0.8 | 7.68 | 0.901 | 0.373 | 51.1 | 0.937 | 0.016 |
| cfg 1, T 0.9 | 4.98 | 0.873 | 0.336 | 39.7 | 0.922 | 0.016 |
| cfg 1, T 0.8 | 23.8 | 0.949 | 0.413 | 71.0 | 0.956 | 0.000 |

Opposite to L2: cooling L4 is worse on every number but FD32's 1.4 at T 0.9. The sheet shows why: a cooler L4
collapses to one or two flat fields filling the window (the sunset goes all black, the forest all green), which is the
top-probability layout of an under-trained AR model - "repeat the last block". At T 1, cfg 3 the layouts keep the
caption's colour regions but no objects: the knight is a scatter of armour-coloured fragments. cap_r1 0.023 against
the reals' ceiling: the layout barely follows its caption. The chain's evals use cfg 3, T 1.

Next (queue36): L4 resumed long with REPA - DINOv3-B patch features and the scene's stored SigLIP2 vector on block 4,
targets real only - judged by CLIP B/32 FD (clip_fd32), which neither loss reads; EVAL0 gives the pre-REPA baseline.
Expect the caption share of held-out CE (1.4% now) and cap_r1 to rise before FD does. If after ~6 h neither the
caption share nor clip_fd32 has moved, REPA on a resumed trunk is not enough and the next lever is L4's capacity and
caption pressure (3-4x width, higher cond-drop guidance at train time); if clip_fd32 falls while dino_fd32 falls much
faster, the alignment is fitting the judge's family and the CLIP number is the one to trust.
