# Speed: training throughput and draw cost of the index model (2026-11-11)

Part of [the native palette-index model](../palette-index.md). **Apply these when a model leaves the gates for a
longer run, not before.** G2, G2p, G2s and G4 are compared at one hour each, so a faster variant would win on steps
seen, not on design.

**Where it stands** (G2, `scratchpad/g2_index.py train`, measured 2026-11-11 00:10):
* the rate: 5.5 steps/s at batch 32 of 128x128 crops, about 175 crops/s, about 20k steps and 630k crops an hour;
* the card: it swings between 76% and 100% busy at 160 W of its 200 W cap, using 5.8 of 12 GB, with the trainer at
  158% CPU. The card is mostly fed but waits on the CPU between steps.

**Measured since (2026-11-11), all with `synchronize` every 50 steps:**

| model | batch | steps/s | card memory |
|---|---|---|---|
| g3d, 6.7M, transformer at 1/2 resolution, 128 crops | 32 | 1.9 | 11 GB |
| g3d, the same on 64 crops | 96 | 3.5 | - |
| g3e, 18.5M, 64 crops | 64 | 2.5 | 10.5 GB |

The layout model (15.1M at 32x32) draws 128 layouts at 32 rounds in 12.3 s.

**Why:**
1. `torch.cuda.synchronize()` runs every step to count train time exactly. That stops the CPU from building batch
   n+1 while the card runs batch n, which is where the dips to 76% come from.
2. Crops and flips/turns run in numpy on the main thread (CLAUDE.md: never on the thread that waits on the GPU).
3. Most of the FLOPs are the full-resolution 64-channel convs at 128x128. They are bound by memory bandwidth, so
   the tensor cores sit mostly idle.

**The angles, in order of payoff per hour of work** (estimates until measured):

| change | expected | cost |
|---|---|---|
| synchronize every ~50 steps (time train time across them); build batches in a thread (`util.tmap`) | 1.2-1.4x | minutes |
| batch 64 (memory allows) | a few % more card use; retune the LR | minutes |
| `torch.compile`, `channels_last`, `AdamW(fused=True)` | ~1.5x | half an hour + compile time |
| CUDA graphs for the draw loop (fixed shapes: 32 rounds x 2 passes) | draw speed, not training | an hour |
| fewer draw rounds, if 8 holds against 32 on the bench | 4x the draw | free: the gates already draw both |

**Ruled out (owner, 2026-11-11): folding 2x2 pixels into one input** so the heavy layers run at half resolution.
It would be about 2x, but the model has to see and set single pixels: 1 px outlines, isolated highlights, dither.
This line of work exists to get exactly those right, and a model that sees pixels only in groups risks losing them.
Speed comes from the rows above instead.

**Draw cost against Iris:**
* Iris s25h, measured: 264 draws in 84 min, about 19 s a scene (3B, 25 steps with CFG, plus the finish).
* G2, estimated: about 40 GFLOP a forward at 128x128, so 32 rounds x 2 passes is about 2.5 TFLOP, or about 0.1 s
  per 128 image. At 512 that is about 1-2 s a scene.
* So roughly 10-20x faster at scene size and 100x+ at sprite size, before any of the speed rows above.

The draw is timed when G2 draws; replace the estimate with that number here.

## The 2026-11-22 speed pass: the link chain's trainers and deploy

Measured with py-spy beside sampled `nvidia-smi` on scratch copies of each run (`scratchpad/queue_speed2.sh`), and
on the deploy chain (`probes/palette/speed_read.py`, `probes/palette/speed_trunk.py`).

| model | card busy in training | where the time goes |
|---|---|---|
| A (`link_ladder.py`, `chain_soft.py`) | 92-93% | the trunk on the card |
| B (`b_region.py`) | 90% | the trunk on the card; labels on the CPU overlap it |
| scene prior, colour net | 74% | the CPU batch: the 1024-code lookup and captions |

- **A and B are GPU-bound, so CPU fixes buy at most 7-10%.** Labels warm-started from the last call
  (`probes/palette/fast.py`) are exact (`torch.equal` over the full 512-step draw) but take the draw from 51.2 s to
  50.7 s and leave training unchanged.
- **A's forward is 103 ms for 64 windows at any batch size.** Its matmuls and flash attention run near peak
  (34 ms and 15 ms). Elementwise ops and LayerNorm on the fp32 residual stream take 37 ms. The dilated convs take
  only 10 ms. Neither channels_last nor `cudnn.benchmark` changes it (102-103 ms).
- **The exact lever left is fusing the elementwise ops, which torch.compile does but not bitwise.** Compiling the
  trunk blocks gives 1.12× and flips 0.2% of link decisions.
- **The scene prior's code lookup on the card is exact** (0 of 3.3M slots differ, 0.9 ms against 9.8 ms a batch).
  With a prefetch thread it gives about 1.25× to the scene prior and colour net.
