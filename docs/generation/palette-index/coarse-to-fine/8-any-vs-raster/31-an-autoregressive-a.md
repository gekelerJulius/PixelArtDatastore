# An autoregressive A over per-pixel link tokens (option 6)

previous: [Best-of-k on partial redraws, the turn gap, and B's rare colours](30-best-of-k-and-b-s-colours.md) ·
[index](../8-any-vs-raster.md)

Started 2026-11-28, after ddo_a3 closed option 4 and with it every cheap option for A in part 29. This is the first of
the architecture changes (5-7) and the owner's heads-up is in the report that announced it.

## Why option 6 first

- **The masked A's error is in its draw, not its conditionals** (learning 60): every one-step test reads it near
  real, and the gap shows only across 512 steps. An AR model has no such gap by construction: its training is its
  draw, one token at a time, and its likelihood is exact.
- **The causal prior beat the masked prior in this chain** by 0.6 DINO once cooled (part 25), on the same data and
  width. Option 5 (scale by scale) changes the order but keeps the masked model's parallel commits; option 7 needs a
  continuous form and a quantiser. Option 6 is the one with a measured precedent here.
- **The risk is exposure bias** (205): an AR model's errors compound down the raster. The AR prior needed its cells
  cooled to 0.8; the read sweeps the temperature for the same reason.

## The model (`pad/gen/edgecol/arlink.py`)

A pixel's token is its four backward links as bits (left, up, up-left, up-right), so the 4096 tokens of a 64 px
window hold each link once and `arlink.links(arlink.tokens(lk))` is the identity. A bit whose link does not exist (a
neighbour outside the window) is masked in the loss and the draw. Inputs at a pixel: the four neighbours' tokens
(all earlier in raster order), its inside flag, row, column and plan cell; a prefix of the colour count and the 256
plan cells comes first so every pixel sees the whole plan. Causal attention, d 384 and 8 blocks as hold1 (14.8M
parameters, hold1 15.9M), plain CE a token, from scratch, LR 3e-4, batch 32. The draw keeps a KV cache;
`tests/test_gen_edgecol_ar.py` holds the token form lossless, the net causal and the cached draw on the net's own
argmax. Recipe `pad/gen/recipes/edgecol_ar.toml` (`model = "ar"`); the masked A's knobs are asserted off.

Cost (`probes/palette/arlink_cost.py`, random weights, the bench's windows): batch 16 without recompute 46 windows/s
at 8.0 GB peak; batch 32 with `--grad-ckpt` 37 windows/s at 4.2 GB. A 64-window draw takes 22 s, so a 256-window
read draws in about 90 s.

## arl1

`scratchpad/queue_arl1.sh`: 10 train-h, evals hourly with coolb1, its draw at temperature 1. The card reads 8.2 GB
with the judges loaded. The step-0 eval (random weights) drew a link share of 0.46 (real 0.72) and DINO 81.

Its first evals, at temperature 1 with coolb1 (seed 0; hold1 + coolb1 reads 5.79 on seed 0):

| train-min | held NLL a token | link share (real 0.722) | lone | DINO | CLIP FD | stat_gap | pixel AUC |
|---|---|---|---|---|---|---|---|
| 30 | 0.488 | 0.803 | 0.049 | 22.6 | 10.7 | 1.25 | 0.985 |
| 60 | 0.446 | 0.758 | 0.030 | 24.7 | 9.0 | 0.36 | 0.977 |
| 120 | 0.407 | 0.736 | 0.045 | 17.9 | 6.1 | 0.20 | 0.879 |
| 180 | 0.396 | 0.736 | 0.045 | 15.5 | 5.5 | 0.23 | 0.848 |
| 240 | 0.390 | 0.729 | 0.042 | 15.6 | 5.2 | 0.15 | 0.899 |

The train loss (0.245 at 120 min) sits far below the held NLL, but not from overfitting: the pool is 96% v2 rows,
which read 0.175 a token, while its v1 rows read 0.343 against the held v1 rows' 0.346 (64 windows each, CPU,
`probes/palette/arlink_train_held_gap.py`).

The run was stopped at 245 train-min (through its stop file, at a checkpoint) for a temperature read, then resumed
from `last.pt` as arl1b (`scratchpad/queue_arl1t.sh`, seed 0, coolb1):

| temp | link share | lone | DINO | CLIP FD | stat_gap | struct | stroke |
|---|---|---|---|---|---|---|---|
| 1.0 | 0.730 | 0.044 | 15.7 | 5.05 | 0.13 | 0.600 | 0.591 |
| 0.9 | 0.815 | 0.030 | 10.7 | 4.43 | 0.90 | 0.762 | 0.771 |
| 0.8 | 0.859 | 0.022 | 13.6 | 5.24 | 1.48 | 0.857 | 0.889 |
| 0.7 | 0.876 | 0.025 | 24.3 | 7.60 | 2.24 | 0.916 | 0.936 |

Cooling trades the link statistics (share 0.82 at 0.9, real 0.72) for DINO; no temperature comes near hold1's 5.79.
At temperature 1 the drawn links match real ones in every marginal measured (`probes/palette/arlink_streaks.py`):
each kind's join share within 0.01, horizontal and vertical join runs 5.22 / 4.25 against 5.50 / 4.55 (hold1 5.59 /
4.77), and no drift down the raster (join share by quarter of rows within 0.015 of real). So the gap is not in a
statistic the links' marginals show; the sheets show it as fragmented, noisy regions. The plan is used: dropping it
raises arl1's held NLL by 4.5%, hold1's held BCE by 1.8% (`probes/palette/plan_use.py`, CPU, the held batches).
