# Throughput, checked in the run (2026-10-25)

previous: [The first bench, at the swap (2026-10-24)](06-the-first-bench-at-the-swap-2026-10-24.md) · part of [The
student's training recipe, reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next:
[The 8-hour bench, and REPA's switch-off reversed
(2026-10-25)](08-the-8-hour-bench-and-repa-s-switch-off-reversed-20.md)

The corpus run is the longest job on the card, so every step's cost was checked against what the card was doing.
Rates are real (unpadded) pixels per second, from `BENCH_N=400` steps resumed from the live `last.pt` on the same
draws (the last row is the relaunched run's own log), with `nvidia-smi` at 100% throughout.

| change | real Mpx/s | s/step |
|---|---|---|
| the run as launched: whole-net `torch.compile`, a `synchronize` per step, 32 px buckets | 1.18 | 0.234 |
| no per-step `synchronize` | 1.22 | 0.2245 |
| compile per block with symbolic shapes | 1.33 | 0.215 |
| 8 px training buckets | 1.50-1.56 | 0.217 |
| flash varlen attention and caption-length bins (live, step 83,685 on) | 1.66-1.70 | 0.220-0.226 |

* **The whole-net compile was running eager.** It specialised on every bucket x text length x batch shape and hit
  dynamo's `recompile_limit` of 8 within 40 s of the launch. Compiling each block with `dynamic=True` keeps every
  bucket compiled. The decoder's depthwise conv sits outside the compiled half, because it recompiled per size.
* **32 px buckets padded 18% of every canvas.** Useful compute (real over canvas pixels) was 0.819 at 32 px and is
  0.965 at 8 px. Evals and samples keep 32 px canvases, so `L_S` stays comparable across the change.
* **Attention runs through flash varlen** (5f4feec). The boolean key mask kept SDPA off flash: 13.2 against 7.5 ms
  forward and backward at 2 x 4160 tokens. The text is left-padded and the null token follows it, so each row is
  two contiguous runs. On `best.pt` it matches the masked path within the eff-vs-math kernel noise.
* **Text padding was 8.3% of tokens**, since a batch pads to its longest caption (p10 36, p90 86 tokens). Bucketing
  by caption-length octile as well cuts it to 1.0%, and sizing each batch by its bin's longest caption gives +6.1%
  real pixels per token on 20k simulated draws (`LEN_BINS`).
* **Evals and saves are about 1.5% of wall time**, and the next batch is built on a CPU thread while the current
  one trains. Neither is worth changing.
