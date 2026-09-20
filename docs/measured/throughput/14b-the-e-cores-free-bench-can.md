# § 14b. The E-cores are free, and a bench can run on them (2026-09-03)


The llama-swap models are `taskset -c 0-7` onto the 8 P-cores (llama.cpp syncs
its thread pool every layer, so E-cores hold P-cores up). Cores 8-19 are
therefore idle whenever the card is busy, and a CPU embedding bench fits in
them at no cost to anything running.

Measured with the reddit `qwen3-vl` caption pass holding the GPU:

| model | device | rate |
|---|---|---|
| SigLIP2-so400m-384, fp32 | `taskset -c 8-19`, `OMP_NUM_THREADS=12` | **55.9 img/min** (1.073 s/img, 40 images, load excluded) |

`EVAL_N` is 500, so that is **9 minutes per embedder arm** entirely off the
card. A 2-3B challenger is roughly 5x that, so about an hour - still parallel,
still free. `PAD_DEVICE=cpu` now selects this (`pad/embed.py`), and the dtype
follows the device there because `float16` on CPU is unimplemented for half the
ops involved and glacial for the rest: the per-model dtypes in `IMAGE_MODELS`
are a CUDA choice only.

This is what makes "bench a challenger before believing its card" cheap enough
to be the default answer to a new embedder rather than a scheduling problem.
