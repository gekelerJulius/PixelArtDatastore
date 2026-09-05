## 20. `attrs.unload()` now evicts a model the next stage wants

* **Status quo** — `attrs.unload()` asks llama-swap to drop the merge model at
  the end of every chunk, and the docstring's reason was sound when it was
  written: it held ~9GB that the *next* stage wanted for SigLIP2. As of
  docs/measured.md § 14g `attrs`, `artist-focus` and `caption` are all the same
  resident `qwen3-vl`, so when the scheduler's next pick is another LLM stage
  the unload buys nothing and costs a ~9GB reload.
* **Improvement** — unload only when the next stage is not one of
  `pipeline.LLM_ONLY` plus `caption`. At 62.25 calls/min a 256-row chunk is
  4.1 minutes, so this fires ~15x an hour during an `attrs` pass; a reload is
  ~8s, so the ceiling is ~3% of the stage. Small, and it is three lines.
  **Yardstick:** wall time for 8 consecutive scheduler steps with the LLM
  stages backlogged, before and after; the reload shows up in
  `logs/llama-server.log` as a `load_model: loading model` line per chunk, so
  the count is the cheap check.
* **Code ready** — **written, unmeasured** (2026-09-04). `attrs.run` takes
  `unload_after` and the pipeline passes False; `pipeline._evict_llm` drops the
  model when the stage it is about to run is a GPU stage outside `LLM_ONLY`,
  tracked by `_llm_resident`. A standalone `pad attrs` still unloads, and the
  external qwen3-vl caption job is covered for free - while it holds the card
  the lane is already filtered to `LLM_ONLY`, so no unload fires.
  `tests/test_pipeline.py` asserts both directions.
* **Time** — the yardstick is all that is left, and it is **unblocked as of
  2026-09-05**: entry 22 gave the card back at 19:12 and the LLM lane is
  backlogged exactly as the measurement needs (`artist-focus` 429,002 pending,
  `attrs` 511,713). Eight scheduler steps and a `grep load_model` over
  `logs/llama-server.log`, which is minutes.

**Do not just delete the unload.** It exists because the GPU lane's SigLIP2
stages sat behind `pipeline.gpu_busy` waiting for llama-swap's own idle timeout,
which is five minutes of nothing per chunk. The fix is to make it conditional,
not to remove it.

