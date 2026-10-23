# § 14kc. Shape C trains at 2.8 Mpx/s at 128² and 1.9 at 512², the card saturated, and TREAD is worth 1.32x at 512² (2026-10-23)

Kill-gate 1 of [the student architecture](../../generation/student-architecture.md):
the step price of shape C, a coarse transformer plus a per-pixel decoder, at a
sprite's side and at a scene's side.

**Setup.** This is `probes/student.py` with `BENCH_SIDE=<side>`
(`scratchpad/chain_checks.sh`). The batches are synthetic: random uint8
images at one side, and 8 zero text tokens apiece. The price does not
depend on the values. The model is the default shape:

* d768 x 12 blocks at patch 8, 93.8M parameters, of which 1.6M are the
  DeCo decoder at width 32 and depth 2;
* per-token Qwen3-Embedding text, TREAD 0.5 over blocks 2-7, Muon;
* bf16 autocast and `torch.compile`;
* `BATCH_TOKENS` 8192.

Each arm ran 130 steps. The table quotes the mean s/step over the last 100,
with `nvidia-smi` read at step 100.

| side | TREAD | batch | s/step | Mpx/s | img/s | peak allocated | card |
|---|---|---|---|---|---|---|---|
| 128² | 0.5 | 32 | 0.185 | **2.83** | 173 | 5.40 GiB | 100%, 192 W |
| 416² | 0.5 | 3 | 0.239 | 2.18 | 12.6 | 5.25 GiB | 98%, 195 W |
| 512² | 0.5 | 2 | 0.275 | **1.90** | 7.3 | 5.29 GiB | 100%, 193 W |
| 512² | 0 | 2 | 0.362 | 1.45 | 5.5 | 6.09 GiB | 100%, 195 W |

**What it says.**

* The card is the limit in every arm: 98-100% at 192-195 W of the 200 W cap.
* Memory is not the constraint. Peak memory is 5-6 GiB of 12 at any side, so
  a 512² scene does not need checkpointing.
* The rate falls by a third from 128² to 512². A 512² sequence is 4,096
  tokens against 256, so attention's quadratic part shows.
* TREAD 0.5 is **1.32x** at 512² (0.275 against 0.362 s/step).
* At 512², one pass over the 51k training scenes is at most two hours (7.3 img/s). Most scenes are smaller than 512².
  Iris + LoRA does 1.64 img/s at the same 512² display size (§ 14jr), which
  is a 128² native scene at k = 4, or 0.027 Mpx/s of native pixels. Per native pixel, C is 70-105x Iris.

**Caveats.**

* The bench's text is 8 tokens per image, but real captions are 47 on
  average (p90 57). At 128² that makes a sequence 1 + 57 + 256 tokens
  instead of 265, so the sprite rate is an upper bound by about a fifth.
  At 512² the difference is 1%.
* The tokens arm on real sprites then OOM'd at step 22. The batch budget
  counted only image tokens, so a 16 px bucket became 2,048 sprites x ~47 text
  tokens. The budget now counts 1 + p90 caption tokens per image in both text
  arms (`student.per`), and a 128² batch is 26 sprites rather than 32.
