# § 14q. The caption server aborts every 16 minutes, and has for the whole pass (2026-09-05)


**Superseded by § 14s: it is a fixed upstream bug, not a repro.** The
measurements below stand; the conclusion that entry 9 could now be filed does
not.

**Corrected the same night it was written.** This section first blamed the
offline test suite: `pytest -m 'not store'` OOMed against the card at 03:52:01
and `llama-server` aborted minutes later, which looked causal. It is not. The
journal has the aborts to the second, and they are periodic:

```
01:32:57  01:59:36  02:16:38  02:32:58  02:50:41
03:06:23  03:22:04  03:39:27  03:56:11  04:13:26
```

Ten since entry 0's pass started at 00:43, every 16-17 minutes, with only CPU
jobs running between the last two. Eighteen in the two llama-server logs. The
03:56 one is the one this section blamed on a coincidence four minutes wide.

Every one is the same failure:

```
ggml-cuda.cu:106: CUDA error
CUDA error: an unsupported value or parameter was passed to the function
  current device: 0, in function ggml_cuda_mul_mat_cublas_impl
  cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, ...)
```

The six in-flight requests get a 502, llama-swap logs `process exited: code=-1,
err=signal: aborted (core dumped)`, waits a fixed **2:00** and restarts.
`util.urlopen_retry` rides it out, so from the pipeline's side it is invisible -
which is why it ran for hours unnoticed. **It costs entry 0 about 10.6% of its
wall time**: 10 aborts x ~2:15 of dead card in 212 minutes, and the pass is
running at 154.6 img/min against the 184.3 § 14g measured.

The task id at the abort is not fixed but the recent ones cluster tightly -
19508, 19962, 20900, 21234, 21839, 21928, 22651, 22657 - so it is roughly a
volume, not a particular request. Older entries in the rotated log abort at
33k-56k, from a period with a different mix on this endpoint.

**This is entry 9's repro.** That entry has been waiting for an upstream death
with stderr attached, and there have been eighteen: same build, same model,
`-ngl 99 -np 6 --kv-unified -c 12288`, sustained vision requests, fires within
20 minutes every time. llama-swap logs a `Capture <n> compressed and saved` line
for each request it 502s, which is a lead on the exact payloads and worth
following before filing.

**One real fix came out of the wrong theory anyway.** `dupes.vectors` had a CPU
fallback for a busy card and it guards the *copy* of the vectors; the
`chunk x N` similarity matmul one line below is the larger allocation - 845k x
768 fp16 is 1.2 GB and fits in what a caption job leaves free, one 2048-row
similarity chunk is 3.4 GB and does not. That is why the offline suite OOMed at
all, and CLAUDE.md says it must stay offline. `dupes.chunk_sim` now moves the
matrix to the CPU on the first OOM, and both callers (`dupes.semantic`,
`outliers.isolation`) go through it.
