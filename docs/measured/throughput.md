# Throughput, serving, and the card

Part of the measurement log; [the index](README.md) maps every section to its file. Append new sections at the end of the file whose question they answer, under the next free id, and correct an old one with a new one rather than editing it.

## 7. A repeated line in the prompt crashed the LLM, and the lane hid it (2026-09-02)

The pipeline was restarted at 11:31 and its GPU lane logged **nothing at all**
for the next 90 minutes — no `[gpu]` line, not even `waiting-for-gpu` — while
`embed-naflex`, `caption-florence2` and `caption-wd-tagger` each sat on 351
pending rows and the card was 94% free. Stopping and restarting it drained all
three in 70 seconds.

**Where the time went.** `qwen-daily` was crashing on the first request after
every load (`upstream process exited unexpectedly`, ~3.7s in, then a 2-minute
llama-swap reload — cause below), and the two halves of our own error handling
multiply:

* `attrs.ask` treats 502 as llama-swap's model-load window, sleeps **120s** and
  retries once before raising — correct for a load, ruinous for an outage;
* `focus`/`attrs.run`/`neighbors.run` report a failed row as data and carry on,
  which is right for one bad row;
* so a chunk of 256 rows against a down endpoint costs **~8.8 hours**, and the
  `errs and not done` guard that exists to hand the lane back is only asked
  once the chunk is over.

The guard was not missing. Reaching it was the problem. `pipeline._drain` now
raises after **8 consecutive failures**, which `step()`
already handles by moving down the stage list — the lane gives up in ~16
minutes instead of nine hours, and a single bad row still costs nothing because
one success resets the count. The three runners collapsed into it, so there is
one copy of the rule rather than three.

Consecutive failures *alone* — the first version of the guard also required
that nothing had been written yet, copying the end-of-chunk test, and it never
fired once: `focus` answers a text shorter than `FOCUS_MIN` without calling the
model at all, so one short row early in the chunk set `done > 0` and disabled
the escape. Watched live, it sat through eleven consecutive 2-minute failures
still holding the lane.

**The crash is a repeated line in the prompt.** Two near-identical long lines
in one prompt abort llama.cpp during prompt processing:

```
ggml-cuda.cu:106: CUDA error: an illegal memory access was encountered
  current device: 0, in function ggml_backend_cuda_synchronize at ggml-cuda.cu:2530
  cudaStreamSynchronize(cuda_ctx->stream())
```

Isolated on a hand-run `llama-server` with the same `cmd` llama-swap uses,
because llama-swap forwards upstream stderr neither to the journal nor to
`/logs`, which is why this entry went so long without an error message:

| prompt | |
|---|---|
| `title: <68 chars>` + `description: <same 68 chars>` | **abort** |
| either line alone | ok |
| `title` + `title`, or `description` + `description` | **abort** |
| the pair with one word cut from the second copy | ok |
| the pair swapped, or with a blank line between | **abort** |
| the pair differing by one digit (`095` / `096`) | **abort** |
| the pair with one character appended to the second | ok |
| the pair with one word replaced in the second | ok |

Not the length: filler grown to exactly 445 tokens — the crashing prompt's own
length — answers fine, and so does 475. Not the config either: it aborts
identically with flash-attn on and off, `-c 8192` and `-c 131072`, with and
without the mmproj, at `--n-cpu-moe` 36 and 44, and at `-np 1`. So the config
comment blaming `-np` and `-c 8192` was reading a coincidence; those runs will
have carried a duplicated prompt too.

So exact de-duplication is not sufficient and the margin is erratic — a
single digit still aborts while an appended character does not, which is what
an out-of-bounds keyed on token ids rather than on a clean rule looks like.
That makes `pipeline._drain` load-bearing rather than belt-and-braces, and it
is why `neighbours` collapses texts above a 0.9 `SequenceMatcher` ratio instead
of exact-matching: its neighbours are near-duplicate images, so a sprite sheet
titled `... animal 095`, `... animal 096` produced the crashing shape directly.
That collapse is right on its own terms too — `QUORUM` counts sources that
agree *independently*, and one pack was voting once per sprite. Expect the
stage to fire on somewhat fewer images and to mean more when it does.

**Which is 68% of the focus queue.** Most scrapers stamp `description` with the
`title` verbatim, so `raw_text` was building exactly the crashing shape for two
rows in three — the stall was not a flaky endpoint, it was the stage feeding
the endpoint a poisoned prompt on most of its rows. `raw_text` now keeps each
value once. Measured immediately after: **60 rows written, 0 failed, 14s, no
crash**, against 0 rows in the preceding 90 minutes.

**The earlier CUDA-context reading here was wrong**, and wrong in the way § 5
warns about: the arm that "passed with the pipeline stopped" was probed with a
synthetic text I wrote, while every failing arm used real corpus text. The
variable I thought I was testing was not the one that differed. Re-run with
real text and the card completely free, it fails 3 for 3.

**Still upstream, and still worth reporting.** De-duplicating is right on its
own terms and it is what unblocked the lane, but a repeated line is a legal
prompt and aborting on it is a llama.cpp bug. `pipeline._drain` is the
belt-and-braces half: an outage now costs the lane ~16 minutes, not nine hours.

**Yardstick, met:** crashes per hour with `focus` running and nothing else on
the card. 9 in six hours when entry 9 was written, one every ~2 minutes on the
morning of 2026-09-02, and 0 in the verification run.

## 8. The vision captioner was running at 44% of its rate (2026-09-02)

`caption.llamaswap` sent one request at a time, on the assumption that made
`attrs.PARALLEL` 1. That assumption is about a different model: `qwen-daily` is
a 35B MoE with its experts on 8 P-cores, where batching bought 32 -> 38
calls/min. `qwen3-vl` is a dense 8B, fully GPU-resident, and it batches.

Measured over 32 `pxart` images each, same prompt, `max_tokens` 160, warm:

| requests in flight | img/min | vs 1 |
|---|---|---|
| 1 | 46.3 | — |
| 2 | 70.3 | 1.52x |
| 4 | **105.6** | 2.28x |
| 8 | — | HTTP 429 |

Four is a ceiling set by llama-swap's `concurrencyLimit: 4` on that model, not
by the card, and the server runs one slot (`-np` unset) — the gain is
llama.cpp overlapping prompt processing with decode across queued requests, so
it needs no config change outside this repo. Zero empty completions at every
level, so `enable_thinking: false` still holds under concurrency.

Sustained in the real stage — decode, nearest-neighbour upscale, PNG encode and
a commit every 20 rows on top — **106.9 img/min** over the first 260 rows of
the `pxart` pass, i.e. the client-side pipeline is not the constraint.

**Collected, both cheap slices:** `pxart` 5,326 images in 45.4 minutes
(116.3 img/min end to end, decode and commits included), subj@12 on its 40
labelled rows **0.175 -> 0.450**. `sprites-5class` 1,722 images in 15 minutes,
**0.263 -> 0.287** — the marginal slice § 2c predicted, and its full-caption
score goes the other way (0.338 -> 0.287), which is the 12-word budget doing
its job: florence2's longer caption names the subject by accident.

**And the cap matters as much as the concurrency.** The `pxart` pass ran at
116 img/min and the first `reddit:PixelArt` chunk at a third of that: sprites
are upscaled *to* `MIN_PX` 384, while a reddit post is capped *down* to
`MAX_PX` 2048, and this model's vision tokens scale with the image. On the 80
labelled `reddit:PixelArt` rows (a third of them wider than 768, matching the
34.5% of the whole slice):

| cap fed to the model | img/min | subj@12 |
|---|---|---|
| 2048 (`MAX_PX`) | 87.3 | 0.444 |
| 1024 | 123.0 | 0.417 |
| **768** | **132.1** | **0.444** |
| 512 | 133.2 | 0.389 |

768 is the knee: 1.5x for the same accuracy, and 512 buys nothing more and
does lose it. `caption.LLM_MAX_PX` caps inside `llamaswap()` rather than in
`prepare()`, because `MAX_PX` feeds every backend and florence2's 694k captions
were written at the old size.

**What it buys entry 0:** `pxart` 1.9h -> 50m, and the slice that decides the
entry, `reddit:PixelArt` (252,867 images at 0.39 -> 0.61 subj@12), **108h ->
38h measured** (111 img/min sustained, with both fixes in). That is nearly
three days of card time, for one `tmap` and one `thumbnail`.

## 14. Why `attrs` is 7.1 calls/min, and what has never been measured (2026-09-03)

**The rate is explained by where the weights are, not by how big the model is.**
`qwen-daily` (Qwen3.6-35B-A3B, UD-Q5_K_M) is served with `--n-cpu-moe 36`: all
layers are on the GPU (`-ngl 99`) but the expert FFNs are in system RAM. A MoE
with 3B active parameters is cheap only when reading those experts is cheap;
here each decoded token is arithmetic on 8 P-cores. The evidence that this is
compute-bound and not bandwidth-bound is already on record and was misread as a
disappointment rather than a diagnosis:

| configuration | rate | source |
|---|---|---|
| `-np 1` (one slot, what runs) | 7.1 calls/min on `attrs` | § 9, 873 consecutive images |
| `-np 8` (eight slots) | 32 -> 38 calls/min, **+18%** | `attrs.PARALLEL` comment; the build then aborts |
| `--n-cpu-moe` sweep, tg128 | 44 -> 37.9 t/s, 40 -> 34.6, **36 -> 42.2**, 32 -> 38.4, 28 -> 38.4 | llama-swap.yaml |

Eight concurrent requests are eight times the work for the same 8 cores, so
batching only amortises a memory read it is not waiting on. **+18% is the
ceiling for any serving change applied to this model**, and that is a property
of the offload, not of llama.cpp, vLLM or the request shape. A model resident
in the 12GB inverts the constraint - batch-1 decode becomes bandwidth-bound,
weights are read once per batch rather than once per request, and continuous
batching scales close to linearly. **This is why the serving-stack question and
entry 15's "what should the call cost" question are one question.**

**vLLM, checked rather than assumed.** It has no `--n-cpu-moe` equivalent;
MoE-expert-aware CPU offload is llama.cpp's one unique trick, and
vllm-project/vllm#33869 and #38256 are open RFCs, not features. So vLLM cannot
serve `qwen-daily` on a 4070 at all. Where it applies: `response_format:
{"type": "json_schema"}` is the same field over the OpenAI route, so
`attrs.ask` needs no edit; xgrammar compiles the grammar and masks on the GPU
where llama.cpp samples GBNF per token on the CPU, which is the same axis
entry 0 found dominant on the vision side; and sleep mode level 1 (weights to
CPU RAM, ~90% of VRAM released, sub-second wake) is what would let it share a
12GB card with SigLIP2 and Florence-2 the way `attrs.unload()` does today.

**What has never been measured, and should be first.** The prefill / decode /
grammar split of the 8.4s. `logs/llama-server.log` and its rotation were
searched for attrs-sized requests: **zero prompts above 800 tokens**, so the §
9 pass did not go through this server and the split has never been read off
`print_timing`. It is three runs over the same rows - schema on, schema off,
prompt truncated to the fixed blocks - and about 15 minutes of card. Every arm
in entry 15 is priced by its answer.

**One shape worth knowing before anyone reaches for prompt caching.**
`attrs.PROMPT` interpolates `{artist_rule}` and `{sources}` *before* its
largest fixed block, so the common prefix across rows is the opening paragraph
and nothing else. Prefix caching buys approximately zero as the prompt is
written today; making it pay means moving the per-row slots to the end, which
is a prompt change and therefore owes TODO entry 15's yardstick.

## 14b. The E-cores are free, and a bench can run on them (2026-09-03)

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

## 14c. The `attrs` call is prefill-bound, not decode-bound (2026-09-03)

§ 14 said the prefill / decode / grammar split of the 8.4s had never been read
off `print_timing`, and that it needed the card. Two thirds of it did not: the
prompt is reproducible on CPU and **the output is still in the database**, so
both token counts can be measured exactly and only the rate they are divided by
is borrowed.

`attrs.prompt_for` was a closure inside `run()`; it is `attrs.build_prompt(db,
row)` now, for no reason other than that a measurement cannot call a closure.
Counts are with the `Qwen3-Embedding-0.6B` tokenizer - same family and vocab
as the merge model, and this is a ratio, not a billing statement.

**The prompt, on 200 sampled pending rows:**

| | tokens | share |
|---|---|---|
| mean prompt | 1110 | |
| shared with the *previous* prompt (what llama.cpp's slot already reuses) | 363 | 32.7% |
| all literal text in `attrs.PROMPT` | 612 | 55.2% |

min 976, max 1259 - the corpus is remarkably uniform here, because the variable
part is two short captions and a facts block, not an artist's essay.

**The output, on 400 rows `attrs` has already answered**, reconstructed as the
JSON the schema forces: **131 tokens**. That is the number that reframes the
entry. At the `--n-cpu-moe 36` sweep's 42.2 t/s, 131 tokens is **3.1s of the
8.4s (37%)**, which leaves **5.3s for prefill** - and only 747 of the 1110
prompt tokens are actually processed, the other 363 being cached, so prefill is
running at roughly **141 tok/s**.

**A prefill slower than decode is the `--n-cpu-moe` diagnosis, again.** On a
resident model prefill is one big matmul and runs 10-30x decode; here the
expert FFNs are in system RAM for prefill exactly as they are for decode, so
the batch buys nothing and 1110 tokens cost more than the answer does. Three
consequences, and they reorder entry 15's arms:

* **Splitting the JSON schema off the caption (arm 3) attacks 37% of the call.**
  Removing the constrained decode *entirely* is a 1.6x ceiling. It was the
  arm this list expected most from, on entry 0's analogy, and the analogy does
  not hold: the vision stage decoded eleven fields against a one-sentence
  alternative, where this one already decodes only 131 tokens.
* **A VRAM-resident model wins on the half nobody was looking at.** 1110 tokens
  of prefill on a 4070 is fractions of a second against 5.3s, before any
  batching. Entry 15's hoped-for 5x is mostly prefill, which also means it
  does *not* depend on the batching argument being right.
* **Prompt order is worth about 20%, on the model we already have.**
  `attrs.PROMPT` interpolates `{artist_rule}` and `{sources}` before its
  largest fixed block, so the run of tokens common to consecutive rows stops
  early - 363 where 612 is available. Moving every literal into one prefix and
  every interpolation after it takes the processed prefill from 747 tokens to
  498: **1.77s, or 21% of the call**, for a prompt edit and no new stack. Not
  free: it is a different prompt, so § 12b's +0.111 would have to be re-scored
  on the `opus` set before it counts.

**The decode rate is no longer borrowed from the sweep.** `qwen-daily` appears
once in `logs/llama-server.log.1` (2026-09-03 01:51) and its own `print_timing`
reads `eval time = 165.59 ms / 8 tokens (42.27 tokens per second)` - the same
42.2 the `--n-cpu-moe` sweep found, now from the merge model rather than from a
`tg128` bench. Eight tokens is a thin sample and it carries no grammar, so it
corroborates rather than settles.

**What is still missing.** No prompt above 682 tokens has ever reached that
server (the token-count histogram over both log files tops out there, and those
are `qwen3-vl`'s), so prefill at attrs' 747-token working size is still
inferred as "whatever is left of the 8.4s" rather than read. llama.cpp also
masks GBNF tokens on the CPU, so real decode is somewhat slower and real
prefill somewhat faster than 3.1 / 5.3. The split moves; the ordering does not,
and the ordering is what the entry turns on - 1110 in against 131 out is not a
decode-bound call under any sampling overhead. One `print_timing` line from one
live `attrs` call closes it.

**Prefix reuse is real and the server reports it.** llama-server picks a slot by
longest-common-prefix and logs the fraction: `selected slot by LCP similarity,
f_sim_best = 0.331`. That is the caption lane, but it is the same mechanism the
363/1110 = 32.7% above assumes, and it confirms the assumption is about a
feature that is on rather than one that would have to be enabled.

## 14f. The captioner was running a third of it on the CPU (2026-09-04)

`pad caption qwen3-vl` had settled at **85.0 img/min** (340 rows in 240s,
measured against the live pass). `print_timing` said where it went: prompt eval
0.2-0.5s at ~1100 tok/s, then **decode at 12.5-17.2 tok/s per slot**, which is
80-85% of every request. Four slots were busy at every sample, so the client
was not the bottleneck - but the card was at **45% util and 135W of a 200W
cap**, and `llama-server` was burning 230% CPU while it generated. A dense 8B
Q8_0 fully resident on a 4070 (504 GB/s over 8.3GB of weights) should step in
~17ms; 62ms says a third of the layers were being read out of host RAM.

The cause was the `qwen3-vl` entry in `llama-swap.yaml` deliberately omitting
`-ngl`, inherited from `qwen-heavy` - where it is right, because that model
genuinely does not fit. This one does. Three changes, one restart:

* **`-ngl 99`.** llama.cpp's auto-fit was leaving layers on the CPU rather than
  filling the card.
* **`-c 16384` -> `-c 8192`.** The log's own `n_tokens = 281-564` per release
  is the whole request; with `kv_unified` and 4 slots, the other 15.5k of KV
  was VRAM that layers could have had.
* **`--cache-ram 0`.** 12,760 of 17,545 requests logged *"making room for
  prompt cache entry, removing oldest entry"* at 20-36 MiB a time. The cache
  can never hit here: every request carries a different image, and the slot
  selector's own `f_sim_best` was 0.29-0.48 - that is the shared prompt text
  and nothing else.

| | before | after |
|---|---|---|
| decode, per slot | 12.5-17.2 tok/s | **35-38 tok/s** |
| prompt eval | ~1100 tok/s | ~1900 tok/s |
| GPU util / power | 45% / 135W | **95% / 191W** |
| prompt-cache evictions | 73% of requests | 0 |
| **end to end** | **85.0 img/min** | **200.0 img/min** |

800 rows in 240s. **2.35x**, and it took the remaining 67,467 `reddit:PixelArt`
rows from 13.2h to **5.6h**. Nothing in `pad` changed; the whole of it was
three flags in another repo. VRAM after: 10.1GB of 12.28GB, no OOM.

The generalisation is the cheap part: **read `print_timing` against the card's
power draw before believing a rate.** 45% util on a stage that owns the GPU is
not "the model is slow", it is work happening somewhere else. Both the `-ngl`
comment and § 2's copy of it were wrong for this model for as long as it has
been running.

## 14g. `attrs` was asking a 35B on the CPU what an 8B on the card could answer (2026-09-04)

Entry 19 said to point § 14f's check at the other endpoint: read `print_timing`
against `nvidia-smi` during an `attrs` call, because nobody ever had. The check
found the same signature and a larger cause, and then the fix had to be sized
by the stage that was *not* under test.

**The baseline, 200 rows of the live pending set, `qwen-daily`, one in flight:**

| | |
|---|---|
| end to end | **6.79 calls/min**, 8.83 s/row |
| prompt eval | 1290 tokens at **345 tok/s** = 3.73s |
| decode | **222** tokens at 40.0 tok/s = 5.50s |
| GPU | **30-36% util, 64-80W of a 200W cap**, 8624 MiB of 12282 |

Two corrections to § 14c, which estimated this split without the card. The
output is **222 tokens, not 131**, so the call is **decode-bound (59%), not
prefill-bound**; and prefill runs at 345 tok/s, not the 141 that was inferred
from it. The direction of § 14c's conclusion survives - a resident model wins
the prefill half outright - but the arm it demoted is the larger half.

That also condemns entry 19's own proposal. Re-sweeping `--n-cpu-moe` at a
smaller context can only move the 40 tok/s decode, which is 5.5s of 8.8s: a
fanciful 2x there is 1.6x end to end. The experiment worth running was never a
better split of a model that does not fit.

### The models

Four merge models, same rows, same prompt, one request in flight. The two
challengers were downloaded for this and are still at `/home/juli/models/`.

| model | resident | calls/min | prefill | decode | util / power | VRAM |
|---|---|---|---|---|---|---|
| `qwen-daily` Qwen3.6-35B-A3B Q5_K_M | no, `--n-cpu-moe 36` | 6.79 | 345 t/s | 40 t/s | 33% / 70W | 8624 MiB |
| `qwen3-vl` Qwen3-VL-8B Q8_0 | yes | **19.61** | **3949 t/s** | 50 t/s | 93% / 177W | 10728 MiB |
| Qwen3.5-9B Q6_K | yes | 17.14 | 2823 t/s | 59 t/s | 88% / 182W | 7582 MiB |
| gemma-4-12B QAT q4_0 | yes | 14.74 | 2392 t/s | 53 t/s | 88% / 176W | 8452 MiB |

**Residency is worth 7-11x on prefill and only 1.25-1.5x on decode**, and that
asymmetry is the whole result. Expert FFNs in system RAM cost a batched matmul
far more than they cost a per-token read, so the half of the call § 14c called
cheap was the half being destroyed. Nothing here is a better model; it is the
same arithmetic run where the weights already are.

Ruled out without downloading, on arithmetic: `Qwen3.8-Flash-Next` is 131B-A6B
and `GLM-5.3-Flash` a ~326B MoE, so neither fits; `Qwen3.8-27B` fits only at
IQ3_XXS (10.93 GB), where 10.9 GB resident against 504 GB/s is ~46 tok/s of
decode - barely past the 40 the MoE already gives, for a Q3 quality risk.

### The concurrency, and the stage that was not under test

llama-swap 429s the surplus in 5ms rather than queueing it, so the client's
parallelism, the entry's `concurrencyLimit` and llama.cpp's `-np` are one
number in three places. On `attrs` alone:

| in flight | slots | calls/min | per-slot decode |
|---|---|---|---|
| 1 | auto (4), `-c 8192` | 19.61 | 50 t/s |
| 4 | auto (4), `-c 8192` | 53.61 | 38 t/s |
| **6** | **`-np 6 --kv-unified -c 12288`** | **62.25** | 33 t/s |
| 8 | `-np 8 --kv-unified -c 16384` | 69.39 | 30 t/s |
| 8 | `-np 8 -c 16384`, private slots | 76.26 | 23 t/s |

The last two rows are the `--kv-unified` price: 9% for every slot being able to
see the whole buffer instead of a private 2048-token slice. Both crash on
images; they are here because they are what the sweep said before the captioner
was ever pointed at the config, which is the point of the next paragraph.

**`-np 8` was measured, chosen, and was wrong.** It ran 480 rows of `attrs`
text with no error - and then **segfaulted the server** (`signal: segmentation
fault (core dumped)`, twice) the first time the captioner sent it an image. The
two stages share one entry on purpose, so a config is only as good as the path
it was *not* benchmarked on. `-np 6` holds a **1500-image soak**, and the
boundary between them is not simply memory: 8 crashed at 11617 MiB and 6 is
stable at 11572.

**`-np` also splits `-c` into private per-slot contexts, which is a separate
trap.** `-c 8192 -np 8` is 1024 tokens a slot: **0 of 120 rows** returned, every
one a 400 reading `request (1176 tokens) exceeds the available context size
(1024 tokens)`. Raising `-c` is not the way out either - `-c 32768` OOMs
allocating the 1105 MiB mmproj. Measured over 20,000 logged releases the
requests run **p50 281, p99 1643, max 1896**, so 2048 a slot is 93% spent by an
observed request, on a stage that must survive 484,753 rows unattended; a row
that 400s never leaves the pending set. `--kv-unified` is the fix rather than a
compromise - one shared buffer instead of six private slices, so a single long
request may use all of it.

### What shipped

`-c 12288 --cache-type-k q8_0 --cache-type-v q8_0 -ngl 99 --cache-ram 0 -np 6
--kv-unified`, `concurrencyLimit: 6`, `attrs.MODEL = qwen3-vl`, and both
`attrs.PARALLEL` and `caption.PARALLEL` at 6.

| | before | after | |
|---|---|---|---|
| `attrs` | 6.79 calls/min | **62.25** | **9.2x** |
| `attrs` backlog, 484,753 rows | 49.6 days | **5.4 days** | |
| captioner, same reddit:IndieDev rows | 155.5 img/min | **184.3** | **+19%** |

The captioner gain is the part nobody asked for: `caption.PARALLEL` was 4
because `concurrencyLimit` was 4, and its comment called that "a hard ceiling,
not a tuning choice". It was a ceiling on the old entry, not on the card.

### And it costs no accuracy

`merged`, blind, 400 rows of the `opus` hand-labelled set, scored the way entry
0 is scored:

| merge model | subj | subj@12 |
|---|---|---|
| `qwen-daily` 35B-A3B | 0.556 | 0.434 |
| **`qwen3-vl` 8B** | 0.523 | **0.463** |
| Qwen3.5-9B | 0.526 | 0.444 |

The split between the columns is the honest part of this table. `qwen-daily`
wins `subj` and loses `subj@12`: it writes longer and gets to the subject
eventually, where the 8B names it inside the 12-word budget. `subj@12` is the
yardstick precisely because it asks a long caption and a short one the same
question (`bench.BUDGET`), so the swap wins the metric this repo scores by.
Read it as **no measurable cost**, not as +0.029: each arm overwrote the last
one's `merged` captions, so these are three point estimates and not a paired
test, and +0.029 on n=400 is inside what an unpaired difference of proportions
produces by chance. The 400 rows were put back with a non-blind `--redo`.

### Two consequences that are in no per-call number

`attrs`, `artist-focus` and `caption` now share one resident model, so the
pipeline stops dropping 26GB and loading 9GB every time it alternates its LLM
lanes. `artist-focus` moved because it reads the same `attrs.MODEL` constant,
and keeping it behind would reinstate exactly that swap; it has 532,398 rows
pending and was **not** benched separately. The argument is that distilling an
artist's title is strictly easier than the merge the 8B just matched the 35B
on - which is an argument, not a measurement, and § 5 says to say so.

And `--cache-ram` is wrong here for the reason § 14f found it wrong there.
`qwen-daily` logs `making room for prompt cache entry, removing oldest entry
(size = 206.839 MiB)` and reprocesses all 1290 prompt tokens every call, though
~600 of them are the invariant head of `attrs.PROMPT`. So 6.79 is not the best
`qwen-daily` could do, and the honest comparison is a config-fixed MoE against a
resident 8B. It does not change the verdict - the gap is on prefill, and prefill
is 7-11x - but the baseline in the first table is a floor, not a ceiling.

## 14h. The re-tag pass: the card was the limit, the commit cadence was not (2026-09-04)

Entry 18's re-tag is 845,423 rows - the 694,666 the R/B swap reached plus the
150,757 the scraper has added since - so it was worth 80 seconds of card to ask
where its time goes before spending four hours of it.

`nvidia-smi dmon` across a 2,000-image run says the forward is genuinely the
cost: **sm 100%, 190-198 W of a 200 W cap** for the whole steady state, which
is the check § 14f and § 14g exist to demand. Two knobs were tried against it
and both are noise, which confirms the comments already in `caption.tagger`:

| change | img/s |
|---|---|
| baseline (`batch_commit=20`, 3 prep workers, 4 decode workers) | 52.5 |
| commit every 500 rows instead of every 20 | **55.0** |
| ...and 6 prep workers | 54.6 |
| ...and 8 decode workers | 54.5 |

So preprocessing really does feed the stage faster than it eats (§ 14e), and
the only waste was **the spool write plus `drain()` running 2.5 times a second
on the thread the GPU waits on** - the same mistake as decode-on-the-wait-thread,
in a stage that had already fixed the decode version of it. Worth 4.8%, which
is ~12 minutes of the re-tag.

The fix is not a bigger number: 20 rows is 0.36s of wd-tagger and 100s of
joycaption, so a row count cannot be right for both. `caption.COMMIT_EVERY` is
10 seconds, and a crash now costs the same ten seconds whatever the backend was.

The 55.0 is below the 58 img/s in `tagger`'s comment because that one was a
bench with no store behind it. 845,423 at 55.0 is **4.3 hours**, not 3.3.

The live pass agrees with the bench, which is the point of quoting both: 30,200
rows in the first 572 seconds, of which ~40 are the model load and the one-off
`torch.compile`, is **56.8 img/s** steady, at 195 W and 100% sm. So the four
hours are the forward pass and nothing else, and there is no second thing to
find here.

### Entry 21's two fixes were one fix, and it is the context

`qwen-daily`'s prompt cache never hits, and `--cache-ram` was the wrong suspect:
it is already at llama.cpp's 8192 MiB default. **A prompt cache entry is sized
by the slot context, not by the prompt.** At `-c 131072` a ~1500-token request
writes a **204 MiB** entry, so 8 GiB holds ~40 of them and every request evicts
the oldest - 155 evictions in one run of the log, and each one reprocesses all
1333 tokens at **341 tok/s** though its first ~600 are invariant.

`-c 16384` is 8.6x the largest prompt ever measured on that endpoint (p50 281,
p99 1643, max 1896 over 20,000 releases) and shrinks the entry ~8x. Config
edited and llama-swap reloaded; the `print_timing` line that scores it needs the
card, which entry 18 has, so the before/after is owed.

The general form is the one § 14f already stated and this is the third instance:
**a context set far above the workload is not free headroom.** It cost the
vision endpoint its cache through eviction size, and it costs this one the same
way for a different mechanism.

## 14i. The re-tag landed, and the chain behind it found two ceilings (2026-09-04)

845,423 rows in 4h30m, `done`, nothing left on the cutoff. The card sat at
100% sm and 185-198W of a 200W cap for the whole pass; the average rate was
**51.0 img/s**, below the 55.0 the bench predicted and below the 56.8 the first
ten minutes ran, because the later id ranges carry physically bigger images to
decode. A rate measured on the low-id prefix is a rate measured on the small
images.

**The fix is visible in the aggregate, which is the cheap yardstick.** The pass
runs in id order, so mid-pass the table holds both populations at once - old
buggy rows for images not yet reached, new rows for those done. Sampled at
278,465 new against 426,994 old, as a percentage of rows carrying the tag:

| tag | old (buggy) | new |
|---|---|---|
| `blue hair` | 4.68 | 2.49 |
| `orange hair` | 0.29 | 2.23 |
| `red hair` | 0.90 | 3.69 |
| `blue eyes` | 5.47 | 12.59 |
| `red eyes` | 1.05 | 3.49 |
| `blue sky` | 0.86 | 3.42 |
| `orange sky` | 1.33 | 0.80 |

Blue hair outnumbered red 5:1 before and is outnumbered 1.5:1 after; `blue
eyes`, the most common Danbooru tag there is, more than doubled. Not a paired
comparison - the two halves are different images - but no id ordering explains
a 5:1 hue inversion. Ten rows checked by eye against their derived PNGs agreed
(9 clean; the tenth called a pink sky `blue sky` over cyan water, a tail
misfire, not a channel error).

**`align --redo` OOM'd on the first attempt, and the cause was the re-tag.**
`--batch` counts *images*, but `embed.query_text` did one forward over every
phrase handed to it. Before the re-tag, tagger output repeated enough that
dedup collapsed a 2048-image chunk to roughly 2048 phrases, which is what
`add_align`'s comment assumes; every image now has a distinct tag list, so a
chunk is ~4.7k phrases and the text tower died at "tried to allocate 2.73 GiB"
with the card otherwise empty. `finetune.py` already carried its own loop
around `query_text` for the same reason - the tell that the ceiling belonged
inside the function. `embed.TEXT_BATCH = 1024` now bounds it there, and
`--batch` is a memory-free choice again. The pass then ran 807,649 images in
~55 minutes (230 img/s), leaving 12,849 below `GATE`.

**`emb_text`: 692,812 rows dropped in 83s**, batched 20k with a commit each.
Only the 312 belonging to images with a `merged` caption were kept, because
`attrs --redo` deletes those itself (`attrs.py:597`).

**`attrs --redo` is not 2,164 rows unless you say so.** `redo=True` drops both
the `style IS NULL` test *and* the variant-inheritance clause, so a bare
`pad attrs --redo` selects every image with a non-merged caption: **845,414
rows**, weeks of card, where the intent was the 2,163 whose facets were
computed from buggy tags. The command is `--redo --where "style IS NOT NULL"`.

**18 of those 2,163 returned HTTP 500, and it is the KV cache, not the data.**
`logs/llama-server.log` says `failed to find a memory slot for batch of size
1025` / `failed to find free space in the KV cache`: with `-c 12288
--kv-unified -np 6`, six concurrent prompts share one 12,288-token pool, and
the releases around each failure show `n_tokens = 3939` and `3986` - two large
images alone are two thirds of it. Re-running the same rows at
`PAD_LLM_PARALLEL=1` produced facets for all of them first try. So `-np 6` is a
ceiling on *concurrent prompt size* as well as on the vision path, and a 500
here means "retry narrower", not "bad row". At 2,145 of 2,163 first-pass it is
cheap to leave as a retry rather than lower the parallelism for everyone.

Rate for the pass: 2,163 rows in ~35 minutes at 93% sm and 196W - about 1
row/s, against the 8.4s/image an older comment still quotes for the pre-§14g
merge endpoint.

## 14q. The caption server aborts every 16 minutes, and has for the whole pass (2026-09-05)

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

## 14s. The abort was fixed upstream sixteen days ago, and the rebuild is worth 27% (2026-09-05)

§ 14q found the caption server aborting every 16-17 minutes and called it
entry 9's long-missing repro. It was not a repro, it was an out-of-date build.
`/home/juli/llama.cpp` was at `dc72703f` (2026-08-19), 299 commits behind
`origin/master` `427291b` (2026-09-04), and the fix is `d9b6be0`
("ggml-cuda: provide static workspace for cuBLAS handles", #26574), **authored
2026-08-20 - one day after our build was cut**.

It is the crash, exactly. The old tree declares
`cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES]` - one handle per device,
shared across all 8 streams (`GGML_CUDA_MAX_STREAMS`, with `curr_stream_no`
selecting) - and calls `cublasSetStream(ctx.cublas_handle(), main_stream)` at
`ggml-cuda.cu:1419`, 129 lines above the `cublasGemmEx` that aborts at `:1548`.
The new tree makes it `cublas_handles[DEVICES][STREAMS]`, binds the stream once
at creation, and gives each handle its own `cudaMalloc`'d workspace via
`cublasSetWorkspace`. A shared handle driven from concurrent streams, where one
thread's `SetStream` races another's in-flight `GemmEx` over one implicit
workspace, is precisely how cuBLAS returns "an unsupported value or parameter"
intermittently. It accounts for every observation § 14q recorded: it needs
concurrency (`-np 6`, under the 8-stream ceiling), it is intermittent, and it
fires **1-2ms after a `launch_slot_`** - a new slot starting work on another
stream while the others are mid-gemm.

So **entry 9 is deleted, not filed.** The bug report it was waiting on has been
closed since before the crash was first seen here. Two dead ends it did produce,
recorded so nobody re-walks them: the `selected slot by LCP similarity` line
that precedes every abort is not a clue (8262 of 8280 launches say it), and the
crash never lands mid-generation.

**The rebuild is worth 231-233 img/min against § 14g's 184.3** on the same
`caption.llamaswap` path, 400 images, `-ngl 99 -np 6 --kv-unified -c 12288`
unchanged, with the card at 94% and 187W of a 200W cap while it ran. That is 1.26x raw and 1.50x against the 154.6 img/min the aborts
were actually delivering (§ 14q). The wrapper
(`locag/scripts/llama-server-logged.sh`) points at
`/home/juli/llama.cpp-head/build/bin/llama-server`; `LLAMA_BIN` reverts it.

The abort is gone as far as 42 minutes can say: zero in the journal from the
12:20 swap to 13:02, across the two 400-image probe runs below, against a
13-31 minute mean time to failure on the old build. That is consistent with the
fix and is not yet a soak - the honest claim is "no longer fires in the window
that always used to contain two or three of them".

### The preprocessing change came with it, and it is a wash

`56db501` (#27594) also landed in those 299 commits, and it moves Qwen3VL's
mtmd preprocessing from `RESIZE_ALGO_BILINEAR` to `RESIZE_ALGO_BICUBIC` - the
enum's meaning changed too, since old `BILINEAR` meant "stretch to target
resolution" and every algo is now Pillow-compatible. That is a change to the
captioner's input, on pixel art, under a stage that has already written 348,029
`qwen3-vl` captions. It was swapped in unmeasured, which is the mistake here.

Agreement with the old caption is the wrong yardstick: its best case is
"identical", so it cannot see an improvement. The referee is the image, as
`align.py` argues - `cos(emb_image, text_tower(phrase))`, paired, because both
captions describe the same picture. `caption.llamaswap` sends `temperature: 0`,
so a difference is the build and not sampling, and every stored `qwen3-vl`
caption was written 2026-09-02..09-05 08:10 by `dc72703f`, so the old side
needs no date filter. `probes/resizeprobe.py`, 400 images, seed 0:

| tower | old | new | delta | 95% CI | new wins | old wins | sign test |
|---|---|---|---|---|---|---|---|
| `pixel` | 0.1724 | 0.1710 | -0.0014 | [-0.0028, +0.0000] | 77 | 82 | p=0.75 |
| `siglip2` | 0.1654 | 0.1644 | -0.0010 | [-0.0030, +0.0010] | 75 | 84 | p=0.53 |

**No difference.** Wilcoxon over the changed captions is p=0.34 and p=0.38;
below-`GATE` goes 0.055 -> 0.062 on `pixel` and 0.095 -> 0.092 on `siglip2`,
i.e. in opposite directions. Both towers are reported because `pixel` is
fine-tuned on this corpus and could prefer the phrasing it was trained on;
`siglip2` has never seen either build and says the same thing.

Two traps in reading this, both of which caught me first time round. The raw
`(new > old)` rate is 0.19, which looks catastrophic until you notice it counts
ties: 151 of 400 captions are byte-identical, and `align.phrase` keeps only the
first sentence, so of the 249 that changed textually only 159 changed their
*subject phrase* at all. Those 159 split 77/82 - a coin flip. And the length
confound `align.py` documents (a longer phrase fills more of the 64-token
tower) runs *against* the new build here, which is 128 chars to the old 125,
so it cannot be manufacturing the null.

### The verdict is equivalence, not just a failed test

"No significant difference" on its own would be worthless here - with 159
informative pairs it could mean the effect is absent or merely that the probe
is blind. So the bound, on the `pixel` tower: paired delta sd is 0.01455 over
all 400 (0.02297 over the informative ones), which puts the **minimum
detectable effect at 0.00204 cos** (80% power, alpha 0.05) - 1.2% of the old
mean of 0.1724. Two one-sided tests then give the positive claim rather than
the absence of one:

| equivalence bound | TOST p | verdict |
|---|---|---|
| +-0.0020 cos | 0.174 | inconclusive |
| +-0.0050 cos | <0.0001 | **equivalent** |
| +-0.0100 cos | <0.0001 | **equivalent** |

**The two builds are equivalent within +-0.005 cos.** What makes that a real
answer and not a technicality is the scale it sits on: `align.py`'s own
calibration measures a *wrong* subject against a right one at 0.063-0.136 cos,
so the bound is between a thirteenth and a twenty-seventh of the thing this
score exists to detect, and 0.13 of the 0.0387 sd across images. A change big
enough to matter to any consumer of `align` would have been caught several
times over.

What did change is which captions: 62% of them, re-worded. The worst single
loss is a dragon's eye and snout re-read as a treasure chest (-0.074) and the
best single gain is an elf gaining "with white hair and a tail" (+0.055). The
subject flips both ways in roughly equal number, which is what a p=0.75 sign
test means and is the reason not to read the anecdotes as a direction.

**Keep the new build.** 1.26x on the captioner, the abort gone, and grounding
equivalent within a bound thirteen times smaller than a wrong subject.
The corpus does now straddle two preprocessing regimes, which is a real but
unavoidable cost - the alternative was staying on a build that aborts every
fifteen minutes.

## 14aa. The conditional unload is worth 3.5s a chunk, not 8 (2026-09-05)

TODO entry 20 replaced `attrs`' end-of-chunk `unload()` with a conditional one
(`pipeline._evict_llm`) and estimated the ceiling at ~3% of the stage, from an
~8s reload against a 4.1-minute chunk. Measured, with the pipeline stopped and
`attrs` run directly on its own pending rows - the scheduler will not reach
`attrs` for hours while `artist-focus` has 370k rows and is cheaper, and the
unload only ever lived in `attrs.run`:

| | s/chunk of 64 | model loads |
|---|---|---|
| `unload_after=True` | 58.2 | 0 |
| `unload_after=False` | 61.9 | 6 |
| **paired difference** | **3.54s [3.03, 4.05]** | 1 per unload |

**1.50% of a 256-row chunk [1.29, 1.72]**, so over the 511,713 rows `attrs`
still owes it is **about 2 hours of the 5.4 days**. Half the estimate, and the
estimate was the reload time: llama-swap brings the 9GB back in 3.5s, not 8.
The change stays - it is free and already deployed - but it is not a lever.

**Read the load column before the timing column.** The reload is paid by the
chunk *after* the unload, not by the one that issued it, so an interleaved
A/B/A/B attributes it to the wrong arm and the paired difference comes out
**negative** (-3.54s, the same number with the sign flipped). The first pass ran
the arms back to back, which attributes it correctly, and got +4.0s - but with
four chunks an arm that was +-4.4, a difference inside its own spread and
confounded with a cold first chunk. Both readings are the same measurement; the
loads-per-chunk count is what says which arm is which, and it is unambiguous.

**Count loads from a byte offset, not with `grep -c`.**
`/home/juli/Projects/locag/logs/llama-server.log` rotates, and the first pass
reported **-13** loads across an arm because of it.

**Repro** (~13 minutes of card, and it writes real `attrs` rows):

```bash
systemctl --user stop pad-pipeline.scope
./gpu-job.sh entry20b env PYTHONPATH=$PWD .venv/bin/python probes/entry20b.py
```

## 14ai. `attrs` is 127 rows/min, `viewpoint` is a constant, and entry 8's cut is dead (2026-09-07)

Three questions that were all "waiting for the card back" and none of which
needed it. The pipeline was up throughout; every number here is CPU, SQL, or a
log file.

#### The caption-only prompt is 2.04x, and nobody had read the log

Entry 30 shipped `attrs.FIELDS_CAPTION` on 2026-09-06 and closed with "whether
that is also faster is **unmeasured** - it needs the card back". It did not: the
stage had been running the new prompt for eighty minutes and the chunk lines
answer it. 39 consecutive chunks, median gap **121s for 256 rows**:

| | calls/min | source |
|---|---|---|
| ten-field prompt, `-np 6` | 62.25 | § 14g |
| caption-only prompt, same config | **127** | 39 chunks, 2026-09-07 |

`nvidia-smi` alongside: **100% utilisation, 192.23W of a 200W cap, 11,159MiB of
12GB.** The card is saturated, so this is a ceiling and not a scheduler
artifact - the check CLAUDE.md requires before a rate is a measurement, and the
one that found § 14f's 45%/135W.

**The status page said 85/min and it was not wrong, it was averaged.** That
window had `artist-focus`, `embed-text` and `align` draining 194k-258k rows
each alongside `attrs`; once they hit zero the same counter reads 137/min. A
stage's rate taken while three others share its lane is the *scheduler's*
number, which is § 10c's lesson pointed the other way.

Corpus consequence: 628,222 pending is **3.44 days**, not the 5.4 every entry on
the file was quoting.

#### § 12c re-run: the tier split is unchanged, for a reason that is not stability

Entry 8 is priced on the share of the pending set where the merge is a no-op.
§ 12c measured 58.0% over 484,593 rows; entry 31 has since added 192,128 lpc
cells whose tier nobody had asked. 20 seconds of CPU:

| tier | rows | share |
|---|---|---|
| 0 - merge worth +0.111 [+0.065, +0.155] (§ 12b) | 265,246 | 42.2% |
| >=1 - merge worth +0.023 [-0.034, +0.079] | **362,976** | **57.8%** |

**57.8% against 58.0% is a coincidence and reading it as stability would be
wrong.** The composition moved hard underneath it: `hf:lpc-4view` is 192,513
rows at **21.3% tier >=1**, and `reddit:PixelArt` is 251,747 at **84.7%**. Two
large blocks pulling opposite ways landed on the old number.

At 127 rows/min the cut is **1.98 days of the 3.44**.

#### The probes: one ships, and the other is `medium` again

§ 14af closed by saying its thresholds were fitted on 92 images and "have to be
re-measured on the corpus's own confidence distribution before a pass writes
422k rows". Both of its conclusions changed when they were.

**The corpus is less confident than the key.** Mean confidence 0.710 over
1,037,369 rows; at 60% coverage the corpus threshold is 0.681 where the key said
0.704. A coverage transfers between the two distributions because it is a rank;
a threshold does not, and using the key's would have written a different set.

**`outline`, swept against those confidences:**

| cov | thr | precision on key | 95% CI | rows | answered classes |
|---|---|---|---|---|---|
| 1.00 | 0.500 | 0.764 | [0.662, 0.848] | 1,037,369 | 0.33 / 0.67 |
| 0.75 | 0.614 | 0.821 | [0.708, 0.904] | 778,027 | 0.28 / 0.72 |
| **0.60** | **0.681** | **0.830** | **[0.702, 0.919]** | **622,421** | 0.26 / 0.74 |
| 0.50 | 0.723 | 0.795 | [0.647, 0.902] | 518,685 | 0.24 / 0.76 |
| 0.25 | 0.803 | 0.727 | [0.498, 0.893] | 259,343 | 0.10 / 0.90 |

The maximum is at 0.60 and it falls away on both sides, so this is a peak and
not a corner of a plateau. **It is not § 14af's 0.891 at cov 0.50** - that came
back 0.795 here. The bar is 0.86 (§ 14ab), so `outline` sits *at* it within CI
rather than above it, and the CI is 22 points wide because the key is 89 rows.
Shipped anyway: 622,421 rows in `image_probes`, an absent row where it declines.

**`viewpoint` does not ship, and the reason is not its precision.** Its
precision does climb exactly as § 14af said - 0.662 at full coverage to 0.853 at
half. But the rows abstention keeps are not the confident ones, they are the
**flat** ones:

| cov | precision on key | answered classes on the corpus |
|---|---|---|
| 1.00 | 0.662 | flat 0.92, side view 0.02, three-quarter 0.06 |
| 0.75 | 0.765 | flat 0.99, three-quarter 0.01 |
| 0.60 | 0.829 | **flat 1.00** |
| 0.25 | 0.824 | **flat 1.00** |

At the operating point that makes it look shippable the column states one value
for every row it states anything about. **That is `medium`'s failure exactly**
(99.1% one value, § 12d) and a constant conditions nothing. § 14af could not see
it because it scored precision on 68 key rows and never asked what the corpus
was answered - the same shape as § 14u, where a scorer separated classes by
construction and the pooled number hid it.

So of the four SEEN attributes: `outline` ships marginally, `viewpoint` is a
constant, and `edges` and `dither` are below chance on every backbone (§ 14ad).
**One of four, not two.**

#### Entry 8's last blocker, and it kills the entry

Entry 8 was down to one unmeasured thing: `embed-text` embeds the `merged`
caption, so a skipped row carries a captioner's raw text into `emb_text`. Free
to ask, because `align` already stores cos(image, caption) per source - only
cos(image, merged) was missing, and that is one text forward through
`align.phrase` and `align.MODEL`, so the two cosines differ *only* in the text.

**Two runs were thrown away for the same bug in different clothes**, and it is
the § 12d/§ 14ah failure a third time. `ORDER BY i.id` returned 3,279 rows of
which **100% had `dataset` as their top caption**. Hash-ordered, the sample was
**79% `hf:lpc-4view`**. Both pooled to a confident wrong answer:

| sample | n | merged - top single | reading |
|---|---|---|---|
| by id (all `dataset`-topped) | 3,279 | **+0.0033** [+0.0024, +0.0043] | wrong population |
| hash-ordered (79% lpc) | 4,000 | **-0.0077** [-0.0089, -0.0064] | wrong population |
| `hf:lpc-4view` alone | 3,163 | -0.0135 | the merge *hurts* here |
| **`reddit:PixelArt` alone** | **83** | **+0.0146 [+0.0074, +0.0222]** | the cut's real population |

The pooled sign flips with the mix, and the two blocks pull opposite ways.
`reddit:PixelArt` is **213,253 of the 362,976 rows the cut would take (58.8%)**,
and there the merge *improves* the text vector by +0.0146, wilcoxon p=3e-04,
better on 68.7% of rows. Every non-lpc source agrees in sign: `opengameart`
+0.0300, `itch` +0.0254, `IndieDev` +0.0245, `freepixel` +0.0253.

**On § 14s's scale that is not small.** ±0.005 cos was ruled equivalent there
and stated as a thirteenth of what a *wrong subject* costs, so a wrong subject
is ~0.065 and **+0.0146 is 22% of one.** Entry 8 traded that against 1.98 days
of card on the strength of a subject metric that could not resolve it
(+0.023, CI through zero). The text vector can, and it says the merge is doing
work on the rows the cut was aimed at. **The cut is not taken and entry 8 is
deleted.**

The one block where the measurement backs a skip is `hf:lpc-4view`: 40,955 tier
>=1 rows at -0.0135, which is **0.22 days**. Not worth a predicate.

**The n=83 is the whole population, not a sample of it.** Only 83
`reddit:PixelArt` rows have a merged caption at all, because `attrs` has 251,747
of them still pending - so this number cannot be enlarged without running the
pass the entry wanted to cut. It is a bound taken at the only place it could be
taken, and both it and § 12b point the same way.

Repro:

```bash
grep -h "\[gpu\] attrs" logs/*.log | tail -40      # the rate, and nvidia-smi beside it
env PYTHONPATH=$PWD .venv/bin/python probes/tier_now.py
env PYTHONPATH=$PWD .venv/bin/python probes/probe_sweep.py outline viewpoint
taskset -c 8-19 env PAD_DEVICE=cpu PYTHONPATH=$PWD .venv/bin/python \
    probes/entry8_text.py 3000 reddit:PixelArt
.venv/bin/python -m pad probe --dry
```

## 14cc. The stack was updated end to end, and neither half paid: llama.cpp is 2.7% slower, the venv is flat (2026-09-10)

Two upgrades priced on the same card window, both with a fallback kept: 76
commits of llama.cpp, and every Python dependency to its newest release.

**The serving build was never the 299-behind one.** `git rev-list --count` in
`/home/juli/llama.cpp` says 299 because that repo was retired at § 14q;
`scripts/llama-server-logged.sh` has pointed at `/home/juli/llama.cpp-head`
since, which was 427291b and **76** behind. It also already carries the
`qwen3.8` arch — `qwen-heavy` serves a Qwen3.8-27B with an mmproj today — so
nothing was blocked on a rebuild for architecture support.

**The rebuild is a regression.** `build-new` at e5a8d43 (build 376) against
`build` at 427291b (build 300), same flags, 300 rows of `pad attrs` each
through a hand-started `llama-server` on 8091 with the config's own qwen3-vl
flags (`-ngl 99 -np 6 --kv-unified -c 12288 --cache-ram 0`, `taskset -c 0-7`):

| | prompt t/s (median) | gen t/s (median) | wall |
|---|---|---|---|
| 427291b | 2772.6 | **26.44** | 300 rows in 124s = 145.2 rows/min |
| e5a8d43 | 2755.5 | **25.72** | 300 rows in 131s = 137.4 rows/min |

Generation is **-2.7% [-4.3%, -0.8%]**, bootstrapped over the 300 per-request
`print_timing` lines, and the CI excludes zero. The wall-clock gap is larger
than that because the two draws differ in prompt length (median 394 vs 420
tokens), so it is read within bands instead: **-3.2% in 350-450 tokens**, which
is 75% of attrs traffic, and +0.8% in the 600+ tail, where n is 50.

So the live binary stays 427291b. `build-new` is left in place, built and
tested, because the switch is one line in the wrapper the day an architecture
we want lands upstream — and because a rebuild is 40 minutes that nobody should
pay twice. The only build failure was the optional web-UI tarball (`dist.tar.gz
from b376`), which the API path does not use.

**The dependency upgrade is free and it is also nothing.** torch 2.13.0 ->
2.14.0, transformers 5.15.1 -> 5.17.0, triton 3.7.1 -> 3.8.0, torchvision,
accelerate, timm, huggingface-hub, numpy and the whole `nvidia-*` set. 184
offline tests pass. `probes/embedrate.py`, two runs per stack:

| stack | `embed-image` | full re-embed |
|---|---|---|
| torch 2.13.0 / transformers 5.15.1 | 56.9, 56.7 img/s | 5.79 h |
| torch 2.14.0 / transformers 5.17.0 | 57.1, 57.0 img/s | 5.76 h |

**+0.4%, against a within-stack spread of 0.2%** — three minutes off a 5.8-hour
pass, i.e. nothing, and a seventh of what a *wrong* llama-swap flag was worth on
the caption server on this same scale (85 -> 200 img/min, § 14f). The card sat
at 88% and 173-174 W in every run, so this is a rate with its utilisation
beside it and not a hidden CPU stall. The first reading of the old stack was
56.1 and it was the cold one; two runs per stack is what made the 1.8% it
implied disappear.

The upgrade is kept anyway, because it is **vector-identical**, which is the
only thing that could have made it expensive. `probes/depshift.py` re-encodes
256 corpus images through SigLIP2 on each stack and compares:
**min cosine 1.000000** over 256 images, p50 1.000000. Had it moved, five
thresholds calibrated on `emb_image` (`notpix`, `dupes`, the outlier scores,
sheetness, `align.GATE`) would have moved with it, silently, with no error
anywhere — which is why that probe runs before the decision and not after.

Fallbacks, both kept: `/home/juli/llama.cpp-head/build` is the live 427291b
build (its `RUNPATH` is an absolute path into `build/bin`, so a *copy* of that
directory is not a fallback — it would load whatever libraries end up at the
original path, and one was made and deleted for exactly that reason), and
`/home/juli/.venv-pad-bak-torch213` is a working torch-2.13 venv that runs
in place (`/home/juli/.venv-pad-bak-torch213/bin/python probes/embedrate.py`)
without being moved back over `.venv`.

## § 14dd — `dither` and `aa` were paying for the same decode twice (2026-09-14)

Both scores are a local relation between neighbouring pixels of one file:
`dither` counts 2x2 near-colour checkerboards, `aa` counts pixels blended
between their two opposite neighbours. As two stages each did its own
`Image.open` + `convert("RGB")` + NEAREST downscale, and the decode is the
whole cost - the arithmetic is one numpy pass over an array that is already in
memory.

`probes/pixels_decode.py`, uniform samples of live images, cores 8-19 with the
pipeline up:

| n | separate | one decode | |
|---|---|---|---|
| 400 | 29.8 ms/img | 22.0 ms/img | **1.35x** |
| 200 | 38.9 ms/img | 27.2 ms/img | **1.43x** |

The spread between the two draws is the sample, not the change: the cost is
dominated by whichever big sheets a draw happens to contain, which is also why
the per-image figures are far above the 8.6ms and 9.6ms § 14al and § 14at
measured on their own caps. Over 689,529 live rows this is ~5.7h against ~4.2h
single-process.

**It answers identically, and that was checked rather than argued**: max
|difference| **0.0** on both columns over 120 images. Nothing about the
measurement moved - the two caps stay where they were calibrated (aa 512,
dither 1200), because `features.small` downscales the one decoded array twice
and a second NEAREST resize of an in-memory array is free beside a second file
decode.

Shipped as the `pixels` stage (`pad/pixels.py`); `dither.py` and `aa.py` keep
the scoring functions, since that is where their rejected alternatives are
written down. The generalisation is the point: two stages over the same file
that each decode it are one stage, and the ratio is however much of them is
the decode.

## § 14de — `notpix` was a second pass for a number `medium` already had (2026-09-14)

`medium._x` builds `V @ PROMPTS.T` over the stored SigLIP2 vectors, and
`medium.prompts()` opens with `notpix.PIXEL` (9 phrases) then
`notpix.NOT_PIXEL` (15), in order. So `max` over columns 9:24 minus `max` over
0:9 **is** `notpix.score_vectors` - `medium.evaluate` had been slicing exactly
that to report its zero-shot baseline. Two GPU stages, one number.

`probes/notpix_merge.py`, n=3,000 rows both stages had already answered:

| | max \|difference\| | p50 | over 1e-3 |
|---|---|---|---|
| `medium.notpix_of` vs `notpix.score_vectors` **run now** | **1.2e-07** | 2.2e-08 | 0.0% |
| `notpix.score_vectors` run now vs **stored `stats.notpix`** | **0.064** | 7.5e-05 | 28.5% |

The first row is float32 epsilon: the same arithmetic on the same floats. The
`notpix` stage left `STAGES` on the strength of it and `medium.score` writes
`stats.notpix` in the chunk it already had the number in. `pad notpix` stays a
command, for a store with no round to score with. Saved: one text-tower load
and ~45 min of card a corpus pass.

**The second row is the finding, and it was not what the probe was looking
for.** `stats.notpix` is stale on more than a quarter of the corpus, by up to
0.064 - more than `notpix.FLOOR` (0.049) itself, on a [-0.11, +0.08] scale.
`emb_image` was re-embedded as one encoder on 2026-09-05 (§ 14l, § 14y) and
nothing cleared this column, whose pending set is `notpix IS NULL`: a row
scored before the re-embed keeps a score read off the two-encoder mixture and
can never re-pend. `clean` does not have this problem - it deletes the whole
`stats` row when it rewrites a file - so the hole is specific to a pass that
rewrites an *input* to a stage without touching the stage's output.

**The general form is worth writing down**: "pending is a query over the
columns this stage writes" is only resumable while the stage's *inputs* are
immutable. A pass that rewrites a stored vector must clear every column
computed from it, in the same edit, the way `clean` clears `stats`, `align`
and `dupes.cos`. Merging the stage into `medium` repairs this instance for
free - every round rescores the whole corpus - and `pad notpix --redo` is the
same repair on demand. **Run, 2026-09-14**: 689,530 rows on cores 8-19 with
`PAD_DEVICE=cpu`, ~10 minutes beside a stopped pipeline, and the same probe
then reads `fresh vs stored` at max **1.0e-07**, p50 **0**.

## 14dj. Entry 15: literals first is 1.12x and names more subjects; dropping the schema is 1.19x and does not (2026-09-15)

`probes/attrs_arms.py`, three arms over the 648 `opus` subjects, all blind, the
pipeline's qwen3-vl entry at `attrs.PARALLEL` = 6, 12 warm-up calls unscored,
arms run back to back on an otherwise idle card; subj@12 paired by image
against base. Prefill/decode off llama-server's `print_timing` lines.

| arm | subj@12 | vs base | calls/min | card | prompt tok/call | decode tok/call |
|---|---|---|---|---|---|---|
| base (the old `attrs.PROMPT`, JSON schema) | 0.529 | - | 126.5 | 92% 193W | 762 | 58 |
| **order** (literals first, interpolations last) | **0.552** | **+0.023 [+0.006, +0.042]** | **141.3** | 95% 195W | **502** | 66 |
| plain (no JSON block, no schema) | 0.519 | -0.011 [-0.028, +0.005] | 150.5 | 95% 197W | 753 | 44 |

base's 126.5 reproduces § 14ai's 127, so the rows compare with it.

* **order is adopted** (`attrs.PROMPT`, 2026-09-15): 260 of 762 prompt tokens a
  call were a prefix the slot could reuse once the per-image text moved behind
  it - § 14c's 21% priced it on the old model, this is 34% of the prompt - and
  subject accuracy did not pay for it, it rose. The likely reason is that the
  trust order and the facts now sit next to the captions they rank, but that
  is a reading, not a measurement. Prefill throughput is flat (2,896 against
  2,919 tok/s), so the 1.12x is all tokens not sent.
* **plain is not adopted**: the schema split's ceiling was put at ~1.4x and
  measures 1.19x, for a subject change whose interval reaches -0.028 - a quarter
  of what the merge earns on the rows that keep it (+0.111, § 12b). The
  constrained decode costs 14 tokens a call, not a third of the call.
* The `tok/s/slot` the run printed (4-5) was the per-stream rate divided by
  `PARALLEL` a second time; the per-stream decode is ~24-30 tok/s. The line is
  fixed in the probe; nothing else read it.

## 14dp. Entries 59 and 60: the medium gate retired on its cards, and what each scraper yields (2026-09-15)

**The gate (entry 59).** The 110 `v2:gate` cards, dealt uniform over what
`medium.GATE` held back at 03:02, were answered as 104 not pixel art, 0 pixel
art, 4 `unclear` and 2 not reached (40 3d render, 35 UI or text, 16
photograph, 10 vector, 3 screenshot). The exact 95% lower bound on the
not-pixel-art share is **0.965 against `suspects.BAR` 0.95**, so
`pad medium --retire-gate --apply` retired **16,439** under
`medium:v2:gate, 104/104 gate cards not pixel art`. It retired no more than
that, on purpose: by the time it ran, 20,258 were held back, and 4,088 had
arrived after the deal (2,030 gamedevscreens and 1,461 IndieDev from Arctic
Shift, 137 Spriters, 118 r/PixelArt). Another 60 had been re-scored. None of
those could have drawn a card, so `retire_gate` now takes only images
ingested and scored before the cohort was dealt
(`tests/test_medium_gate.py`). Those later arrivals stay a skip until a
later deal covers them.

**Yield (entry 60)**, the first read of `pad status`'s new scrapers section,
over the 24h to 20:30:

| source | landed/h | gate passes | gated/h | urls not landed |
|---|---|---|---|---|
| spriters | 3,939 | 100% | 3,922 | 12,583 |
| pixeljoint | 2,107 | 100% | 2,107 | 152 |
| reddit:IndieDev | 1,426 | 67% | 954 | 4,536 |
| reddit:PixelArt | 1,143 | 99% | 1,133 | 3,504 |
| reddit:gamedevscreens | 477 | 74% | 354 | 1,391 |
| pixilart | 384 | 100% | 384 | 7,119 |

Every source clears the 100-gated-images-an-hour bar. The Arctic subs crawled
in the last hours (aseprite 5,776/h, PixelArtTutorials, pico8, gbstudio) are
not scored by `medium` yet. Spriters' failures are its png-then-gif guesses:
each asset asks both, and one of the two 404s by design. There were no real
rate limits: every "429" and "403" grepped from the logs and the flaresolverr
container was part of an asset id or a page number.

Pixilart is the weak one, for two reasons:
* **The listing repeats.** 27,921 `popular` pages walked gave 7,067 distinct
  urls, a quarter of a page new, steady from page 10 to page 27,929. At
  29 pages a minute through flaresolverr that is the whole 384/h.
* **Its "not landed" count was a bookkeeping artefact.** Of 2,000 sampled
  `seen` rows, 1,836 had image_id NULL for a file that *is* an images row. A
  repeat within the workers' read-ahead downloaded the artwork twice, and the
  second INSERT OR REPLACE overwrote the id. `harvest` now skips a url
  already in flight, which also halves those CDN requests.

**What changed for robustness**, to be read in the same table from here on:
* A 429 or 503, or the fifth 403 in a row from one host, cools the *host*.
  Every worker waits Retry-After, or 30s doubling to 15 min; before, each
  request slept 3s/6s while the other workers kept going.
* A host that has answered 100 times waits a limit out instead of recording
  the url as failed. A stranger's host still gives up after `retries`.
* flaresolverr's 200 wraps the site's own status, so a rate limit there used
  to read as an empty Pixilart page, and ten of them ended the listing with
  exit 0, which run-all.sh does not restart. The status is now read off the
  solution.
* Pixeljoint marked a page walked on *any* error, so a timeout lost the
  artwork for good. Only a 404/410 is walked now.
* `pad scrape` logs failures by kind on every progress line
  (`failed {404: 12, ...}`), and `pad status` prints each log's last one.
* Timeouts: 15s per phase for images, 20s for pages, 120s for flaresolverr.

## 14dq. Entry 61: nothing a scraper fails on is lost, zips land, Pixilart 3.0x (2026-09-15)

**Transient failures.** `seen` recorded a timeout like a 404, and `harvest`
never asks a url `seen` holds, so every non-answer was lost for good. `seen` now
carries `err` (a status code or the exception's class), `item` (the walk's own
record, title and all) and `tries`. `pad scrape retry`, its own daily job, asks
again what is not an answer (404, 410, `NoImage`), a day after the last ask, up
to `RETRY_TRIES` 3 asks. A dead-host skip makes no request and is not counted.
Rows from before the column were backfilled from every `!!` line in
`logs/pad-scrape*.log*`: 90,335 logged urls, 89,586 of them 404/410, **749**
not (344 dead-host skips, 152 DNS failures, 80 `No space left on device`,
55 403, 33 401, 13 500). Its first pass asked the 671 that were a day old;
the old reddit hosts it asked are still dead.

**Zips.** Spriters' misses were mostly archives (26 of 30 sampled). An archive
now lands member by member, `sha1(url)!member` on disk and `member` in the
meta. In the first 5 minutes of `spriters-recheck`, **188 archives landed
28,029 images, ~149 each**, 3 KB on average; 1,659 were rejected at ingest
(too small or blank). About 11.5k assets remain to recheck, so if that ratio
holds this is **up to ~1.5M images**, twice the live corpus. That is ~5 GB of
disk, 269 GB free. It is also a pipeline backlog: at `embed-image`'s 61.5 img/s
(§ 14v) it is ~7h of card before the gate, split and suspects see it. What is
not pixel art, a copy or a frame is left to those stages (owner, 2026-09-15).

**Pixilart.** Cloudflare refuses flaresolverr's `cf_clearance` from httpx, but
curl_cffi impersonating Chrome carries the same cookie: 5 of 5 API pages at
0.17s, against 0.85s through flaresolverr behind a 2.0s throttle. Images come
from Cloudflare's cache (`cf-cache-status: HIT`, a year's max-age), so the CDN
throttle went 0.3s -> 0.1s and the API is held to 1.0s a page, 8 workers.
Over a 4.0-minute window: **598 images/min at 55 pages/min**, against 197/min
over the 7 minutes before (1,384), which is **3.0x**, with 0 cool-downs and
11 failures of 2,401. At ~45% of ids public, the 33.5M ids are ~15M artworks,
~17 days of walk rather than ~52.

## 14dr. Entries 62 and 63: the pipeline for a 10k images/min scrape (2026-09-16)

The Spriters zips (§ 14dq) turned the scrape into ~10,000 images/min, and the
pipeline was built for a trickle. Nothing here is a model change; it is where
the machine was idle and why.

**Where the time went.** One CPU lane means one CPU stage at a time, so `clean`
held it and everything behind it starved: `stats` 117k pending, `sign` 167k,
`pixels` 227k, `split` 212k, `arrival` and `suspects` 110k each - and the last
three are the captioners' `GATE`, so no image could be captioned at all. The
machine read **55% idle across 20 cores** while that was true, and
`nvidia-smi dmon` had the card at **0% in 7 of 20 samples**.

**Four lanes, and turns inside two of them.** `cpu` (`clean`), `measure`
(`stats`, `sign`, `pixels`), `vec` (`split`, `arrival`, `suspects`, `medium`)
and `gpu`. Cheap-first inside a lane starves whatever is below a stage that is
fed forever, so `measure` and `vec` take turns instead (`pipeline.ROUND_ROBIN`);
the GPU lane keeps strict priority, where an alternation is a model swap
(§ 10b). Over a 16.8-minute window the three `measure` stages took 22,528 rows
each - the same number, which is what a turn is.

**`medium` was never a GPU stage.** `medium.predict` is `V @ prompts.T`, a
LightGBM booster and a logistic head, all numpy over vectors read out of
sqlite; the text tower was paid for when the round was frozen. It sat behind
`embed-image` on the GPU lane and so never ran (167,680 pending), while being
the third of the gate's three checks. It is one of `vec`'s turns now.

**The card was hidden from itself** (entry 62). `step()` dropped every
card-hungry stage while `gpu_busy()`, including when the busy card was our own
llama-swap model - so `_evict_llm`, which exists to take it back, was never
reached. 2026-09-15: `embed-image` and the gate behind it sat from 10:10 to a
23:17 restart. `step` now skips that filter when `_llm_resident`.

**Per-image costs**, single core, measured on live rows (`clean` on a random
pending sample, the rest on 400 recent cleaned):

| stage | before | after | what changed |
|---|---|---|---|
| `clean` | 72.9ms | — | PNG encode is 12.3ms of it (entry 64) |
| `stats` | 93.8ms | **45.8ms** | OpenCV's 3x3 median (13.8ms -> 0.29ms an image) and elementwise channel max/min (3.6 -> 0.9ms) |
| `pixels` | 8.2ms | — | |
| `sign` | 3.2ms | — | |
| `split` | 9.6ms | — | |
| `embed-image` prep | — | 5.9ms | |

`stats` is **2.05x** and its output is **identical on 307 images** - 300 random
live rows and 7 edge shapes (1x1, 1x7, 2x2, 3x1, 5x2, 200x1, 193x400) - because
scipy's `reflect` border at width 1 *is* OpenCV's replicate, and max is max.

**`embed-image` was never card-bound.** With the pipeline stopped, 1,500 live
images through `image_batches`: 4 prep threads **47.1 img/s**, 8 **60.1**, 12
60.0, 16 59.6 (8 repeated: 60.3). The default was 4. At 8 the prefetch queue is
halved to `ahead=1`, because `prepare` allows 2048x2048 (12.6 MB an image) and
`workers * 2 * 32` was 512 decoded images held for a card that takes one batch
at a time.

**The pool.** 6 workers pinned at 94% each with 12 cores idle; 14 now
(`PAD_CLEAN_WORKERS`), at `nice 5` so the desktop, the scrapers and
llama-server win any contest. Each worker also gets
`OMP/OPENBLAS/OPENCV_FOR_THREADS_NUM=1`: a job is one image, so those pools were
oversubscription - 39 threads a worker - and their stacks and buffers count
against the 4 GB `RLIMIT_DATA`. Unset, 13 of 14 workers **segfaulted inside
`import cv2`** in the first minute, one logging OpenBLAS's `pthread_create
failed ... Resource temporarily unavailable`; a bare worker could not allocate
3.3 GB under its 4 GB cap, and with the three set it could.

**After**, over 16.8 minutes with every lane running:

| | before | after |
|---|---|---|
| CPU idle | 55% | **6.6%** |
| card idle samples | 7 of 20 | **8 of 30** |
| `clean` | 5,685/min | 7,916/min |
| `stats` | starved | 1,340/min |
| `sign` / `pixels` | starved (0) | 1,340/min each |
| `arrival` / `medium` | starved (0) | 609/min each |
| `suspects` | starved (110k pending) | drained to **0** |
| captioners | 0 pending, gate shut | **19,155** pending |

The scope's ceiling went 32G -> 64G (owner) on what the lanes hold: at 48G
`memory.events max` counted **2,733** hits in 25 minutes, all reclaim of page
cache, no oom-kill; at 64G it is 0, with 21.9 GB anon and 14.6 GB of cache. The
parent is what holds it - the 14 workers are 5.2 GB between them.

