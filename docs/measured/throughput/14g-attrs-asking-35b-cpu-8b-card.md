# § 14g. `attrs` was asking a 35B on the CPU what an 8B on the card could answer (2026-09-04)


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
challengers were downloaded for this and are still at `/home/juli/llm/models/`.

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
