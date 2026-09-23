# § 14s. The abort was fixed upstream sixteen days ago, and the rebuild is worth 27% (2026-09-05)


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
