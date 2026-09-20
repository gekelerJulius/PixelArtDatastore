# § 7. A repeated line in the prompt crashed the LLM, and the lane hid it (2026-09-02)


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
