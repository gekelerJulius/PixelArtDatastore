# § 10c. § 10b's memo only cached zeros, and a floored stage is not zero (2026-09-05)


§ 10b gave `_at_least` a 60s negative memo and measured the GPU lane's probe
cost from 7.8s a step down to ~1.3s. The memo remembered **only a true zero**,
on the argument that `step()` probes each stage twice - at `MIN_BATCH`, then at
1 - and a stage holding ten rows answers no to the first and yes to the second,
so one remembered "no" would strand the tail.

The argument is right and the fix was half of one. A stage with *some* rows and
fewer than it needs never says zero, so it is re-probed every chunk, forever.
`align` is exactly that stage: `BATCH_FLOOR['align']` is 2048 and it sat at
1,170 pending after the re-embed, four places above `embed-text` in the GPU
lane. Timed against the live store, in the order `step()` walks them:

| stage | want | pending | probe |
|---|---|---|---|
| embed-image | 64 | 0 | 1.223s (memoised) |
| embed-naflex | 64 | 0 | 1.219s (memoised) |
| notpix | 64 | 0 | 0.745s (memoised) |
| caption-florence2 | 64 | 0 | 0.958s (memoised) |
| caption-wd-tagger | 64 | 0 | 0.970s (memoised) |
| **align** | **2048** | **1,170** | **2.748s, every chunk** |
| embed-text | 64 | 845,430 | 0.023s → runs |

So every `embed-text` chunk paid 2.75s to be told the same thing about `align`,
against 1.74s of its own work. The same code standalone, six 256-row chunks in
one process with no scheduler around it, ran at **147 rows/s**; in the pipeline
it ran at **53.8**. That gap is the whole of it - `run_texts` was already
clean: 97% of a standalone pass is inside `texts()`, the pending query is 18ms
(it stops early on an index) and `store` plus its commits are 2%.

**The fix is one character of key.** `_empty` is keyed by `(name, n)` rather
than `name`, and the answer cached when `got < n` rather than `got == 0`. The
two-pass probe is preserved exactly, because the second pass asks with `n=1`
and gets its own entry.

| | before | after |
|---|---|---|
| embed-text | 53.8 rows/s (4.75s per 256) | **87.0 rows/s (2.94s per 256)** |
| GPU duty cycle (`nvidia-smi dmon`, 1s means) | 8 of 25s above 50% sm | 14 of 20s |
| 845,414-row pass | 4.4h | **2.7h** |

1.62x, and it is not specific to `embed-text`: any stage below its floor taxes
every cheaper stage the same way, which is why the number moved on a stage that
has no floor of its own.

**What it costs.** A stage that crosses its threshold is noticed up to
`EMPTY_TTL` late instead of on the next step - the trade § 10b already made for
empty stages, extended to short ones, and safe for the same reason: work
appears in a stage only when another stage commits a chunk, and that stage is
doing useful work while the memo ages. Two tests in
`tests/test_pipeline.py` encoded the old immediacy and now clear the memo
where they meant "and a minute passes"; the one they were written to defend
(`test_tail_drains_to_idle`) passes unchanged in substance.

**Still on the floor: 87 against 147.** The rest is the once-a-minute sweep of
the five memoised probes (~5.1s, visible as an 8s chunk a minute) plus the CPU
lane sharing the process. Not chased - the sweep is what keeps a stage that
gains work from waiting forever, and 60s of staleness for 5.1s a minute is the
same trade again.
