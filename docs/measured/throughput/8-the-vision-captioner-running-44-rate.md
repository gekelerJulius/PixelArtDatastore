# § 8. The vision captioner was running at 44% of its rate (2026-09-02)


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
