# § 14dr. Entries 62 and 63: the pipeline for a 10k images/min scrape (2026-09-16)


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
