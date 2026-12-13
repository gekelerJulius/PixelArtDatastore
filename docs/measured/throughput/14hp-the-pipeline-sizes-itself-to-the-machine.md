# § 14hp. The pipeline sizes itself to the machine it finds: lanes as processes, a per-stage fit test, and a pool that reads cores and GB (2026-10-09)

`probes/throughput_matrix.py` (one stage standalone, 60s, hogs as strangers)
and whole-pipeline windows of 240-300s after a 90s warm-up, counted off the
`*_at` stamps with `nvidia-smi` sampled every 5s. Every line is in
`logs/throughput-matrix.log`. 8.9M live rows, the scrapers and `browse` up
throughout, `pad-pipeline` stopped. The pipeline windows ran on a backlog of
191k `clean`, 66k `embed-image` and 58k `arrival`, so the vec lane's figures
are how fast it drained what the others fed it, not a ceiling.

## What was wrong

**One GIL across four lanes.** As threads in one process `embed-image` ran
46.8 img/s with the card at 77% and 166 W; as its own process 52.3 at 88% and
186 W, against 57.8 at 91% standalone. `clean` in the same two windows: 47.4
and 60.6 rows/s.

| 300s window | clean | embed-image | card |
|---|---|---|---|
| four threads, one process | 47.4 rows/s | 46.8 img/s | 77%, 166 W |
| four processes (`--lane X`) | **60.6** | **52.3** | 88%, 186 W |

**`arrival`'s faiss search took every core.** 4,096 queries against 9M binary
codes used all 20 cores for 9.9s of a 40.9s call, 6.2 cores averaged over a
backlog. At four threads the same stage is *faster* standalone, 91.6 -> 122.2
rows/s at 0.9 cores, and before the cap the process split above lost: `clean`
29.0 rows/s as processes against 37.0 as threads, because its pool gave way to
a sibling. `arrive`'s corpus load was also 17.3s of `fetchall`, two list
comprehensions and a 9M-entry dict per call; one binary `COPY` into a numpy
record is 5.8s.

**One reserve for every card stage.** `gpu_busy(reserve_mb=2500)` parked the
whole lane behind anything that left less than 2.5 GB, and let
`caption-florence2` start into a card it could not fit. Peaks, standalone:

| stage | img/s | card | torch reserved |
|---|---|---|---|
| `embed-image` | 57.8 | 91%, 191 W | ~3.0 GB (3,549 MB on the card with the desktop's 570) |
| `caption-wd-tagger` | 41.2 | 71%, 155 W | 2,524 MB |
| `caption-florence2`, batch 16 | 11.4 | 93%, 185 W | 8,834 MB |
| batch 8 | 10.0 | 93%, 173 W | 5,090 MB |
| batch 4 | 7.4 | 85%, 150 W | 3,218 MB |
| `align` | 395 rows/s | 22%, 95 W | ~3.4 GB |

## What changed

* `run-all.sh` starts one `pad run --lane X` per lane inside the one scope,
  each in a loop (a single-lane run exits when idle). `status.py` labels them
  `pad-pipeline:gpu` and keeps DUPLICATE for the same lane twice.
* `pipeline.fits(name)` replaces `gpu_busy`: a card stage runs when its own
  peak (`VRAM_MB`) is free, the LLM stages when llama-swap already holds their
  model (`attrs.resident`), and `neighbours` when 20 GB of RAM is. A CUDA OOM
  frees the cache and retries the chunk once.
* `caption.florence` picks 16 / 8 / 4 from `util.vram_mb()` per call.
* `util.imap` keeps no more jobs running than `util.cores()` and
  `util.ram_gb()` allow: idle cores (others' load, our own tree counted back
  in) with a floor of half the pool, and two workers per GB of what is left
  under MemAvailable and the scope's wall.
* `run-all.sh`'s `MemoryMax` is three quarters of MemAvailable at each
  (re)start, between 12G and the old 64G.
* `faiss.omp_set_num_threads(4)` in `dupes.arrive`, and the binary `COPY`.
* `suspects` is out of `pipeline.STAGES` (todo/136 holds the rest).

## The scenarios

Whole pipeline, four processes:

| scenario | clean rows/s | embed-image img/s | card |
|---|---|---|---|
| nothing beside it (~50 GB available) | 60.6 | 52.3 | 88%, 186 W |
| a stranger holding 6 GB of card | 64.5 | 54.3 | 87%, 185 W |
| 12 busy loops | 22.3 | 51.1 | 84%, 177 W |
| 12 busy loops, pool not giving way | 39.3 | 51.5 | 84%, 179 W |
| 20 busy loops | 9.6 | 50.0 | 84%, 174 W |
| 20 GB available, 15G wall, one worker a GB | 17.1 | 53.7 | 78%, 183 W |
| 20 GB available, 15G wall, two workers a GB | **42.8** | 52.9 | 79%, 173 W |

Standalone, beside a stranger on the card: `embed-image` 54.3 img/s at 88%
beside 6 GB; `caption-florence2` 8.0 img/s at 84% beside 4 GB (batch 8) and
6.5 at 82% beside 7 GB (batch 4), where it used to die of CUDA OOM;
`caption-wd-tagger` 39.3 at 66% beside 7 GB. Beside 12 busy loops
`embed-image` is 53.4 at 84%.

RAM, standalone: `clean` 58.1 rows/s with 40 GB available and 66.6 with 20
(65.9 under a 14G wall); `arrival` 124.1 rows/s with 20. The idle-box spread
for `clean` on this probe is 65-81, so 20-50 GB is one population for a single
stage: it is the whole pipeline that feels 20 GB, through the wall. **60 and
85 GB available were not synthesised**: Postgres' 24 GB of shared buffers and
the scrapers leave ~50 on this box, and the running scope's anon is 14.7 GB
(gpu lane 2.0 + 5.4 in six prep workers, vec 1.8, cpu 0.3 + 4.1 in 14 pool
workers), so nothing above 50 is a constraint to measure.

**Giving way on the CPU has a price, and the floor is where it is paid.**
`clean` standalone, 60s cells that include the pool's start:

| beside | no give-way (14 workers) | floor 2 | floor 7 |
|---|---|---|---|
| 12 busy loops | 58.2 rows/s | 26.5 | 38.5 |
| 20 busy loops | 36.8 | 4.8 | 12.4 |

On a full machine there is no idle core to wait for, and the pool's nice 5 is
already what yields. The floor is half the pool, and in the whole pipeline
beside 12 loops giving way is 22.3 rows/s where not giving way is 39.3 - 43%
of `clean` for cores handed to the stranger, with the card lane the same
either way (51.1 and 51.5 img/s, 84%). That is the owner's choice
(2026-10-09: give way, with a floor) and it is one expression in `util.imap`.
The scrapers land ~8 rows/s, so `clean` keeps up in every row of the table.

## Tried and not adopted

* `synchronous_commit=off`: 4.3s of commit per 2,048 `clean` rows gone and the
  rate unchanged, 79.5 against 79.3 rows/s standalone and 32.7 against 29.0 in
  the pipeline, inside the run-to-run spread above. No bound claimed: the
  spread (65-81) is wider than any effect a 5% commit share could have.
* Skipping `clean`'s 16 invalidation statements on a never-touched row: DB
  time 19.2s against 19.8s per chunk. Reverted.
* `clean` at 8 / 14 / 20 workers on an idle box: 73.9 / 68.8-79.5 / 65.3-81.4
  rows/s. The pool size is not what limits it.
* wd-tagger's prep threads, 3 against 6: 41.2 and 41.6 against 39.8 and 43.7
  img/s, card 69-71% either way. Its main thread sits in the forward line for
  54.6s of a 75s run (58.6 img/s of forward, § 14h's figure); the missing 30%
  of the card was not found here. § 14hq found it: the pending select, the
  write and the decode read-ahead, none of them on that line.

## Side effects of measuring

The cells did real stage work, all of it work the pipeline owed. `reject`
retired 197,645 rows over its cut between 13:57 and 17:40 and `arrival` retired proved copies, as they
would have; `pad restore` undoes either. One sweep was pointed at
`clean_path IS NOT NULL` instead of the pending predicate and re-captioned
~2,000 already-captioned low-id rows with florence2 (same model, upserted,
`aligned_at` cleared so `align` re-scores them).
