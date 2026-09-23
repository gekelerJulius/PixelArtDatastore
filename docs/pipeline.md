# The pad pipeline

`pad run` walks a fixed list of stages (`pad/pipeline.py:STAGES`) and always
runs the cheapest one that still has work. There is no queue and no daemon:
"what needs doing" is a SQL query over the same columns each stage writes, so
the whole thing is restartable and crash-safe by construction — kill it
mid-chunk and the next start picks up exactly where it was.

**One stage is one file under [pipeline/](pipeline/).** This file is the order, the lanes and the scheduling; a stage's own page is what it does and why it sits there.

The stage list is a **cost** ordering, not a dependency ordering — three stages
write columns that stages above them pend on. [architecture.md](architecture.md)
draws that graph; read it before moving anything.

Three rules govern the order:

* **Cheap first.** A fresh batch of scraped images gets hashed, cleaned,
  embedded and deduplicated before any VLM time is spent on it.
* **Big enough batches.** A stage needs `MIN_BATCH` (64) rows pending to be
  worth its fixed cost (spawning a worker pool, loading a model into VRAM).
  Without this, the scraper's trickle kept `clean` permanently non-empty and,
  being cheapest, it ran forever on chunks of four — 387 of 400 consecutive
  chunks — while 289k images waited to be embedded. A stage below threshold
  never blocks anything: once everything above it is also below threshold, a
  second pass runs whatever has any work at all, which is what drains the tail
  to `idle`. `BATCH_FLOOR` raises that bar for a stage whose real fixed cost is
  a *model swap*: `artist-focus` writes `artist_text` to ~30% of a chunk, which
  puts those rows back into align's per-source pending set, which is over
  `MIN_BATCH` — so align preempted every focus chunk, and each alternation cost
  llama-swap dropping 9 GB and SigLIP2 loading, ~8s against 24s of work. A
  floored stage is also the scheduler's most expensive probe - it sits between
  1 and its floor for a long time, and answers neither "yes" nor "zero" - which
  is why `_empty` below caches "fewer than n" and not just a zero.
* **Four lanes.** CPU stages and GPU stages never contend for the same
  resource, so they run in parallel threads (`lanes()`), each with its own
  sqlite connection. Serially, half the machine sat idle either way: `clean`
  alone needs ~50% of wall time to keep up with the scraper, and the card sat
  out every minute of it. The CPU half is three lanes of its own - `cpu`
  (`clean`), `measure` (`stats`, `sign`, `frames`, `pixels`) and `vec` (`split`,
  `arrival`, `suspects`, the three that read the image's vector) - because
  one lane is one stage at a time, and a scraping burst parked the whole gate
  behind `clean` with the machine 55% idle (docs/measured/throughput.md
  § 14dr). `cpu` and `measure` share one 14-worker pool.

## The stages

In `pad/pipeline.py:STAGES` order, which is the order they are tried in:

| # | Stage | Lane | Pending when | Runner |
|---|-------|------|--------------|--------|
| 1 | `clean` | cpu | `clean_path IS NULL` | `clean.run` |
| 2 | `stats` | measure | cleaned, `stats.noise IS NULL` and not a failure row | `outliers.run` |
| 2b | `sign` | measure | cleaned, `shape_sha IS NULL` | `variants.fill` + `attach` |
| 2b2 | `frames` | measure | `images.n_frames IS NULL` (no other precondition) | `groups.count_frames` |
| 2c | `pixels` | measure | cleaned, `stats.dither` or `stats.aa` NULL | `pixels.run` |
| 3 | `embed-image` | GPU | cleaned, no `emb_image` vector | `embed.run_images("siglip2")` |
| 4 | `split` | vec | `sheet IS NULL`, cleaned **and embedded** | `groups.run` (detects, never cuts) |
| 4b | `arrival` | vec | signed, embedded, no `dupes:arrival` probe | `dupes.arrive` |
| 4c | `suspects` | vec | signed, embedded, has stats, no `suspects:tier` probe | `suspects.tiers` |
| 6 | `medium` | vec | embedded, no `medium:pixel` probe, and some round has scored | `medium.run` (writes `stats.notpix` too) |
| 6b | `reject` | vec | embedded, measured, `reject_at IS NULL` | `reject.run` (P(bad); retires over `CUT` once `ARMED`) |
| 7 | `caption-florence2` | GPU | cleaned, no florence2 caption, **passes `GATE`** | `caption.run` |
| 8 | `caption-wd-tagger` | GPU | cleaned, no wd-tagger caption, **passes `GATE`** | `caption.run` |
| 9 | `align` | GPU | embedded, and some source of it unscored | `align.run` |
| 10 | `embed-text` | GPU | captioned but no `emb_text` | `embed.run_texts` |
| 11 | `artist-focus` | GPU | captioned, no `merged` caption, `artist_text IS NULL` | `attrs.focus` |
| 12 | `neighbours` | GPU | every source below align's `GATE`, no `neighbours` caption | `neighbors.run` |
| 13 | `attrs` | GPU | captioned, no `merged` caption, and **not an inherited family member** | `attrs.run` |

Within every stage, a suspected duplicate is worked after the originals — see
"Suspected duplicates last" below.

5 (`embed-naflex`) and 14 (`caption-joycaption`) are retired — see "Two stages
that left the list" below. The numbers are stable identifiers cited from the
prose and from `docs/measured/README.md`, so the survivors keep theirs.

The lanes interleave, so the numbers are priority *within* a lane, not a
global sequence: `cpu` works 1, `measure` 2, 2b, 2c, `vec` 4, 4b, 4c, 6 and 6b and the
GPU lane 3, 7–13, all at the same time (6, `medium`, is on `vec`: it
reads vectors and needs no card). `sign` is numbered 2b rather than 3
because the numbers here are cited from the prose below and from
`docs/measured/README.md`; a stage inserted in the
middle takes a letter, as the sections in that file do.

* [1. `clean` — undo lossy damage, recover the native grid](pipeline/1-clean-undo-lossy-damage-recover.md)
* [2. `stats` — colour and structure measurements](pipeline/2-stats-colour-structure-measurements.md)
* [2b. `sign` — the two exact signatures, and the family they imply](pipeline/2b-sign-two-exact-signatures-family.md)
* [2b2. `frames` — how many pictures are actually in the file](pipeline/2b2-frames-how-many-pictures-actually.md)
* [2c. `pixels` — the two SEEN attributes arithmetic can answer](pipeline/2c-pixels-two-seen-attributes-arithmetic.md)
* [3. `embed-image` — SigLIP2 vectors](pipeline/3-embed-image-siglip2-vectors.md)
* [4. `split` — detect the grid in sprite sheets. It does not cut](pipeline/4-split-detect-grid-sprite-sheets.md)
* [4b, 4c and `GATE` — what the captioners are not spent on](pipeline/4b-4c-gate-captioners-spent.md)
* [6. `medium` — pixel art, or which kind of not](pipeline/6-medium-pixel-art-or-which.md)
* [6b. `reject` — would a person throw it away](pipeline/6b-reject-would-person-throw-away.md)
* [7. `caption-florence2` — the fast captioner](pipeline/7-caption-florence2-fast-captioner.md)
* [8. `caption-wd-tagger` — the opinion that can say nothing](pipeline/8-caption-wd-tagger-opinion-can.md)
* [9. `align` — does the caption describe the image at all?](pipeline/9-align-caption-describe-image-all.md)
* [10. `embed-text` — description vectors](pipeline/10-embed-text-description-vectors.md)
* [11. `artist-focus` — what the artist said *about the picture*](pipeline/11-artist-focus-artist-said-about.md)
* [12. `neighbours` — what the artists of the *nearest* images called them](pipeline/12-neighbours-artists-nearest-images-called.md)
* [13. `attrs` — reconcile the ensemble into facets](pipeline/13-attrs-reconcile-ensemble-into-facets.md)

## Two stages that left the list

Both are retired rather than reordered, and neither deletes anything: the
vectors and captions they wrote are kept, and re-adding either is one entry in
`STAGES`.

* [5. `embed-naflex` — a pass nothing downstream read](pipeline/5-embed-naflex-pass-nothing-downstream.md)
* [14. `caption-joycaption` — a sample wearing a stage's clothes](pipeline/14-caption-joycaption-sample-wearing-stage.md)

## Scheduling details worth knowing

**Suspected duplicates last.** Every runner's row selection orders by
`dupes.last()` before its own order: 1 for an image with a `dupe_edges` row
whose keeper is still in the corpus, that today's cosine has not cleared and no
person has called a frame or a different drawing. It is an ORDER BY and never a
WHERE - the rows are worked, just after the originals, so every stage still
reaches zero. There is no chokepoint to put it in (the STAGES SQL is count-only
and each runner selects for itself), so `tests/test_pipeline.py` walks the
fourteen runners for it. It replaced retiring on a cosine, which took 417,268
images and was wrong about a third of them (TODO entry 16; docs/measured/duplicates.md
§ 14by, § 14ce, which also prices it: +0.2 to +0.4s on a selection).

**`gpu_busy()`** — the pipeline yields the card rather than fighting for it, so
it can run in the background while the machine is in use. Our own caching
allocator is added back to the free figure; otherwise the pipeline would see its
own reserved VRAM as a third party and wait forever for itself. `LLM_ONLY`
(`artist-focus`, `attrs`) is exempt from the check for the same reason one step
further out: what is holding the card is llama-swap holding the 9 GB model
those two are about to talk to, so gating them on it sleeps 60s waiting for the
model they need to be unloaded, then pays to load it again. `neighbours` is not
exempt — its kNN matmul does want the card.

**`_has_work`** — the pending-work probe is not free: `id NOT IN (SELECT
image_id FROM emb_image)` materialises 400k ids before answering one row (0.6s),
and the runner then pays the same scan again — together 21% of the embed stage.
A stage that just completed a *full* chunk demonstrably still had a backlog, so
the probe is skipped until a runner returns less than a chunk. Only ever an
optimistic yes; a stale entry costs one runner call that returns 0 and clears
itself.

**`_at_least`** — the scheduler only needs yes/no, so `LIMIT n` lets sqlite stop
at n rows instead of walking a 500k-row backlog to the end. The full counts
printed by `pad run` are for humans.

**`_empty` / `EMPTY_TTL`** — and the other half, which is the expensive one.
`LIMIT` only helps a stage that *has* work; an empty one has nothing to stop
at, so it scans the corpus to answer "none". In the state the pipeline is
usually in — the cheap stages caught up, the backlog at the bottom of the list
— that was **7.8s of probing per `step()` on the GPU lane**, 5.8s of it in the
five empty stages it walks past to reach `align`, whose own chunk is ~8s of
work (docs/measured/bookkeeping.md § 10b). A "not enough" answer is now remembered for 60s,
**keyed by the threshold it was asked at**: `step()` probes each stage at
`min_batch` and then again at 1, so a stage holding four rows says no to the
first and yes to the second, and one entry per stage would strand every
stage's tail. Two entries keep both answers without confusing them.

Keyed that way it can cache "fewer than n" and not just a true zero, which is
the case that actually costs: a stage sitting *below its floor* never answers
zero, so it was re-probed every chunk forever. `align` parked at 1,170 pending
under `BATCH_FLOOR` 2048 and its 2.75s probe ran ahead of every `embed-text`
chunk — 4.75s a chunk against the 1.74s the chunk costs, and the same code
standalone runs at 147 rows/s where the pipeline managed 53.8. Keying the memo
took `embed-text` to 87.0 rows/s and the card from 32% to 70% duty
(docs/measured/bookkeeping.md § 10c).

The price is that a stage crossing its threshold is noticed up to `EMPTY_TTL`
late rather than on the next step, which is safe for the reason the TTL exists
at all: work appears in a stage only when another stage commits a chunk, and
that stage is doing useful work while the memo ages. And a TTL rather than
invalidation by dependency, because the stage order is not the dependency
order. `caption-joycaption` was the example — last in the list, writing
captions that four stages above it pend on — and retiring it removes that edge,
but three remain (`split`, `artist-focus`, `neighbours`; see
[architecture.md](architecture.md) § 1), so the TTL stays.

**Errors don't stop the run.** A failing stage is logged and the loop carries on
down the list rather than returning. Returning is what let one unreadable file in
`embed-image` stall every stage below it for nine hours.

**...but a failing stage has to fail promptly.** The LLM stages report a bad row
as data and carry on, which is right for one row and wrong for a dead endpoint:
`attrs.ask` waits out llama-swap's 120s load window before raising, so 256 rows
of an outage is nine hours during which the lane runs nothing else.
`_drain` gives the lane back after 8 consecutive failures — consecutive alone,
because `focus` answers short texts without calling the model and an earlier
success must not buy the outage a whole chunk. docs/measured/throughput.md § 7.

**Per-row commits.** The scraper writes to the same db; a chunk-long write
transaction locks it out past its `busy_timeout`. Both lanes and the scraper
coexist under WAL only because every stage keeps its transactions short.

## Running it

```
pad run                 # both lanes, skips work while the GPU is busy elsewhere
pad run --serial        # one thread, strict cheapest-first across all stages
pad run --once          # a single chunk, then exit
pad run --ignore-busy   # take the GPU even if something else is on it
pad status              # counts, then pending per stage with a rate and ETA
pad status 60           # ...with the rates sampled over a minute instead
```

`tests/test_pipeline.py` asserts the rules that matter: a trickle into a cheap
stage must not preempt a large backlog in an expensive one, the `_has_work`
memo must not outlive the work, a lane must only ever pick up its own stages,
and every stage's pending-work query must be valid SQL — a typo in one would
otherwise only surface hours in, when that stage's turn came.
