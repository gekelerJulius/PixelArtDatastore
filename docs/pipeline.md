# The pad pipeline

`pad run` walks a fixed list of stages (`pad/pipeline.py:STAGES`) and always
runs the cheapest one that still has work. There is no queue and no daemon:
"what needs doing" is a predicate over a stamp each stage writes
(`pg.PENDING`, one partial index apiece), so
the whole thing is restartable and crash-safe by construction — kill it
mid-chunk and the next start picks up exactly where it was.

**One stage is one file under [pipeline/](pipeline/).** This file is the order, the lanes and the scheduling; a stage's
own page is what it does and why it sits there.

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
  resource, so they run in parallel, each with its own connection - as four
  threads under a bare `pad run` (`lanes()`), and as four processes,
  `pad run --lane X` apiece, the way `run-all.sh` starts them: the lanes are
  Python between their library calls, and one GIL held `embed-image` to 46.8
  img/s with the card at 77% against 52.3 at 88% as its own process
  (docs/measured/throughput.md § 14hp). Serially, half the machine sat idle either way: `clean`
  alone needs ~50% of wall time to keep up with the scraper, and the card sat
  out every minute of it. The CPU half is three lanes of its own - `cpu`
  (`clean`), `measure` (`sign`, `measure`) and `vec` (`split`, `arrival`,
  `medium`, `reject`, `scene` - the five that read the image's stored vector and need
  no card) - because
  one lane is one stage at a time, and a scraping burst parked the whole gate
  behind `clean` with the machine 55% idle (docs/measured/throughput.md
  § 14dr). `cpu` and `measure` share one 14-worker pool. `measure` and `vec`
  are round-robin (`ROUND_ROBIN`): cheap-first inside them let one stage's
  backlog hold the lane against the others the captioners' `GATE` waits on.
  The GPU lane is strict priority.

## The stages

In `pad/pipeline.py:STAGES` order, which is the order they are tried in:

| # | Stage | Lane | Pending when (`pg.PENDING`, on live rows) | Runner |
|---|-------|------|--------------|--------|
| 1 | `clean` | cpu | `clean_path IS NULL` | `clean.run` |
| 2b | `sign` | measure | cleaned, `shape_sha IS NULL` | `variants.fill` + `attach` |
| 2 | `measure` | measure | cleaned, `measured_at IS NULL` | `pixels.run` |
| 3 | `embed-image` | GPU | cleaned, `embedded_at IS NULL` | `embed.run_images("siglip2")` |
| 4 | `split` | vec | embedded, `sheet IS NULL` | `groups.run` (detects, never cuts) |
| 4b | `arrival` | vec | signed, embedded, `arrival_at IS NULL` | `dupes.arrive` |
| 6 | `medium` | vec | embedded, `medium_at IS NULL` | `medium.run` (writes `image_stats.notpix` and `pix_conf` too) |
| 6b | `reject` | vec | embedded, measured, `reject_at IS NULL` | `reject.run` (P(bad); retires over the cut) |
| 6s | `scene` | vec | embedded, `scene_p IS NULL` | `bg.scene_run` (P(scene) on the frozen head, § 14hw) |
| 6n | `noun-tags` | vec | embedded, `nountag_at IS NULL` | `nouns.tag_run` (`content_tags`' tag arm off the stored vector, source `nouns:v1`, § 14jd) |
| 6c | `caption-qwen3-vl` | GPU | cleaned, `cap_qwen_at IS NULL`, `scene_p >= 0.5`, **passes `GATE`**; scene rows only, likeliest first (docs/measured/captioners.md § 14hv); Qwen3-VL-4B since 2026-10-16 18:10 UTC (§ 14ja) | `caption.run` |
| 7 | ~~`caption-florence2`~~ | - | retired 2026-10-16 (todo/done/142); `pad caption florence2 --limit n` | `caption.run` |
| 8 | ~~`caption-wd-tagger`~~ | - | retired 2026-10-17 for `noun-tags` (todo/done/143, docs/measured/captioners.md § 14jd); `pad caption wd-tagger --limit n` | `caption.run` |
| 9 | `align` | GPU | embedded, `aligned_at IS NULL` (cleared by every writer of a source) | `align.run` |
| 10 | ~~`embed-text`~~ | - | retired 2026-10-05; `pad embed text` on demand | `embed.run_texts` |
| 11 | `artist-focus` | GPU | `has_meta`, `focus_at IS NULL`, **passes `GATE`** (it waited on the tagger until 2026-10-17, revision 0021); on the 4B since 2026-10-16 | `attrs.focus` |
| 12 | ~~`neighbours`~~ | - | retired 2026-10-16 with `attrs`, its one reader (todo/done/141) | `neighbors.run` |
| 13 | ~~`attrs`~~ | - | retired 2026-10-16 (todo/done/141): its `merged` caption had no reader on a row with a vector; `pad attrs --limit n` | `attrs.run` |

Within every stage, a suspected duplicate is worked after the originals — see
"Suspected duplicates last" below.

The numbers are stable identifiers cited from the prose and from
`docs/measured/`, so a retired stage's number is not reused and a stage
inserted in the middle takes a letter. They are priority *within* a lane, not a
global sequence: all four lanes run at once. `GATE` (`pg.GATE` plus
`NOT dupes.last()`) is three scalars on the row - `pix_conf` or
`human_medium`, `arrival_at` - and applies to `pg.GATED`. `tier` left it on
2026-10-07 (4c below).

* [1. `clean` — undo lossy damage, recover the native grid](pipeline/1-clean-undo-lossy-damage-recover.md)
* [2. `measure` — one decode, every column of `image_stats`](pipeline/2-measure-one-decode-every-stat.md)
* [2b. `sign` — the two exact signatures, and the family they imply](pipeline/2b-sign-two-exact-signatures-family.md)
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
* [12. `neighbours` — what the artists of the *nearest* images called
  them](pipeline/12-neighbours-artists-nearest-images-called.md)
* [13. `attrs` — reconcile the ensemble into facets](pipeline/13-attrs-reconcile-ensemble-into-facets.md)

## Stages that left the list

Retired rather than reordered, and none deleted anything. `stats` and `pixels`
are `measure` (page 2); `notpix` is folded into `medium` (page 6).

* [2b2. `frames` — one getattr in `features.extract` now](pipeline/2b2-frames-how-many-pictures-actually.md)
* [5. `embed-naflex` — a pass nothing downstream read](pipeline/5-embed-naflex-pass-nothing-downstream.md)
* [14. `caption-joycaption` — a sample wearing a stage's
  clothes](pipeline/14-caption-joycaption-sample-wearing-stage.md)

## Scheduling details worth knowing

**Suspected duplicates last.** Every runner's row selection orders by
`dupes.last()` before its own order: 1 for an image with a `dupe_edges` row
whose keeper is still in the corpus, that today's cosine has not cleared and no
person has called a frame or a different drawing. It is an ORDER BY and never a
WHERE - the rows are worked, just after the originals, so every stage still
reaches zero. There is no chokepoint to put it in (the STAGES SQL is count-only
and each runner selects for itself), so `tests/test_pipeline.py` walks every
runner for it. It replaced retiring on a cosine, which took 417,268
images and was wrong about a third of them (TODO entry 16; docs/measured/duplicates.md
§ 14by, § 14ce, which also prices it: +0.2 to +0.4s on a selection).

**`fits(name)`** — the pipeline shares the card rather than fighting for it or
standing aside from it: a card stage runs when its own peak (`VRAM_MB`, each
figure measured standalone) is free, so a stranger holding 6 GB stopped
`caption-florence2` (since retired) and not `embed-image` (docs/measured/throughput.md § 14hp).
It replaced `gpu_busy()`, one 2.5 GB reserve for every stage, which parked the
whole lane behind anything that size. Our own caching allocator is added back
to the free figure (`util.vram_mb`); otherwise the pipeline would see its own
reserved VRAM as a third party and wait forever for itself. `LLM_ONLY`
(`artist-focus`, `caption-qwen3-vl`) passes whenever llama-swap already holds their model
(`attrs.resident`), for the same reason one step further out: gating them on
the 9 GB they are about to talk to sleeps 60s waiting for it to be unloaded,
then pays to load it again. `RAM_GB` is the same test against
`util.ram_gb()` for the one stage that builds a corpus-sized matrix.

**The three memos below were sized under SQLite**, where a pending probe was
an anti-join scan (0.6s to 8s). Each is a partial-index seek now (under 0.1s,
redesign § 5), so they save less than the figures quoted - but `pending()`
still costs a connection per stage and the logic is unchanged.

**`_has_work`** — the pending-work probe is not free, and the runner then pays
the same selection again (together 21% of the embed stage, under SQLite).
A stage that just completed a *full* chunk demonstrably still had a backlog, so
the probe is skipped until a runner returns less than a chunk. Only ever an
optimistic yes; a stale entry costs one runner call that returns 0 and clears
itself.

**`_at_least`** — the scheduler only needs yes/no, so `LIMIT n` stops the scan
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
but one remains (`artist-focus`; `neighbours` was the other until it was retired, 2026-10-16; see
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

**Short transactions.** Per row or per small batch. Under Postgres a long one
no longer locks the scrapers out, but it pins autovacuum, blocks `CREATE INDEX
CONCURRENTLY`, and is what a deadlock between two lanes rolls back
(`db.commit_retry`).

## Running it

```
pad run                 # all four lanes; a card stage runs when its own peak fits beside whatever else holds the GPU
pad run --lane gpu      # one lane as its own process (run-all.sh starts four of these)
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
