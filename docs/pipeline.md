# The pad pipeline

`pad run` walks a fixed list of stages (`pad/pipeline.py:STAGES`) and always
runs the cheapest one that still has work. There is no queue and no daemon:
"what needs doing" is a SQL query over the same columns each stage writes, so
the whole thing is restartable and crash-safe by construction — kill it
mid-chunk and the next start picks up exactly where it was.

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
  to `idle`.
* **Two lanes.** CPU stages and GPU stages never contend for the same
  resource, so they run in parallel threads (`lanes()`), each with its own
  sqlite connection. Serially, half the machine sat idle either way: `clean`
  alone needs ~50% of wall time to keep up with the scraper, and the card sat
  out every minute of it.

## The stages

In `pad/pipeline.py:STAGES` order, which is the order they are tried in:

| # | Stage | Lane | Pending when | Runner |
|---|-------|------|--------------|--------|
| 1 | `clean` | CPU | `clean_path IS NULL` | `clean.run` |
| 2 | `stats` | CPU | cleaned, no `stats` row | `outliers.run` |
| 3 | `embed-image` | GPU | cleaned, no `emb_image` vector | `embed.run_images("siglip2")` |
| 4 | `split` | CPU | `sheet IS NULL`, cleaned **and embedded** | `groups.run` |
| 5 | `embed-naflex` | GPU | cleaned, no `emb_naflex` vector | `embed.run_images("naflex")` |
| 6 | `notpix` | GPU | embedded but `stats.notpix IS NULL` | `notpix.run` |
| 7 | `caption-florence2` | GPU | cleaned, no florence2 caption | `caption.run` |
| 8 | `embed-text` | GPU | captioned but no `emb_text` | `embed.run_texts` |
| 9 | `attrs` | GPU | captioned but `style IS NULL` | `attrs.run` |
| 10 | `caption-joycaption` | GPU | cleaned, no joycaption caption | `caption.run` |

The two lanes interleave, so the numbers are priority *within* a lane, not a
global sequence: the CPU lane works 1, 2, 4 and the GPU lane 3, 5–10, at the
same time.

### 1. `clean` — undo lossy damage, recover the native grid

A 16-colour sprite saved as JPEG comes back with thousands of colours and
ringing on every edge. Pixel art is piecewise constant on a grid, so the
original is recoverable: find the grid, take a per-block **median** (immune to
ringing, unlike a mean), then merge the colour cloud back to its palette. How
hard to merge is read out of the JPEG's own quantization tables — no heuristic
and no metadata needed.

Writes a lossless PNG at native resolution and points `clean_path` at it.
**Everything downstream reads `COALESCE(clean_path, path)`**, which is why
`CLEANED` (`clean_path IS NOT NULL`) is a stated precondition on every GPU
stage: with the two lanes running at once, a row could otherwise be embedded
and captioned from the JPEG-damaged original. Serially that was impossible;
concurrently it is only impossible because the dependency is written down.

It is first because it is cheapest per image and because every later stage
would otherwise measure, embed and caption the damage instead of the artwork.
Unreadable files get `clean_path = path` rather than being retried: a
permanent failure in the cheapest stage would starve everything below it.

### 2. `stats` — colour and structure measurements

Records plain per-image statistics (brightness, contrast, saturation spread,
colour cast, colourfulness, hue concentration, edge density, entropy, …). These
feed the outlier view, which turns each axis into a robust z-score
(median/MAD — a corpus full of oddities would otherwise widen its own yardstick
until nothing looks odd) and sums the deviation past `MILD`. Deliberately not a
max: mildly weird on eight axes deserves review as much as extreme on one.

### 3. `embed-image` — SigLIP2 vectors

The corpus's primary image vector, 1152-d, ~680k of them stored. Sprites are
upscaled nearest-neighbour before the processor sees them: handing a 16×16
sprite straight to a 384px encoder means a 24× bicubic upsample, which turns
every hard edge — i.e. the entire drawing at that size — into a gradient.

First GPU stage because three later stages are built on it: `notpix`, `dupes`
and the outlier scores. Changing the `siglip2` repo would silently invalidate
every stored vector, so challengers are benchmarked under a new name instead.

### 4. `split` — cut sprite sheets into cells

Finds the background lines, keeps the bands whose size matches the modal one
(sheets are often annotated; demanding every band be uniform finds no grid at
all), and extrapolates the pitch to recover cells the mask never revealed. A
sheet cut into 30 sprites is 30 new images to embed and caption, so this has to
happen well before the expensive captioners — and it does.

**Behind `embed-image`, not ahead of it as it used to be.** Deciding whether a
lattice of gutters is a sheet or a banner needs the image's own vector
(`groups.sheetness`): geometry alone split one artwork in twenty, and the
failures are all the same shapes — a nameplate banner, a comic strip, a font
specimen, a poster collage. Geometry now handles anything with a big grid on
its own, and `_weak` hands the 1×N and 2×2 cases to the embedding.

Resumable on `images.sheet`: NULL unexamined, 0 not a sheet (or is a cell of
one), −1 a grid was found but not trusted, n cells cut. The sheet itself stays
in the corpus — "sixteen character portraits in a grid" is a true caption for
it. `pad split --redo` re-examines everything after a detector change, and
`unsplit` takes the cells of a since-rejected sheet back out.

### 5. `embed-naflex` — the second image vector

SigLIP2-NaFlex reads a sprite at its own aspect ratio and retrieves the right
thing measurably more often (see `pad/bench.py`). This is what `pad search`
matches on. `emb_image` stays because the stages above depend on it and it is
already computed corpus-wide.

### 6. `notpix` — "is this actually pixel art?"

Cheap enough to sit right behind the embedders: one text-tower load, then a dot
product per image against vectors that already exist. Score is
`max(cos to a not-pixel-art phrase) − max(cos to a pixel-art phrase)` — photos,
3D screenshots and smooth digital paintings score positive.

A ranking, not a verdict: review the top and pick a cutoff, then `pad reject` on
the column. Deliberately not a classifier — labelled data would beat it, and
there is none. Placed here so a fresh scrape is ranked for review as soon as it
is embedded.

### 7. `caption-florence2` — the fast captioner

The first real VLM pass, and the only captioner most of the corpus has. The
prompt names the subject *before* describing anything else, and never says
"sprite" or "character": the earlier wording primed models to find a character
everywhere — seed pods read as two humanoids, a clock gear train as a face.
Subject accuracy 0.32 → 0.40 on the game-asset eval set, same model, same
images.

### 8. `embed-text` — description vectors

Qwen3-Embedding over the captions, for text-side search. Immediately after the
first captioner because it is cheap and only needs captions to exist.

### 9. `attrs` — reconcile the ensemble into facets

One text model reads every caption for an image plus the deterministic features
(size, colour count, palette, supplied as ground truth it may not contradict)
and emits `caption`, `style`, `perspective`, `objects` as JSON. Rather than
forcing four VLMs to agree on a schema, each writes free text and this stage
resolves them.

Sources are ranked, and the ranking is not arbitrary: **what the artist titled
the piece outranks every model** at saying what the image is. Below that, the
order flips with sprite size — florence2 names small sprites correctly more
often (0.435 vs 0.313), joycaption wins on large ones (0.313 vs 0.287). A small
model reads a small sprite; a big one reads a big one.

### 10. `caption-joycaption` — the sampled second opinion

Last, at ~5s an image. **It will not finish a corpus this size and is not meant
to** — it is a sampled second opinion over whatever the cheap stages have
already covered, taken untitled-first (`UNTITLED_FIRST`), because an image whose
source gave it a title already has the one description that outranks every
model. `pad bench caption` picked it over qwen3-vl:8b, which cost twice as much
and scored worse on every eval set.

## Scheduling details worth knowing

**`gpu_busy()`** — the pipeline yields the card rather than fighting for it, so
it can run in the background while the machine is in use. Our own caching
allocator is added back to the free figure; otherwise the pipeline would see its
own reserved VRAM as a third party and wait forever for itself.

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

**Errors don't stop the run.** A failing stage is logged and the loop carries on
down the list rather than returning. Returning is what let one unreadable file in
`embed-image` stall every stage below it for nine hours.

**Per-row commits.** The scraper writes to the same db; a chunk-long write
transaction locks it out past its `busy_timeout`. Both lanes and the scraper
coexist under WAL only because every stage keeps its transactions short.

## Running it

```
pad run                 # both lanes, skips work while the GPU is busy elsewhere
pad run --serial        # one thread, strict cheapest-first across all stages
pad run --once          # a single chunk, then exit
pad run --ignore-busy   # take the GPU even if something else is on it
pad status 60           # what it is doing, and at what rate
```

`tests/test_pipeline.py` asserts the rules that matter: a trickle into a cheap
stage must not preempt a large backlog in an expensive one, the `_has_work`
memo must not outlive the work, a lane must only ever pick up its own stages,
and every stage's pending-work query must be valid SQL — a typo in one would
otherwise only surface hours in, when that stage's turn came.
