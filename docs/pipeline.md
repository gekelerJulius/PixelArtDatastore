# The pad pipeline

`pad run` walks a fixed list of stages (`pad/pipeline.py:STAGES`) and always
runs the cheapest one that still has work. There is no queue and no daemon:
"what needs doing" is a SQL query over the same columns each stage writes, so
the whole thing is restartable and crash-safe by construction — kill it
mid-chunk and the next start picks up exactly where it was.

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
| 4 | `split` | vec | `sheet IS NULL`, cleaned **and embedded** | `groups.run` |
| 4b | `arrival` | vec | signed, embedded, no `dupes:arrival` probe | `dupes.arrive` |
| 4c | `suspects` | vec | signed, embedded, has stats, no `suspects:tier` probe | `suspects.tiers` |
| 6 | `medium` | vec | embedded, no `medium:pixel` probe, and some round has scored | `medium.run` (writes `stats.notpix` too) |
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
global sequence: `cpu` works 1, `measure` 2, 2b, 2c, `vec` 4, 4b, 4c and the
GPU lane 3, 7–13, all at the same time (6, `medium`, is on `vec`: it
reads vectors and needs no card). `sign` is numbered 2b rather than 3
because the numbers here are cited from the prose below and from
`docs/measured/README.md`; a stage inserted in the
middle takes a letter, as the sections in that file do.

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

`noise` is the axis added last and the one that is not about the drawing: the
median distance from a pixel to its own 3x3 median, which is **0 at the corpus
p95 and 1 at the p99** because pixel art is flat between its edges. A grain or
noise overlay reads 8 to 18, and until this existed those images landed in the
outlier list on `n_colors` and `entropy` — which is what an ordinary painting
scores too, so there was no way to tell "not pixel art" from "pixel art with
something sprayed over it". Nine 192x192 windows rather than the frame: a
single centre window misses an overlay that covers only part of a wide image.

Note the pending predicate in the table above. `stats` is the one stage whose
"done" is a *column* and not the existence of a row, because a new axis leaves
every already-measured row pending until it is refilled; the all-NULL row that
marks an unreadable image still counts as done, or it would starve every
cheaper stage forever.

### 2b. `sign` — the two exact signatures, and the family they imply

1.0ms an image of pure decode, and the cheapest thing in the pipeline that can
save an 0.96s one. `variants.fill` writes two hashes: `pix_sha` over the exact
pixels, and `shape_sha` over the *shape* - the image with its palette replaced
by rank order, so a recolour of a drawing hashes to the same value as the
drawing. Neither is a perceptual hash and neither has a threshold; both are
equalities, which is the whole point (docs/measured/duplicates.md § 13: the duplicate
cosine cannot tell a copy from a recolour from an animation frame, because all
of them sit at p50 0.98980).

`variants.attach` then does the incremental half of `variants.group()`: the row
joins the family that already exists for its signature, or forms one with a
loose partner that was waiting, at ~1ms and no corpus-wide rewrite. That is why
this is a stage and not a pass someone remembers to run - the scraper keeps
arriving, and an unsigned recolour is waved straight through to an 0.96s call by
`variants.not_inherited()`, which reads "no family" off `variant_id IS NULL`.

A flat colour has no shape, so it gets no `shape_sha` at all: rank order over
one colour is the same for every such image, and it grouped 79 unrelated tiles
into one family before the guard existed.

### 2b2. `frames` — how many pictures are actually in the file

One container-header read per row into `images.n_frames`: 1 for a still, n for
an animation, and the read is from `path`, never `clean_path` - `clean` writes
one frame, so the cleaned file cannot answer this about itself.

The cheapest stage in the pipeline and the only one with no precondition at all.
Per format on 2,900 live files (`probes/frame_rate.py`): **PNG 0.17ms, JPEG
0.44, GIF 0.85, WebP 2.66** - so no format is skipped on the strength of
`images.format`, because an APNG is a PNG and 0.17ms is cheaper than being wrong
about which rows those are. With six threads the work is 0.06ms a row and the
stage is 74% its own pending query, which is why its chunk is 128x the
scheduler's: the `ORDER BY dupes.last` sorts the whole pending set through three
correlated subqueries before taking any of it, **~6.5s whatever the LIMIT**.
4.5M rows is ~19 minutes of the stage's own time - but the measure lane is
round-robin, so one chunk lands per rotation (~3 min observed beside `stats`,
`sign` and `pixels`) and the backlog drains over hours. That is the lane
working as intended: this stage has 4.5M rows pending and cheap-first would
otherwise hold the lane against three stages the captioners' GATE waits on.

Why a column at all: 5.6% of live rows are GIF and **48% of the corpus by byte**,
every stage indexes frame 0, and 53% of animated GIFs have a frame below 0.95
cosine from the one we indexed (docs/measured/bookkeeping.md § 14dv, TODO entry
66). Nothing could *name* those rows - `cmd_group` wrote an `animation` group
keyed on `group_id IS NULL`, a slot copy/variant grouping had already spent, and
had written 0 rows in the corpus's life. That half of `cmd_group` is deleted;
`n_frames > 1` is the test and it is an index seek.

### 2c. `pixels` — the two SEEN attributes arithmetic can answer

`dither.of` counts 2x2 checkerboards of two similar colours; `aa.of` counts
pixels whose colour is a *mixture* of their two opposite neighbours - the exact
complement, since dithering fakes an intermediate tone out of two pure pixels
and anti-aliasing writes it directly. `stats.dither` is a purity instrument
(0.761 [0.668, 0.844] over 8,122 rows at >= 0.056, docs/measured/attributes.md
§ 14at) and `stats.aa`'s useful tail is the negative one (`hard pixels` at 0.957
over coverage 0.30, § 14al).

**One stage and not two, since 2026-09-14.** Both are a local relation between
neighbouring pixels of the same file, so the only thing two stages bought was a
second `Image.open` + `convert` + downscale - and the decode is the whole cost.
Merged: **29.8ms an image against 22.0ms, 1.35x** on 400 uniform live images,
with both columns identical to the last bit on 120 of them
(`probes/pixels_decode.py`). The two caps differ (aa reads 512, dither 1200) and
that stays exactly as measured: `features.small` downscales the one decoded
array twice, which is free beside a second decode. `pad/pixels.py` is the stage;
the scoring functions stay in `dither.py` and `aa.py`, which is where their
rejected alternatives are written down.

It is a stage rather than a one-off pass for the same reason `sign` is: it
orders two `/label` sub-decks, so a row the scraper adds and nothing has scored
is *invisible* to those decks rather than merely late.

### 3. `embed-image` — SigLIP2 vectors

The corpus's primary image vector, 1152-d, one per image. Sprites are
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

**A cell is cut from the parent's `clean_path`, so a cell is downstream of the
parent's clean and its own clean cannot repair it.** `split` writes each cell
as a new PNG from the pixels `clean` produced for the sheet; the cell then
enters the corpus as an ordinary image and cleans *that file*. So a cleaner bug
fixed later is fixed on the parent and stays baked into every cell already cut
from it — 15,623 cells were blurred past recognition this way, with captions
and vectors that were answers about different pictures (docs/measured/pixels-and-sheets.md
§ 14bw). **Re-cleaning a sheet is therefore not finished until its cells are
re-cut**, and the re-cut has to go through `--redo`, which retires the old
cells and gives the new ones fresh ids: overwriting the cell files in place
would keep the rows and their stale derived work. `probes/cells_stale.py` is
the check — every cell file's mtime against its parent's `clean_path`, and it
should read 0.

### 4b, 4c and `GATE` — what the captioners are not spent on

The owner's rule (2026-09-15): the scrapers take everything, and the card is
spent only on what is probably good pixel art. Every stage below the
captioners reads a caption, so `pipeline.GATE` sits on the two captioners and
holds an image back from all of them until three checks have run and passed:

* **medium** says P(pixel art) >= `medium.GATE` (0.05), or a person said pixel
  art. Out of fold on 6,663 answers 0.05 flags 965, 2.3% of them pixel art,
  and catches 65% of the rest; held out whole, r/PixelArt 5.0%. That is why it
  is a skip: `pad medium --gate-deck` deals uniform `:gate` cards over what it
  holds back, and `pad medium --retire-gate --apply` retires only once they
  bound the not-pixel-art share at `suspects.BAR`.
* **suspects** (4c) put it in the latest round's train tier, or a person kept
  it, or it could not be scored. `suspects.tiers` writes the tier of each
  arrival; `next_round` rewrites every image's, which is what moves an image
  across the gate. An arrival has no `emb_iso` - that pass is manual and
  corpus-wide - so `suspects._iso` computes it against the corpus vectors,
  read once per process.
* **arrival** (4b) has looked, and it is not a suspected duplicate. A proved
  copy is retired as `dedupe` does; a phash neighbour at cosine >= `VETO` with
  an older keeper gets a `dupe_edges` row, and `last()` then holds it back. A
  `/pairs` answer of `frame` or `different` releases it. Rows that existed
  before this stage carry `baseline`.

Nothing here is a retirement except the proved copy, and nothing strands: each
check is a row a stage writes, and the gate is SQL over those rows, so a new
round or a person's answer re-pends an image with no bookkeeping. Within the
captioners and `attrs`, work is ordered by P(pixel art), highest first.

### 6. `medium` — pixel art, or which kind of not

`pad/medium.py`: a LightGBM over the prompt list's 122 cosines plus the vector
gives P(pixel art), and a multinomial logistic names the `attrs.MEDIA` kind -
the conditioning tag generation.md's anneal wants. r/PixelArt held out whole,
0.828 zero-shot -> 0.948 (§ 4f). Two `image_probes` rows per image,
`medium:pixel` and `medium:kind`.

**`notpix` was a stage here and is folded into this one** (2026-09-14, § 14de).
Its score is `max(cos to a not-pixel-art phrase) − max(cos to a pixel-art
phrase)` over the same stored vectors, and `prompts()` opens with exactly those
two lists, so `medium.notpix_of` is the same arithmetic on the same floats:
1.2e-07 apart over 3,000 rows. `medium.score` writes `stats.notpix` in the
chunk it already had the number in, the column keeps its own scale (five
readers are calibrated on it - `notpix.FLOOR`, the attrs deck's gate,
`/label?q=notpix`'s order, dither's stipple footprint and generation.md), and
`pad notpix` stays a command for a store with no round to score with.

That merge found the column stale on 28.5% of rows, by up to 0.064 - more than
`notpix.FLOOR` - because `emb_image` was re-embedded as one encoder (§ 14l) and
nothing clears a column whose pending set is `notpix IS NULL`. **The general
rule it cost: a pass that rewrites a stored input must clear every column
computed from it in the same edit**, the way `clean` clears `stats`, `align`
and `dupes.cos`. Repaired by `pad notpix --redo`, and by every future round.

`medium` is still a ranking, not a verdict, and nothing is retired for it:
`/label?q=notpix` and `/label?q=medium` ask a person what the worst-scoring
images *are* and write `images.human_medium`, which `attrs` reads as a fact
(TODO entry 13).

The stage only scores what arrived since the last round, with the round frozen
in `<store>/medium_models/`, so no tower loads. Rounds are dealt by
`pad medium --round`, which `/label?q=medium` launches when its deck is
answered out: fit on every `human_medium` / `is_pixel_art` / suspects keep and
`p`, rescore the corpus, deal cards where either head is unsure, per kind still
under 100 answers, and uniform. The query gates on some round having scored,
so a store without one pends nothing.

### 7. `caption-florence2` — the fast captioner

The first real VLM pass, and the only captioner most of the corpus has. The
prompt names the subject *before* describing anything else, and never says
"sprite" or "character": the earlier wording primed models to find a character
everywhere — seed pods read as two humanoids, a clock gear train as a face.
Subject accuracy 0.32 → 0.40 on the game-asset eval set, same model, same
images.

That tuning does not reach this stage. Florence-2 is task-token driven:
`caption.florence()` sends `<MORE_DETAILED_CAPTION>` and `caption.PROMPT` is
never seen by the captioner nearly every image has - the measurement above is
from the ollama and HF-chat backends. The knob that exists here is which token,
and on the 150 hardest images `<CAPTION>` beat `<MORE_DETAILED_CAPTION>` at
half the cost (74ms against 145ms). Measured on failures only, so it is
TODO.md entry 2 and not yet a change.

### 8. `caption-wd-tagger` — the opinion that can say nothing

A 315M illustration tagger, not a describer: a comma list of what it
recognises and silence otherwise, which is the opposite failure mode to a
VLM's confident invention. 60 images/s compiled, so it is the only second
opinion cheap enough to cover the corpus — ~6 hours a pass, where
joycaption's was 68 days.

By cost it belongs ahead of florence2 (16ms against 145ms). It is listed
behind it because `attrs` and `artist-focus` pend on "has any caption", and a
row holding nothing but a comma list of tags is not a row either of them
should read; listing the tagger second means no row is ever in that state.

Two things it needs and gets: images are padded to square on **white** (a
sprite on black reads as a silhouette to it), and the preprocessing runs on
`tmap`'s threads. That preprocessing is 18.4ms an image against a 17ms forward
pass — on the calling thread it doubled the stage. Folding its two resamples
into one is another 3.4x and is deliberately *not* done: it changes the tags
(mean Jaccard 0.84 over 64 images) and there is no labelled set here to say
which set is better. The cost is already hidden behind the card.

### 9. `align` — does the caption describe the image at all?

The ensemble's failure is not disagreement, it is confident invention: a giant
red eye captioned "a red flower", a 24x24 candle flame captioned "a white hand
with a yellow star". Comparing the captioners' text to each other cannot catch
either — most of the corpus has one describer beside the tagger, and on the candle the
two that existed were wrong together. The only referee is the image.

Pending is **per source, not per image**. The stage used to ask "does this
image have any `align` row", which made it one-shot: it scored whatever existed
the moment it first ran and never came back. `wd-tagger` was added after it and
went unscored on 5,962 images, and `artist` — written by `attrs.focus`, three
stages *later* — had 15 rows in the whole table against 21,175 images that have
`artist_text`. The one source `attrs` trusts above every model was structurally
the one source this stage could never see. `align.UNSCORED` is now the test,
and the pipeline's own pending query is built from it, so the two cannot drift.

So each source's subject phrase is scored against the image itself:
`cos(emb_image, siglip2_text_tower(phrase))`. One dot product against a vector
`embed-image` already stored, plus one 64-token text forward per distinct
phrase — the same shape and the same cost as `notpix`. 248 images/s, ~47
minutes corpus-wide.

Measured against a hand-written correct subject on the four images that
prompted the stage, the wrong subject scores lower by 0.063 (the candle), 0.136
(the eye) and 0.093 (a caterpillar concept sheet). It does **not** separate
"standing upright" from "on all fours": SigLIP2 grounds subjects, not poses.
That is the right trade — a wrong subject poisons a generator's conditioning,
a wrong pose is noise in one caption.

Independently confirmed since, against what a human said about the same image
(its `dataset` caption, or an `artist_text` above the gate): content-word
overlap rises 0.008 → 0.019 → 0.116 → 0.224 across the cos bands below 0.068,
0.068-0.10, 0.10-0.15 and above, against a null of 0.008. Monotone over four
bands, and `GATE` sits where the curve leaves the floor. The same measurement
found the tagger's comma list clearing the gate on 44% of images it is wrong
about, which is the "rank images, never sources" rule biting: a list fills the
text tower the way a long sentence does.

Like `notpix` it is a ranking, not a verdict. It decides which rows are worth
an expensive model, and nothing else.

Only the first sentence of a caption is scored: every captioner here names the
subject first (`caption.PROMPT` asks it to) and then spends three sentences on
colour and composition, which at 64 tokens would push the subject out
entirely. The tagger is exempt — it has no sentences and its whole list is
subject. An image with nothing scoreable still gets a row (`source = 'none'`,
`cos` NULL), because a row that can never be scored must still leave the
pending set.

### 10. `embed-text` — description vectors

Qwen3-Embedding over the captions, for text-side search. Immediately after the
first captioner because it is cheap and only needs captions to exist.

### 11. `artist-focus` — what the artist said *about the picture*

The next stage trusts the artist's words above all four vision models, and on
the reddit sources those words are mostly not about the picture: a devlog, a
release date, a wishlist link, and the subject somewhere in the middle or not
at all. This pass distils `meta` down to the part that describes the artwork
and writes it to `images.artist_text`. `meta` itself is never touched.

Three things it is worth knowing:

* **`""` is an answer.** It means the post said nothing about the image, which
  on r/gamedevscreens is common and correct. `NULL` means the stage has not
  reached the row — the pending query is `artist_text IS NULL`, so conflating
  the two would leave the row pending forever.
* **One call per distinct text, not per row.** A pack post covers every asset
  it announced: 618k pending rows carry 55k distinct texts, and one
  (`[LPC Expanded] Sit, Run, Jump, & More`) is shared by 58k images. `focus()`
  groups rows by text before it asks anything, and memoises for the life of the
  process. 13 days to about one.
* **Short text is passed through without a call.** Below `FOCUS_MIN` (120
  chars) the text is a title and already is what it says; distilling it costs a
  call to be told the same thing and risks drifting off the artist's own nouns,
  which is the whole reason this slot outranks four models.
* **It extracts, it never describes.** Asked to describe the artwork from a
  devlog that never mentions it, the model invents a subject out of the only
  nouns it has ("a roguelike combat scene") — and that fabrication then lands
  in the slot `attrs` trusts most. Told the opposite, it discards any text that
  mentions a game at all: 26 of a 30-row sample came back `NONE`, including
  "Nissan HardBody Trophy Truck" and "the test greenhouse scene". The few-shot
  examples in `FOCUS_PROMPT` are what holds both ends; prose rules alone got
  one failure or the other.

It runs immediately ahead of `attrs`, gated the same way, on the same model on
the same llama-swap — so the two run back to back without a model swap, and
`attrs` never reads a row this stage has not seen.

### 12. `neighbours` — what the artists of the *nearest* images called them

For 11,496 images (1.7%) align scores **every** source below `GATE`: florence2
invented a subject, the tagger reached for its nearest anime prior, the post
said nothing. `attrs` has nothing left to reconcile — every opinion is wrong.

SigLIP2 still places those images correctly. The tree-human hybrid florence2
called "a woman with long, flowing hair" has as its nearest neighbours images
their own artists titled *Tree Golem animations*, *PixelDailies Day 132: Ent*,
*The Dendron* and *Leshy*. Four artists, one subject, and free — the vectors
are already stored.

Three rules keep it from becoming a second florence2:

* **Quorum, not radius.** A keyword needs `QUORUM` (3) of the 16 neighbours
  behind it, and identical texts collapse to one vote first, or a split sheet
  hands the quorum to a single post. No radius works: the tree hybrid's nearest
  usable neighbour is at distance 0.77 and the toilet-paper sprite's at 0.37.
* **Keywords, not a caption.** Neighbours describe *different* pictures, so the
  output names a kind of thing and nothing about this image's own colours or
  layout. `attrs.DESCRIBERS` says so, and ranks it under the dataset's own
  caption and over every model.
* **Grounded before it counts.** On 28 flagged images about half the answers
  were right (`alien xenomorph` for a pixel Aliens poster, `mantis insect
  amber`, `world map` for Westeros) and half were not (`pixel art cherries` for
  boxing gloves, `kirby` for a pig, `steam wishlist`). The model answered NONE
  once in 24, so the quorum alone is not enough: `attrs` admits the keywords
  only once `align` has scored them against the image and they cleared `GATE`.
  Free, and it is the referee that flagged the row in the first place.

That last measurement was taken before `artist-focus` had distilled the pool —
`steam wishlist` is a devlog leaking out of a raw title — which is why the
stage sits behind it.

Not sqlite-vec: `emb_image MATCH … AND k = 16` costs 1.1s an image warm, 8.8
days corpus-wide. The whole 845k x 1152 matrix is 1.9 GB in fp16, so it is one
matmul per batch — dropped (`pipeline._free_vram`) before the first LLM call,
or llama-server cannot get the card and every row comes back 500.

### 13. `attrs` — reconcile the ensemble into facets

One text model reads every caption for an image plus the deterministic features
(size, colour count, palette, supplied as ground truth it may not contradict)
and writes one reconciled description, the `merged` caption. Rather than
forcing the captioners to agree on a schema, each writes free text and this
stage resolves them.

The ten facet fields - `style`, `medium`, `perspective`, `time_of_day`,
`setting`, `mood`, `objects`, `characters`, `items`, `scenery` - are **paused**,
written only under `--facets` (`attrs.FIELDS_FULL`): compared to a human for the
first time, three were constants (§ 12d), and the SEEN attributes now come from
`/label` and cheap instruments instead ([architecture.md](architecture.md) § 3).
When the schema does run, two rules hold it together:

* **Every enum has an escape hatch** (`unclear`, `not applicable`, `no setting
  - isolated subject`) and every list may be empty. Constrained decoding
  returns one of the allowed values whatever the model thinks, so without a way
  to say "none" it must pick a real one — and a sword sprite on a black
  background would acquire a time of day. That is the same invention this
  stage exists to remove.
* **`medium` is allowed to say the image is not pixel art**, and must. A
  7016x4961 hand-drawn concept sheet was being written up as "pixel art sprite
  sheet"; generation.md's `notpix` curriculum *wants* digital painting in
  phase 1, honestly tagged. A wrong style is not a bad caption, it is a
  poisoned training condition.

Deliberately absent: hero and enemy. Nothing in an image says whether a goblin
is an ally, so that stays a prompt-time slot the game state fills, mapped onto
`characters`.

Sources are ranked, and the ranking is not arbitrary: **what the artist said
outranks every model** at saying what the image is — `artist_text` where stage
11 has written one, the raw `meta` fields otherwise. Below that, the
order flips with sprite size — florence2 names small sprites correctly more
often (0.435 vs 0.313), joycaption wins on large ones (0.313 vs 0.287). A small
model reads a small sprite; a big one reads a big one.

**And it runs once per variant family, not once per image.** 26.6% of the
signed corpus is a recolour of another row, and every facet in that schema
except the colour ones would come back identical. `groups.rep` names the member
that gets the call; the others read `variants.SHARED` through the
`image_facets` view, which is also what `image_tags` is built on, so everything
downstream sees inherited facets for free. The facets are *not* copied onto the
member row: `images.style` keeps meaning "what `attrs` computed for this
image", so a re-run stays targetable and a family that later splits does not
leave a wrong answer behind. See `variants.not_inherited()` for the pending
clause and stage 2b for where the families come from.

## Two stages that left the list

Both are retired rather than reordered, and neither deletes anything: the
vectors and captions they wrote are kept, and re-adding either is one entry in
`STAGES`.

### 5. `embed-naflex` — a pass nothing downstream read

SigLIP2-NaFlex does retrieve better than SigLIP2 at a sprite's own aspect ratio
(`pad/bench.py`). Nothing was reading it. `notpix`, `dupes`, `split`, `align`,
`neighbours`, the outlier scores and every probe in `facets.py` are all on
`emb_image`; `pad search` already defaulted to `emb_image`; `browse.similar()`
was the only caller left and is repointed. So the stage was a second full
encoder pass over 1.18M images — **~5.3h and 5.4GB of vec0, re-run in its
entirety after every re-clean and re-split** (§ 34 re-pended 216,887 rows on
it, entry 38 another 150,664) — to serve one page that `emb_image` serves.
`IMAGE_MODELS["naflex"]` stays, so a bench can still score it, and `--on
emb_naflex` still answers for the rows that have a vector.

### 14. `caption-joycaption` — a sample wearing a stage's clothes

~5s an image, and it held **1,036,009 rows it was never going to finish** (68
days). Being last while writing a `captions` row also made it the single edge
that forces `EMPTY_TTL` to be a clock instead of invalidation by dependency: it
feeds `align`, `embed-text` and `attrs`, all of which are above it.

`pad bench caption` picked it over `qwen3-vl:8b` on an eval set that could not
resolve the difference, and that measurement was of the ollama Q4 path
(docs/measured/captioners.md § 2b) — the same weights through llama.cpp at Q8 are 25x
faster and score above both (§ 2c). So its successor is already measured. It
runs deliberately now, keeping the ordering that made it worth running:

```
pad caption joycaption --untitled-first --limit 5000
```

`--untitled-first` is `pipeline.UNTITLED_FIRST`, and the reason is unchanged:
an image whose source gave it a title already has the one description that
outranks every model, so the 5s calls go to the rest.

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
