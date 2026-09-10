# PixelArtDatastore

Build a large, labelled pixel-art corpus: scrape it, repair it, embed it,
caption it, and keep every judgement reversible.

One SQLite file is the whole database (`~/Datasets/PixelArtDatastore/library.db`,
override with `PAD_STORE`). Image files live beside it, never in this repo — a
million files inside a PyCharm project root makes the IDE fall over.

```bash
uv sync
python -m pad stats          # what's in the store
python -m pad run            # do whatever work is pending
python -m pad browse         # look at it: localhost:8800
```

## What this actually does

Images arrive from ~10 sources (reddit archives, OpenGameArt, itch.io,
pixilart, image search — see [docs/sources.md](docs/sources.md)). Each one then
walks a fixed sequence of stages, cheapest first:

```
scrape → ingest → clean → stats → sign → dither → aa → embed-image → split
       → notpix → caption-florence2 → caption-wd-tagger → align
       → embed-text → artist-focus → neighbours → attrs
```

`ingest` filters the junk, `clean` repairs JPEG damage and restores the native
grid, `sign` hashes each image twice so a recolour of a drawing is provably the
same drawing, `dither` and `aa` answer two of the four SEEN attributes in
arithmetic instead of asking a model, `caption` runs two models and a tagger, `align` scores every caption
against the image itself, `focus` keeps only the part of the artist's post that
is about the picture, `neighbours` asks the nearest images' artists when no
caption is grounded, and `attrs` reconciles the lot into the conditioning facets
a generator trains on — once per recolour family, not once per image.
The list ends at `attrs`, and two stages have left it: `embed-naflex` (a second
full-corpus encoder pass no stage read) and `caption-joycaption` (~5s an image,
so a sample rather than a stage — `pad caption joycaption --untitled-first
--limit n` is what it is now). Full table, with what makes each stage pending:
[docs/pipeline.md](docs/pipeline.md).

Two ideas carry most of the design:

**Nothing is a queue.** "What needs doing" is a SQL query over the same columns
each stage writes (`clean_path IS NULL`, `id NOT IN (SELECT image_id FROM
emb_image)`, …). So the pipeline has no daemon and no state of its own: kill it
mid-chunk and the next start resumes exactly where it was.

**Nothing is deleted.** An image the filter rejects moves to the `rejects`
table, which holds everything needed to put it back; the file stays on disk.
`pad restore` is the inverse of every rejection, because a rule that turns out
to be too aggressive is otherwise unrecoverable.

## Where things live

| Path | What |
|---|---|
| `pad/cli.py` | Every command: one `cmd_<name>` function each, dispatched by `COMMANDS` |
| `pad/db.py` | The schema, in full, with a comment per non-obvious column |
| `pad/pipeline.py` | The scheduler: stage list, priorities, the two lanes |
| `pad/ingest.py` | The only way a row enters or leaves `images` |
| `pad/features.py` | Deterministic features — everything knowable without a model |
| `pad/dither.py`, `pad/aa.py` | The two hand-written attribute detectors: 2x2 checkerboards, and pixels that are a mixture of their neighbours |
| `pad/facets.py` | What is recorded per image, sorted by who can answer it: MEASURED (arithmetic), SEEN (a person, in `/label`), SAID (the caption) |
| `pad/clean.py` | Undo lossy compression, recover the native pixel grid |
| `pad/groups.py` | Sprite-sheet detection and cutting; animation and variant groups |
| `pad/embed.py` | SigLIP2 image vectors, Qwen3 text vectors |
| `pad/caption.py` | The captioner ensemble (Florence-2, JoyCaption, taggers, ollama) |
| `pad/attrs.py` | Distils the artist's words down to the artwork (`focus`), then reconciles them with every caption into one description plus the conditioning facets |
| `pad/align.py` | Does the caption describe the image? SigLIP2 cosine over vectors we already have, so the wrong ones are rankable |
| `pad/neighbors.py` | For images no caption describes: the keywords a quorum of their nearest neighbours' artists agree on |
| `pad/notpix.py` | "Is this even pixel art?", zero-shot over vectors we already have |
| `pad/outliers.py` | Per-image statistics and robust z-scores for review |
| `pad/dupes.py` | Exact, perceptual-hash and embedding duplicates, plus the cut-off's calibration from pairs judged in `/pairs` |
| `pad/variants.py` | Recolours and copies, decided exactly rather than by a cosine: two hashes per image, `GROUP BY` for the families, and one `attrs` call per family instead of per image |
| `pad/scrape.py` | Every source; a new one is a generator of dicts |
| `pad/bench.py` | Scores embedders and captioners on labelled sprites |
| `pad/finetune.py` | LoRA over both SigLIP2 towers on our own pairs → `emb_pixel` |
| `pad/verify.py` | Ranks tag verifiers on a negative control — the true tag against one stolen from another image — so a candidate costs no human labels |
| `pad/browse.py` | The review UI: dashboards, the image grid, sheets, dupes, outliers, and `/label`, where the hand-labelled eval set is written (stdlib `http.server`, Pico.css + `pad/static/app.css`). Every filter it has is reachable from the page — no url-only features, checked by `tests/test_browse_reachable.py` |
| `pad/status.py` | Are the background jobs alive, bounded and moving? |
| `pad/util.py` | The one shared worker pool |

Further reading, all short:

* **[TODO.md](TODO.md)** — what to do next, best first, with what
  decides whether each one worked. Kept current; ruled-out ideas leave it
  and become measurements in measured.md.
* **[docs/architecture.md](docs/architecture.md)** — what depends on what, as
  two graphs: the data flow (including the four edges that point *backwards* up
  the stage list) and the module graph. Also the four places "what is true about
  this image" is stored, and the five places "these two images are related" is.
* **[docs/pipeline.md](docs/pipeline.md)** — every stage, why it sits where it
  does, and the scheduling details worth knowing. Read this before changing
  stage order.
* **[docs/sources.md](docs/sources.md)** — what each scraper covers, its licence
  situation, and the anti-blocking setup.
* **[docs/measured.md](docs/measured.md)** — every number measured on this
  corpus: what the captioners actually get right, how much of the store is
  usable training data, what the embedder fine-tune did, and the evaluation
  rules that cost a wrong conclusion each. Read this before trusting a model.
* **[docs/model-research.md](docs/model-research.md)** — the eight model
  slots, the command that scores a challenger in each, and every model looked
  at with the reason it is or is not live. Read it before proposing a model,
  and add the row when one is measured. The August 2026 outside survey the
  original choices came from is its appendix.
* **[docs/verification.md](docs/verification.md)** —
  the propose-then-verify design the caption stages are built around, and which
  half of it the measurements killed.
* **[docs/dataset.md](docs/dataset.md)** — what a finished row looks like: every
  column, every side table, and what each is for.
* **[docs/generation.md](docs/generation.md)** — the design for the generative
  models this corpus is being built to train. Nothing there is built yet.
* **[docs/dependency-audit.md](docs/dependency-audit.md)** — a closed record of
  where hand-rolled code was benchmarked against a library, and which four
  swaps were adopted.
* **[probes/](probes/)** — the one-off scripts that produced measured.md's
  numbers, kept with the result files they wrote. A probe lands here once its
  number is quoted somewhere; anything still being run lives in `scratchpad/`,
  which is not tracked.

## Common tasks

```bash
# run the pipeline in the background, with memory ceilings
./run-all.sh && ./status.py         # per-stage rate and ETA from the log
./status.py 60                      # ...sampled over a minute instead
./stop-all.sh

# the review UI, detached. Re-run it after editing browse.py or app.css: the
# page is built in the process, so a browser reload alone re-serves the old one
./restart-browse.sh                 # --host 0.0.0.0 is the default, for a phone

# the db is snapshotted nightly (pad-backup.timer, 04:30); one on demand:
./backup-db.sh                      # VACUUM INTO + zstd, prunes oldest past 72G
ls -1 ~/Datasets/PixelArtDatastore/backups/

# ingest, review, curate
python -m pad ingest ~/some/sprites --source local
python -m pad notpix --top 40       # rank the least pixel-art-looking images
# ...and then label them rather than reject them: /label?q=notpix asks what
# each one *is* and writes images.human_medium. A photograph in a pixel art
# corpus is a labelled photograph - the class is a handle downstream, and
# `attrs` is handed it instead of guessing `medium`.
python -m pad reject-like            # rank kept images by cosine to something
# a person already rejected; /images?rejectlike=1 walks it closest first. The
# prompt list cannot see that class at all (docs/measured.md 14be).

# after a detector change: re-clean the rows it would answer differently, and
# move the captions written from the pixels that are gone somewhere reversible
python -m pad clean --redo --where "was_lossy=0 AND width/native_w > pixel_scale"
python -m pad retire-captions --ids changed_ids.txt --apply  # probes/repair_changed.py

# search, once things are embedded
python -m pad search "a knight holding a shield" --on emb_naflex

# measure a model instead of guessing
python -m pad bench embed siglip2,naflex,dinov3 --set ~/Projects/assets
python -m pad ingest ~/Projects/TheKnownWorld/assets --source kw --gt  # folders
python -m pad bench caption florence2,qwen3-vl --set opus  # 866 hand-labelled
                                                    # subjects (809 scorable),
                                                    # no GPU
python -m pad bench caption florence2,qwen3-vl --set opus -n 1000 --by-source
                                       # ...and per source, which is the only
                                       # view that shows the four slices where
                                       # qwen3-vl loses (docs/measured.md § 2i)
```

## Testing

```bash
env -u PYTHONPATH .venv/bin/python -m pytest     # everything
env -u PYTHONPATH .venv/bin/python -m pytest -m 'not store'   # offline suite
```

The `env -u PYTHONPATH` is not decoration: `/opt/ros/jazzy` is on this
machine's `PYTHONPATH`, its `launch` pytest plugin is auto-loaded from there,
and a bare `pytest` dies in `ModuleNotFoundError: No module named 'lark'`
before collecting anything. It reads as the repo being broken and is not.
(`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is the other way to say it; this project
uses no pytest plugins.)

Most tests construct their own images and an in-memory db, so they run on a
fresh checkout. A few need the real corpus (palette recovery is only meaningful
against sprites whose true palette is known); those take the `db` or `rows`
fixture, are marked `store` automatically, and skip when there is no store.

## Conventions

Both of these are load-bearing; see [CLAUDE.md](CLAUDE.md) for the full set.

**Prefer a well-used, documented dependency over our own code.** Writing it
ourselves needs a real reason — a measured problem with the library, or a
dependency out of proportion to a few lines. `scipy` does the KD-tree and the
union-find here; `imagehash` does the perceptual hashes; `sqlite-vec` does
vector search. None of those should ever be reimplemented.

**Comments say why, not what.** The code says what it does. A comment earns its
place by recording the measurement, the failure, or the alternative that was
tried and rejected — most of the comments here name a specific bug or a
specific number, and that is the standard to match.
