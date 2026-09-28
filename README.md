# PixelArtDatastore

Build a large, labelled pixel-art corpus: scrape it, repair it, embed it,
caption it, and keep every judgement reversible.

The database is Postgres with pgvector (`pad/pg.py`, override with `PAD_PG`).
Image files live under `~/Datasets/PixelArtDatastore` (override with
`PAD_STORE`), never in this repo — a million files inside a PyCharm project
root makes the IDE fall over.

```bash
uv sync
python -m pad stats          # what's in the store
python -m pad run            # do whatever work is pending
python -m pad browse         # look at it: localhost:8800
```

## What this actually does

Images arrive from ~10 sources (reddit archives, OpenGameArt, itch.io,
pixilart, image search — [docs/sources.md](docs/sources.md)) and walk a fixed
sequence of stages, cheapest first:

```
scrape → ingest → clean → stats → sign → pixels → embed-image → split
       → medium → caption-florence2 → caption-wd-tagger → align
       → embed-text → artist-focus → neighbours → attrs
```

`ingest` filters the junk, `clean` repairs JPEG damage and restores the native
grid, `sign` hashes each image twice so a recolour is provably the same drawing,
`pixels` answers two SEEN attributes in arithmetic off one decode, `medium`
says whether the image is pixel art at all, the two `caption`
stages run a captioner and a tagger, `align` scores every caption against the
image itself, `artist-focus` keeps the part of the artist's post that is about
the picture, `neighbours` asks the nearest images' artists when nothing is
grounded, and `attrs` reconciles the lot into one description — once per
recolour family. Every stage, what makes it pending and why it sits where it
does: [docs/pipeline.md](docs/pipeline.md).

Four ideas carry most of the design:

**Nothing is a queue.** "What needs doing" is SQL over the columns each stage
writes (`clean_path IS NULL`, `id NOT IN (SELECT image_id FROM emb_image)`, …),
so there is no daemon and no state: kill the pipeline mid-chunk and the next
start resumes where it was.

**Nothing is deleted.** A rejected image moves to `rejects` with everything
needed to put it back - source, sha256, the url in `meta`, and the SigLIP2
vector, which `retire` copies into `emb_retired` on the way out; `pad restore`
inverts any rejection. The file's *bytes* are the one part of that which is
re-fetchable, and `pad purge` unlinks them when the disk needs it, once a
rejection is a day old so a fresh rule's output can still be looked at
([§ 14ds](docs/measured/bookkeeping.md) - 174 GB the first time).

**Nothing is stored twice.** `clean` writes a derived file only when it changed
the pixels - otherwise `clean_path` is the original - and what it does write is
lossless WebP, which is a third of the PNG and quicker for every stage below to
read. Byte-identical originals share an inode. That was 518 GB of a 1.34 TB
store, and none of it was a judgement about an image
([§ 14dt](docs/measured/bookkeeping.md)).

**Nothing is retired on a threshold.** A near-duplicate is a relation, not a
surplus image: it is an edge in `dupe_edges`, and every stage works it after
the originals. Only a proved pixel-identical copy is ever retired
([docs/measured/duplicates.md](docs/measured/duplicates.md) § 14by, § 14ce).

## Where things live

| Path | What |
|---|---|
| `pad/cli.py` | Every command: one `cmd_<name>` each, dispatched by `COMMANDS` |
| `pad/db.py` | The schema, in full, with a comment per non-obvious column |
| `pad/pipeline.py` | The scheduler: stage list, priorities, the four lanes |
| `pad/ingest.py` | The only way a row enters or leaves `images` (`add`, `retire`, `restore`) |
| `pad/features.py` | Deterministic features — everything knowable without a model |
| `pad/facets.py` | What is recorded per image, by who can answer it: MEASURED, SEEN (a person in `/label`), SAID |
| `pad/clean.py` | Undo lossy compression, recover the native pixel grid |
| `pad/dither.py`, `pad/aa.py` | The two hand-written attribute detectors; `pad/pixels.py` is the one stage that runs both off one decode |
| `pad/groups.py` | Sprite-sheet detection and cutting |
| `pad/variants.py` | Copies and recolours, decided exactly: two hashes per image, `GROUP BY` for families, one `attrs` call per family |
| `pad/dupes.py` | Hash and embedding pairs, their veto, and `dupe_edges` — the path-keyed duplicate graph every runner orders on (`dupes.last`) |
| `pad/embed.py` | SigLIP2 image vectors, Qwen3 text vectors |
| `pad/caption.py` | The captioner backends: transformers, llama-swap, and challengers served beside it |
| `pad/align.py` | Does a caption describe the image? A SigLIP2 cosine over stored vectors |
| `pad/attrs.py` | `focus` distils the artist's words; `run` reconciles every caption into `merged` |
| `pad/neighbors.py` | For images nothing describes: keywords a quorum of their nearest neighbours' artists agree on |
| `pad/notpix.py` | The zero-shot prompt lists behind `stats.notpix` (a command now, not a stage — `medium` writes the column), and `reject-like`, the ranking by cosine to a manual reject |
| `pad/medium.py` | P(pixel art), which `attrs.MEDIA` kind, and `stats.notpix`, all off one pass over stored vectors; rounds dealt to `/label?q=medium` |
| `pad/outliers.py` | Per-image statistics and robust z-scores |
| `pad/scrape.py` | Every source; a new one is a generator of dicts |
| `pad/bench.py`, `pad/verify.py` | Score embedders and captioners on labelled sprites; rank tag verifiers on a negative control |
| `pad/finetune.py` | LoRA over both SigLIP2 towers → `emb_pixel`, `emb_pixel_img` |
| `pad/browse*.py` | The review UI (stdlib `http.server`, Pico.css + `pad/static/`): `browse` is the server and the facade, then `browse_util` (shell and helpers), `browse_views` (the read-only pages), `browse_review` (`/pairs`, `/cuts`), `browse_dash` (aggregates), `browse_label` (the nine decks). No url-only features — `tests/test_browse_reachable.py` |
| `pad/status.py` | Are the background jobs alive, bounded and moving? |
| `pad/util.py` | The shared worker pool and `tmap` |
| `probes/` | The scripts behind every quoted number, with the files they wrote; work in progress lives in the untracked `scratchpad/` |

## Further reading

* **[TODO.md](TODO.md)** — what to do next, best value per hour first: the
  ranking, one line per entry. The entries themselves are one file each under
  [todo/](todo/), with the yardstick that decides them, and finished ones keep
  their number in `todo/done/`.
* **[docs/architecture.md](docs/architecture.md)** — what depends on what: the
  data flow with its backward edges, the module graph, the storage shapes, the
  invariants, what each stage costs, and which half of propose-then-verify
  survived. Read before moving a stage.
* **[docs/pipeline.md](docs/pipeline.md)** — the stage order, the lanes and
  the scheduling details worth knowing; each stage's own page is one file
  under [docs/pipeline/](docs/pipeline/).
* **[docs/measured/](docs/measured/README.md)** — every number measured on this
  corpus, with the rules each wrong conclusion taught. Read before trusting a
  model or a threshold. Three levels: this map of topics, each topic's list of
  its sections with a one-line claim apiece, and one file per measurement at
  `docs/measured/<topic>/<§ id>-<slug>.md`, so a grep for an id lands on the
  section and not in the middle of a thousand lines.
* **[docs/model-research.md](docs/model-research.md)** — the model slots, the
  command that scores a challenger in each, and every model looked at
  ([docs/model-research/](docs/model-research/)).
* **[docs/dataset.md](docs/dataset.md)** — what a row, a side table and the
  ground-truth slices are, and how to query by content.
* **[docs/sources.md](docs/sources.md)** — each scraper, its licence, and the
  anti-blocking setup.
* **[docs/generation.md](docs/generation.md)** — the design for the generative
  models this corpus is for, a file per section under
  [docs/generation/](docs/generation/). Nothing there is built.

## Common tasks

```bash
# the pipeline, detached, with memory ceilings
./run-all.sh && ./status.py         # per-stage rate and ETA
./status.py 60                      # ...sampled over a minute
./stop-all.sh

# the review UI, detached - re-run after editing browse.py or app.css
./restart-browse.sh                 # --host 0.0.0.0 by default, for a phone
                                    # (app.css and pad/static/*.js need only a reload)

# daily snapshot at 04:30 (pad-backup.timer): last 3 days + ~1 and ~2 weeks old; one on demand
./backup-db.sh                      # VACUUM INTO + zstd, prunes past 72G

# ingest, review, curate
python -m pad ingest ~/some/sprites --source local
python -m pad notpix --top 40       # then label, don't reject: /label?q=notpix
python -m pad reject-like           # then walk it: /label?q=rejectlike

# duplicates: re-score on today's vectors, then re-propose the edges
python -m pad dupes --veto
python -m pad restore --reason 'duplicate of %' --relation-not copy

# after a detector change: re-clean what it answers differently, and move the
# captions written from pixels that are gone somewhere reversible
python -m pad clean --redo --where "was_lossy=0 AND width/native_w > pixel_scale"
python -m pad retire-captions --ids changed_ids.txt --apply

# search, once things are embedded
python -m pad search "a knight holding a shield"

# measure a model instead of guessing
python -m pad bench embed siglip2,dinov3 --set ~/Projects/TheKnownWorld/assets
python -m pad bench caption florence2,qwen3-vl --set opus   # hand-labelled subjects
probes/capgate.py qwen3-vl <challenger> -n 500              # paired, split at 32px
```

## Testing

```bash
env -u PYTHONPATH .venv/bin/python -m pytest                  # everything
env -u PYTHONPATH .venv/bin/python -m pytest -m 'not store'   # offline suite
```

`env -u PYTHONPATH` is not decoration: `/opt/ros/jazzy` is on this machine's
`PYTHONPATH`, its `launch` pytest plugin auto-loads, and a bare `pytest` dies in
`ModuleNotFoundError: No module named 'lark'`. Tests that take the `db` or
`rows` fixture need the real corpus, are marked `store`, and skip without one.

## Conventions

The full set is [CLAUDE.md](CLAUDE.md). Two are load-bearing everywhere:
**prefer a well-used dependency over our own code** (`scipy`, `imagehash`,
`sqlite-vec` and `faiss` are never reimplemented), and **comments say why, not
what** — they name the measurement, the failure, or the alternative rejected.
