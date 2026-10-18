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
scrape → ingest → clean → sign → measure → embed-image
       → split → arrival → medium → reject                   (the gate)
       → scene → noun-tags → caption-qwen3-vl (scene rows) → align
       → artist-focus
```

`ingest` filters the junk, `clean` repairs JPEG damage and restores the native
grid, `sign` hashes each image twice so a recolour is provably the same drawing,
`measure` writes every per-image statistic off one decode. The second line is
the gate, all CPU over the stored vector: `arrival` retires proved copies and
marks near ones, `medium` says whether it is pixel art at all, and `reject`
retires what a person would throw away. Only what passes is
captioned: `scene` and `noun-tags` read P(scene) and the content tags off the
stored vector, `caption-qwen3-vl` writes a caption for scene rows, `align`
scores every caption against the image itself, and `artist-focus` keeps the
part of the artist's post that is about the picture. `attrs`, `neighbours`,
florence2 and the wd tagger are retired (todo/done/141-143). Every stage, what makes it pending and why it sits where it
does: [docs/pipeline.md](docs/pipeline.md).

Four ideas carry most of the design:

**Nothing is a queue.** "What needs doing" is SQL over a stamp each stage
writes (`clean_path IS NULL`, `embedded_at IS NULL`, … - `pg.PENDING`, one
partial index apiece), so there is no daemon and no state: kill the pipeline mid-chunk and the next
start resumes where it was.

**Nothing is deleted.** A rejected image is the same row with
`state = 'rejected'` and a `reason`: its id, captions, vector and edges all
stay, and `pad restore` is one UPDATE back. The file's *bytes* are the one part of that which is
re-fetchable, and `pad purge` unlinks them daily (`pad-purge` in `run-all.sh`, § 14ig), once a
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

Find the file for a task here, then read its docstring: every module opens
with what it is for and what was measured.

| Path | What |
|---|---|
| **Core** | |
| `pad/cli.py` | Every command: one `cmd_<name>` each, dispatched by `COMMANDS` |
| `pad/pg.py` | The schema, every stage's pending predicate (`PENDING`), the captioners' `GATE`, the views and matviews, the `FACT` / `CAPTION` upserts. `alembic/versions/` moves it |
| `pad/db.py` | `connect()` only: a sqlite3-shaped seam over psycopg, `utcnow()`, `commit_retry` |
| `pad/pipeline.py` | The scheduler: `STAGES`, the four lanes, the batch floors and memos |
| `pad/ingest.py` | The only way a row enters or changes state (`add`, `retire`, `retire_family`, `unusable`, `restore`) |
| `pad/util.py` | The shared worker pool, `tmap`, `device()`, `ci()` |
| `pad/status.py` | Are the background jobs alive, bounded and moving? |
| **Arriving** | |
| `pad/scrape.py` | Every source; a new one is a generator of dicts |
| `pad/features.py` | Deterministic features — everything knowable without a model (`extract`, `fit`, `pixel_scale`) |
| `pad/clean.py` | Undo lossy compression, recover the native pixel grid |
| `pad/purge.py` | Unlink a rejection's bytes and hard-link byte-identical originals. The rows stay |
| **Measuring** | |
| `pad/pixels.py` | The `measure` stage: one decode, every `image_stats` column |
| `pad/outliers.py`, `pad/dither.py`, `pad/aa.py`, `pad/snow.py`, `pad/bg.py` | The scorers `measure` calls (outlier axes, dithering, anti-aliasing, random-pixel canvases) and the canvas-fill detector |
| `pad/objects.py` | The top level of an image's objects: the subject mask's islands (`pieces`), dealt to `/label?q=obj` (TODO 118) |
| `pad/facets.py` | What is recorded per image, by who can answer it: MEASURED, SEEN (a person in `/label`), SAID; and the probes over stored vectors |
| **Relations** | |
| `pad/variants.py` | Copies and recolours, decided exactly: two hashes per image, families in `groups` + `membership`, which `image_facets` reads for inherited facets |
| `pad/dupes.py` | Hash and embedding pairs, `dupe_edges`, `last()` (the ORDER BY every runner starts with), the `arrival` stage, and the one vector loader and matmul (`vectors`, `topk_sim`) |
| `pad/groups.py` | Sprite-sheet grid detection (never cuts), `rep` |
| **The gate** | |
| `pad/medium.py` | P(pixel art) and which `attrs.MEDIA` kind, off stored vectors; rounds dealt to `/label?q=medium` |
| `pad/notpix.py` | The zero-shot prompt lists `medium` starts from, and `reject-like` |
| `pad/suspects.py` | The retired suspects stage (todo/done/136): what is left is the vector loaders (`vectors`, `fetch`) other modules use, the frozen rounds' scorer and the stored decks |
| `pad/reject.py` | The arrival reject gate: P(a person would throw it away), and the cut that retires |
| `pad/pref.py` | The owner's 1-5 taste score, fitted and scored onto the pending deck |
| `pad/nouns.py` | Subject-length text off the stored vector: `qwen3-vl`, else subject + z-ranked nouns, else `merged` |
| **Models** | |
| `pad/embed.py` | SigLIP2 image vectors, Qwen3 text vectors; `IMAGE_MODELS` |
| `pad/caption.py` | The captioner backends (transformers, llama-swap); `prepare`, the one integer-NEAREST upscale |
| `pad/align.py` | Does a caption describe the image? A SigLIP2 cosine over stored vectors |
| `pad/attrs.py` | `ask` (every llama-swap request), `focus` (distil the artist's words); `run` is the retired stage (todo/done/141) |
| `pad/neighbors.py` | The retired `neighbours` stage (todo/done/142): keywords a quorum of the nearest images' artists agree on |
| `pad/bench.py`, `pad/verify.py` | Score embedders and captioners on labelled sprites; rank tag verifiers on a negative control |
| `pad/finetune.py` | LoRA over the SigLIP2 towers |
| `pad/visreg.py`, `pad/viscache.py` | TODO entry 78: a ViT-S/8 on native RGBA pixels and its cache |
| **People** | |
| `pad/browse*.py` | The review UI (stdlib `http.server`, Pico.css + `pad/static/`): `browse` is the server and the facade, then `browse_util` (shell and helpers), `browse_views` (the read-only pages), `browse_review` (`/pairs`, `/cuts`, `/ab` - stats pages; their cards are dealt by `/label`), `browse_dash` (aggregates), `browse_label` (the `/label` decks). No url-only features — `tests/test_browse_reachable.py` |
| `pad/answers.py` | The answer log: every human answer in order, and the undo |
| **Outside `pad/`** | |
| `probes/` | The scripts behind every quoted number, with the files they wrote; work in progress lives in the untracked `scratchpad/` |
| `run-all.sh`, `stop-all.sh`, `gpu-job.sh`, `restart-browse.sh`, `backup-db.sh`, `status.py` | The detached jobs: pipeline + scrapers, one dev job on the card, the UI, the nightly dump |

## Further reading

* **[TODO.md](TODO.md)** — what to do next, best value per hour first: the
  ranking, one line per entry. The entries themselves are one file each under
  [todo/](todo/), with the yardstick that decides them, and finished ones keep
  their number in `todo/done/`.
* **[docs/architecture.md](docs/architecture.md)** — what depends on what: the
  data flow with its backward edges, the module layers, where a fact and a
  relation are stored, the invariants, what each stage costs, and which half
  of propose-then-verify survived. Read before moving a stage.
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
* **[docs/dataset.md](docs/dataset.md)** — every table, what a row is, the
  ground-truth slices, and how to query by content.
* **[docs/redesign.md](docs/redesign.md)** — why the store is Postgres and
  shaped as it is (2026-09-19). A design record, not a to-do.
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

# the review UI, detached - re-run after editing a browse*.py
./restart-browse.sh                 # --host 0.0.0.0 by default, for a phone
                                    # (app.css and pad/static/*.js need only a reload)

# daily snapshot at 04:30 (pad-backup.timer): last 3 days + ~1 and ~2 weeks old; one on demand
./backup-db.sh                      # pg_dump -Fc to the external disk

# nightly at 05:30 (pad-evals.timer, logs/pad-evals.log): DRIFT marks a head that moved
python -m pad evals                 # --dry measures without storing

# ingest, review, curate
python -m pad ingest ~/some/sprites --source local
python -m pad notpix --top 40       # then label, don't reject: /label?q=notpix
python -m pad reject-like           # then walk it: /label?q=rejectlike

# duplicates: re-score on today's vectors, then re-propose the edges
python -m pad dupes --veto
python -m pad restore --reason 'duplicate of %' --relation-not copy

# after a detector change: re-clean what it answers differently, and move the
# captions written from pixels that are gone somewhere reversible
python -m pad clean --redo --where "NOT was_lossy AND width/native_w > pixel_scale"
python -m pad retire-captions --ids changed_ids.txt --apply

# search, once things are embedded: live images ranked against the phrase
# through pixel_nouns' text tower - the same search as /images' box
python -m pad search "a knight holding a shield"

# measure a model instead of guessing
python -m pad bench embed siglip2,dinov3 --set ~/Projects/TheKnownWorld/assets
python -m pad bench caption florence2,qwen3-vl --set opus   # hand-labelled subjects
python -m pad bench caption merged,qwen3-vl --set corpus --judge   # the comparison table: judged subject, floor, paired CI (needs the card)
probes/capgate.py qwen3-vl <challenger> -n 500              # paired, split at 32px
```

## Testing

```bash
env -u PYTHONPATH .venv/bin/python -m pytest                        # offline suite, 27s
env -u PYTHONPATH .venv/bin/python -m pytest tests/test_suspects*   # one module's tests
env -u PYTHONPATH .venv/bin/python -m pytest -m store               # live corpus, 7 min
```

`env -u PYTHONPATH` is not decoration: `/opt/ros/jazzy` is on this machine's
`PYTHONPATH`, its `launch` pytest plugin auto-loads, and a bare `pytest` dies in
`ModuleNotFoundError: No module named 'lark'`. Tests that take the `db` or
`rows` fixture need the real corpus, are marked `store`, and run only with `-m store`.

## Conventions

The full set is [CLAUDE.md](CLAUDE.md). Two are load-bearing everywhere:
**prefer a well-used dependency over our own code** (`scipy`, `imagehash`,
`pgvector` and `LightGBM` are never reimplemented), and **comments say why, not
what** — they name the measurement, the failure, or the alternative rejected.
