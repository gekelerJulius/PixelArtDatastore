# PixelArtDatastore

Build a large, labelled pixel-art corpus: scrape it, repair it, embed it, caption it, and keep every judgement
reversible. Then train a cheap generator on it whose big scenes no statistic or critic can tell from the data.

The database is Postgres with pgvector (`pad/pg.py`, override with `PAD_PG`). Image files live under
`~/Datasets/PixelArtDatastore` (override with `PAD_STORE`), never in this repo: a million files inside a PyCharm
project root makes the IDE fall over.

```bash
uv sync
python -m pad stats          # what's in the store
python -m pad run            # do whatever work is pending
python -m pad browse         # look at it: localhost:8800
```

## What it does

Images arrive from about 10 sources ([docs/sources.md](docs/sources.md)) and pass through a fixed sequence of
stages, cheapest first:

```
scrape → ingest → clean → sign → measure → embed-image
       → split → arrival → medium → reject                   (the gate)
       → scene → noun-tags → caption-qwen3-vl (scene rows) → align
       → artist-focus
```

- **The first line repairs and measures.** `clean` undoes JPEG damage and restores the native grid, `sign`
  hashes each image twice so a recolour is provably the same drawing, and `measure` takes every statistic from
  one decode.
- **The second line is the gate**, all on the CPU over the stored vector. `arrival` retires proved copies,
  `medium` decides whether it is pixel art, and `reject` retires what a person would throw away.
- **The last two lines describe what passed**: the content tags, a caption for each scene, and a check of each
  caption against its image.

Each stage, what makes it pending, and why it sits where it does: [docs/pipeline.md](docs/pipeline.md).

Four ideas carry the design ([docs/architecture.md](docs/architecture.md) has the rest):
- **Nothing is a queue.** "Pending" is SQL over a stamp each stage writes (`pg.PENDING`), so a killed pipeline
  resumes where it stopped.
- **Nothing is deleted.** A rejection is the same row with `state = 'rejected'`, and `pad restore` undoes it. Only
  the bytes go: `pad purge` unlinks them once the rejection is a day old.
- **Nothing is stored twice.** `clean` writes a lossless WebP only when it changed the pixels, and byte-identical
  originals share an inode. That freed 518 GB of a 1.34 TB store.
- **Nothing is retired on a threshold.** A near-duplicate is an edge in `dupe_edges`. Only a proved
  pixel-identical copy is retired.

## Where to read next

| You want to | Read |
|---|---|
| find the file for a task | [docs/modules.md](docs/modules.md) |
| run a common command (pipeline, UI, backup, ingest, duplicates, search, bench) | [docs/common-tasks.md](docs/common-tasks.md) |
| know the rules before changing code | [CLAUDE.md](CLAUDE.md), then [docs/rules/](docs/rules/) |
| write or split a doc | [docs/rules/docs.md](docs/rules/docs.md) (`./docs-check.py`) |
| pick the next piece of work | [TODO.md](TODO.md) (one entry a file under [todo/](todo/)) |
| move a stage, or see what depends on what | [docs/architecture.md](docs/architecture.md), [docs/pipeline.md](docs/pipeline.md) |
| trust a model or a threshold | [docs/measured/](docs/measured/README.md): topic, then section, then one file per measurement |
| choose a model for a slot | [docs/model-research.md](docs/model-research.md) |
| write a query | [docs/dataset.md](docs/dataset.md) |
| know why the store is shaped this way | [docs/redesign.md](docs/redesign.md) |
| add or fix a scraper | [docs/sources.md](docs/sources.md) |
| work on the generator | [docs/generation/learnings.md](docs/generation/learnings.md) first, then [docs/generation.md](docs/generation.md) |

## Testing

```bash
env -u PYTHONPATH .venv/bin/python -m pytest              # the offline suite
env -u PYTHONPATH .venv/bin/python -m pytest -m store     # needs the live corpus, about 7 min
```

`env -u PYTHONPATH` matters: `/opt/ros/jazzy` is on this machine's `PYTHONPATH`, its pytest plugin auto-loads,
and a bare `pytest` dies on `No module named 'lark'`. [docs/rules/tests.md](docs/rules/tests.md) has the rest.
