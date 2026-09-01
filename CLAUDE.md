# Working on this codebase

Read [README.md](README.md) first for the map, and
[docs/pipeline.md](docs/pipeline.md) before touching stage order.

## Rules

**Prefer a well-used, documented dependency over our own code.** Writing it
ourselves needs a real reason, stated in a comment: a measured problem with the
library, or a dependency wildly out of proportion to a few lines. `scipy`,
`imagehash`, `sqlite-vec`, `transformers` and `Pillow` already carry the load
here — reach for them before writing an algorithm.

**Comments record why, not what.** The bar is set by the existing ones: they
name the bug, the measurement, or the alternative that was tried and rejected
("0.71s decode + 1.66s preprocess against 1.07s on the GPU", "one truncated
derived PNG stalled the whole pipeline for nine hours"). A comment that
restates the code is worse than none. When you change behaviour that a comment
justifies, update the comment in the same edit.

**Throughput is a requirement, not a nice-to-have.** The corpus is ~700k
images on one 4070, so a stage's per-image cost decides whether it can run at
all: 0.145s/image is 28 hours, 4.65s/image is 37 days. Before adding or
changing a stage, measure its rate and say what it implies corpus-wide. Never
let decode or preprocessing sit on the thread that is about to wait on the GPU
(`util.tmap` exists for this), and prefer a pass that reuses vectors already
stored over one that re-reads the files.

**Never delete an image, a row, or a file.** Rejection means moving the row to
`rejects` via `ingest.retire`, which keeps everything needed to reverse it. A
too-aggressive rule is otherwise unrecoverable, and several have been.

**Every stage must be resumable and must never starve the ones below it.** A
stage is "pending" purely by SQL over columns it writes. A row that fails
permanently has to leave the pending set — heal it or retire it via
`ingest.unusable` — because the scheduler runs the cheapest stage with work, so
one immortal failure stalls everything cheaper than it. This has happened.

**Keep transactions short.** The scraper, both pipeline lanes and the browser
all write to one SQLite file. WAL plus `busy_timeout` makes that safe *only*
because every stage commits per row or per small batch.

## Layout

* `pad/cli.py` — one `cmd_<name>(db, args)` per command plus an
  `add_<name>(parser)` for its flags, wired in the `COMMANDS` dict. Adding a
  command means adding those two functions and one dict entry, nothing else.
  Commands do presentation only; the work lives in the module they import.
* Imports of torch/transformers/scipy stay **inside** the function that needs
  them. `pad stats` must not pay 4 seconds to load torch.
* `pad/db.py` holds the whole schema. New columns go in `SCHEMA` *and* in the
  `ALTER TABLE` list below it, because `CREATE IF NOT EXISTS` never adds a
  column to an existing table.

## Tests

`pytest`. Tests live only in `tests/` — modules carry no `demo()` self-checks
any more, so there is one place to look and one command to run.

Anything taking the `db` or `rows` fixture is auto-marked `store` and skips
without a live corpus; `pytest -m 'not store'` is the offline suite. Prefer
writing a test that builds its own images over one that needs the store.

Before claiming a change works, run `pytest` and say what actually passed. If a
test was already failing when you arrived, say that too rather than quietly
adjusting it — `groups.demo()`'s gradient assertion had been stale for a while,
and the right fix was to assert the defence that exists (`_weak` plus the
embedding veto), not to retune the detector until an old line passed.

## Things that look wrong and are not

* `pixel_scale` in `features.py` is exact; `detect_scale` in `clean.py` is
  tolerant. Two functions on purpose — tolerance applied to a lossless file
  invents a grid that isn't there.
* `NOT IN (SELECT ...)` rather than `NOT EXISTS` against the vec0 tables. The
  correlated form asks the virtual table one question per image: 10.0s versus
  0.57s for the same answer.
* The LLM stages send one request at a time (`attrs.PARALLEL` is 1). Not an
  oversight: with `-np 8` the server does batch them, and gains 32 -> 38
  calls/min because `--n-cpu-moe` puts the experts on 8 P-cores, and then that
  build aborts with a CUDA illegal access two requests in. `focus()` gets its
  speed from asking once per distinct text instead.
* `emb_image` is SigLIP2's table and the name predates the model registry.
  Changing the `siglip2` repo silently invalidates 680k stored vectors —
  benchmark a challenger under a new name instead.
* The GPU stages all require `clean_path IS NOT NULL`. With the lanes running
  concurrently, that dependency is what stops an image being embedded from the
  JPEG-damaged original.
