# Working on this codebase

[README.md](README.md) is the map, and [docs/modules.md](docs/modules.md) names the file for a task. The store is
Postgres + pgvector; `pad/pg.py` is the schema. Below are the rules every task needs, one line each. The full rule,
its number and where it was measured are in the topic file named in each heading. Read that file before you work
in its area.

## Never

- **Delete an image or a row.** Rejection is `ingest.retire` (`state = 'rejected'` + `reason`); `pad restore`
  undoes it. Only `pad purge` unlinks a rejected file's bytes. A live file is never touched.
  [store](docs/rules/store.md)
- **Query `images` without its state.** `images` holds rejected rows too: name `state = 'live'` (`pg.LIVE`). A
  deck or a training set also needs `pg.gate_sql()`. [store](docs/rules/store.md)
- **Retire on a threshold.** A near-duplicate is a `dupe_edges` relation, worked last via `dupes.last()` (an ORDER
  BY, never a WHERE). One cutoff once retired 417,268 rows, and a third were not copies. [store](docs/rules/store.md)
- **Resize pixel art with anything but NEAREST at an integer factor**, or read colour without masking alpha.
  [pixel-art](docs/rules/pixel-art.md)
- **Run a dev job on the card as a plain background child.** Use `./gpu-job.sh`, and restart the pipeline
  (`./run-all.sh`) afterwards. [gpu](docs/rules/gpu.md)

## Measure

- **A null needs a bound**: quote the minimum detectable effect or the TOST bound, and what it is a fraction of.
  [measuring](docs/rules/measuring.md)
- **Kill-gate on a sample first.** One 400-row forward pass killed an entry that had waited 4h30m for a re-tag.
  [measuring](docs/rules/measuring.md)
- **Throughput is a requirement.** The corpus is about 8M images (`./status.py`), so 0.145 s/image is 13 days.
  A rate always has the card's utilisation beside it. [measuring](docs/rules/measuring.md)
- **Check what a label means before quoting an AUC on it**: a circular label read 0.85, and the honest subset read
  0.34. [measuring](docs/rules/measuring.md)

## Code

- **Prefer a well-used dependency over our own code**, and write **comments that say why, not what**.
  [code](docs/rules/code.md)
- **A quoted number's script lives in `probes/`.** `scratchpad/` is untracked. `pad/` imports nothing from
  `probes/`. Torch imports stay inside functions. [code](docs/rules/code.md)
- **The schema is `pad/pg.py` plus an Alembic revision.** A stage's pending set is `pg.PENDING` and its partial
  index. `EXPLAIN` a new column's queries. Keep transactions short. [store](docs/rules/store.md)
- **Reach for the shared helper first**: `db.utcnow()`, `util.device()`, `util.ci()`, `dupes.vectors` +
  `topk_sim`, `gen.evaluate`. [store](docs/rules/store.md)
- **Browse:** the views are layered (`browse_util` -> `browse_views` -> `browse_review` -> `browse_dash` ->
  `browse_label`). Every url parameter has a control. Run `./restart-browse.sh` after an edit.
  [code](docs/rules/code.md)
- **Keep [TODO.md](TODO.md) current and ranked by value per hour.** Each entry opens with Status quo,
  Improvement (with its yardstick), Code ready and Time. [code](docs/rules/code.md)
- **One document is one topic, and a long one is a directory**: an index of one line per part, then a file per
  part. A file most agents read stays short. [code](docs/rules/code.md)
- **Docs: at most 300 lines a file, prose wrapped at 120, links that resolve, kebab-case names, a `# Title`,
  no orphans.** `./docs-check.py` checks it, and an edit hook runs it on each `.md` you write.
  [docs](docs/rules/docs.md)

## The card

- **Development outranks the pipeline**: stop `pad-pipeline.scope`, take the card, and leave nothing down when
  you finish. [gpu](docs/rules/gpu.md)
- **Checkpoint on a 30-minute clock of train time**: an overwritten `last.pt`, plus `best.pt` when an eval improves.
  [gpu](docs/rules/gpu.md)
- **Train in bf16 autocast, with no `GradScaler`** (a pre-Ampere card: `util.amp_dtype()`'s fp16 + scaler). fp32
  needs a stated reason. [gpu](docs/rules/gpu.md)
- **CPU benches run on cores 8-19**: `taskset -c 8-19 env PAD_DEVICE=cpu`. [gpu](docs/rules/gpu.md)

## Generators

Generator work (`pad/gen/`, `probes/palette/`, the generation probes, the `scratchpad/` trainers) starts from
[docs/generation/learnings.md](docs/generation/learnings.md), the rules the runs have taught. A plan that breaks one
names the evidence that overturns it, and a general result is added there in the same edit as its write-up. The
lead line is the palette-index chain in [`probes/palette/`](probes/palette/README.md), and its log is
[docs/generation/palette-index/](docs/generation/palette-index.md). [code](docs/rules/code.md) covers the layout
of `pad/gen/`.

## Tests

`env -u PYTHONPATH .venv/bin/python -m pytest` is the offline suite. The `env -u` matters, because a ROS plugin
dies without it. Run all of it before you claim a change works. `-m store` needs the live corpus. A file's tests
are `tests/test_<module>*.py`. [tests](docs/rules/tests.md)

Odd-looking code that is correct (`detect_scale` against `pixel_scale`, `db.connect`'s sqlite3 surface,
`dupes.last()` first in every ORDER BY) is listed in [looks-wrong](docs/rules/looks-wrong.md).
