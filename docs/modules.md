# Where things live

The file for each task. Read [README.md](../README.md) first for the overview.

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
| `pad/groups.py` | Sprite-sheet grid detection (never cuts) |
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
| **Generating** | |
| `pad/gen/` | The Iris LoRA generator (`pad gen-train`, `gen-draw`, `gen-eam`) and the palette-index line in `pad/gen/edgecol/`, on TOML recipes ([its README](../pad/gen/README.md)) |
| `probes/palette/` | The lead generator line: the native palette-index chain L4 -> L2 -> G9 ([its README](../probes/palette/README.md)) |
| **People** | |
| `pad/browse*.py` | The review UI (stdlib `http.server`, Pico.css + `pad/static/`): `browse` is the server and the facade, then `browse_util` (shell and helpers), `browse_views` (the read-only pages), `browse_review` (`/pairs`, `/cuts`, `/ab` - stats pages; their cards are dealt by `/label`), `browse_dash` (aggregates), `browse_label` (the `/label` decks). No url-only features — `tests/test_browse_reachable.py` |
| `pad/answers.py` | The answer log: every human answer in order, and the undo |
| **Outside `pad/`** | |
| `probes/` | The scripts behind every quoted number, with the files they wrote; work in progress lives in the untracked `scratchpad/` |
| `run-all.sh`, `stop-all.sh`, `gpu-job.sh`, `restart-browse.sh`, `backup-db.sh`, `status.py` | The detached jobs: pipeline + scrapers, one dev job on the card, the UI, the nightly dump; generator runs queue in `pad/gen/jobs.py` |
