# Working on this codebase

Read [README.md](README.md) first for the map (its "Where things live" table
names the file for a task), [docs/pipeline.md](docs/pipeline.md) before
touching stage order, and [docs/dataset.md](docs/dataset.md) before writing a
query. The store is Postgres + pgvector; `pad/pg.py` is the schema.

## Rules

**Prefer a well-used, documented dependency over our own code.** Writing it
ourselves needs a real reason, stated in a comment: a measured problem with the
library, or a dependency wildly out of proportion to a few lines. `scipy`,
`imagehash`, `pgvector`, `transformers` and `Pillow` already carry the load
here — reach for them before writing an algorithm.

**Comments record why, not what.** The bar is set by the existing ones: they
name the bug, the measurement, or the alternative that was tried and rejected
("0.71s decode + 1.66s preprocess against 1.07s on the GPU", "one truncated
derived PNG stalled the whole pipeline for nine hours"). A comment that
restates the code is worse than none. When you change behaviour that a comment
justifies, update the comment in the same edit.

**"No significant difference" is not a result until it has a bound.** A test
that finds nothing has two readings - the effect is absent, or the probe is
blind - and only a minimum detectable effect or a TOST tells them apart. The
llama.cpp preprocessing swap was cleared this way: equivalent within +-0.005
cos, which is a thirteenth of what a *wrong* subject costs on the same scale
(docs/measured/throughput.md § 14s). Quote the bound and what it is a fraction of, never
the p-value alone.

**A kill-gate is measured on a sample before the pass it gates is booked.**
Entry 23 sat behind "blocked on a card slot" for a 4h30m corpus re-tag, and the
number that killed it was one 400-element forward pass with no column, no
migration and no card window (docs/measured/tag-verification.md § 14u). The same shape retired
`embed-image`'s unknown cost: 6,000 images said 61.5 img/s, so a 845,414-row
pass is 3.8h and not a guess (§ 14v). If an entry's yardstick can be asked of a
few hundred rows, it is not blocked on anything.

**And check what the label means before quoting an AUC on it.** On
`verify.triples(source='tags')` "true" *means* "the tagger wrote it", so any
scorer derived from the tagger's own threshold separates the classes by
construction: wd's probability scored 0.8546 pooled and **0.3382 - below chance
- on the subset where the threshold had not already given the answer away.**
Quote the non-circular subset, or the number is measuring the label.

**Throughput is a requirement, not a nice-to-have.** The corpus is **7,924,033**
live images (2026-10-02; `./status.py` has today's - it halved when v31's
reject tier was retired and has grown ninefold since, so an older count in a
comment is the corpus a rate was measured on) on one 4070, so a stage's
per-image cost decides whether it can run at all: 0.145s/image is 13 days,
4.65s/image is 14 months. Before adding or
changing a stage, measure its rate and say what it implies corpus-wide. Never
let decode or preprocessing sit on the thread that is about to wait on the GPU
(`util.tmap` exists for this), and prefer a pass that reuses vectors already
stored over one that re-reads the files.

**A rate is not a measurement without the card's utilisation beside it.** The
vision captioner sat at a stable 85 img/min for two weeks while `nvidia-smi`
said 45% and 135W of a 200W cap — its llama-swap entry was auto-fitting a third
of the layers onto the CPU. `-ngl 99 -c 8192 --cache-ram 0` was 200 img/min for
no code at all (docs/measured/throughput.md § 14f). A stage that owns the GPU and does not
saturate it is doing work somewhere else, and a stable number is not evidence
of a ceiling. The flags live in `/home/juli/llm/llama-swap.yaml`
for the LLM stages, so a slow stage here can have its cause in another repo:
read `logs/llama-server.log`'s `print_timing` lines against `nvidia-smi` before
concluding the model is the limit. That check found the same thing again on the
merge endpoint and it was worth 9.2x (§ 14g) - but note *which* half of entry 19
was right: reading the card was right, and the fix the entry confidently
proposed (`--n-cpu-moe`, which only moves decode) would have been 1.6x at best.
**And check the age of the build before theorising about its behaviour**: the
caption server aborting every sixteen minutes was a fixed upstream bug
(#26574, a cuBLAS handle shared across concurrent streams) that
landed one day after our llama.cpp was cut, and a day went into treating it as
ours to report. `git -C /home/juli/llama.cpp-head rev-list --count HEAD..origin/master`
is the ten-second version of that question - `llama.cpp-head` is the build the
wrapper serves; `/home/juli/llama.cpp` is the retired one and answers it wrong
(§ 14cc). The rebuild was worth 1.26x on its own (docs/measured/throughput.md
§ 14s), and the next one was -2.7% and was not adopted.

**One llama-swap entry serves two stages, so bench a config change on
every path it touches.** `caption` and `artist-focus` both talk to `qwen3-vl`
(and `attrs` did, until it was retired on 2026-10-16), which is deliberate - it is what stops the pipeline swapping the
card's contents every time the scheduler alternates lanes. It also means a
config that measures faster can be broken: `-np 8` ran **480 rows of `attrs`
text with no error and segfaulted the server the first request that carried an
image** (§ 14g). Text is not a proxy for the vision path, a 200-image run is not
a soak, and `concurrencyLimit`, `-np` and `attrs.PARALLEL` (which `caption`
imports) are one number written in three places - llama-swap 429s the surplus in 5ms
rather than queueing it, so a client that leads the server just fails.

**A duplicate is a relation, not a surplus image.** The cosine cannot tell a
copy from a recolour from an animation frame - all of them sit at p50 0.98980
(docs/measured/duplicates.md § 13) - so nothing decides this by threshold any more.
`variants.py` proves `copy` and `recolour` exactly and groups them; `/pairs`
asks a person about the rest. A recolour is kept: it is a second answer to the
colour half of what the generator conditions on, the embedder fine-tune's best
positive pair, and part of a free segmentation (`variants.parts`). The
over-weighting it causes is a sampling problem, not a storage one. **Nor is a
suspected duplicate retired on a cutoff**: one `pad dupes --apply` did that to
417,268 images and a third were not copies (docs/measured/duplicates.md
§ 14by). A suspicion is a `dupe_edges` row between two ids (an id survives
retirement and restore), and every stage runner works it last through `dupes.last()` - an
ORDER BY, never a WHERE. `--apply` retires proved copies and nothing else:
equal `sha256`, or equal `pix_sha` whose *original* files decode equal, because
`pix_sha` hashes what `clean` wrote and 161 files it made equal were not
(§ 14cj). A person's reject takes the file's byte copies with it
(`ingest.retire_copies`).

**A label deck or a training set draws only from images that pass both gates.**
That is `state = 'live' AND {pg.gate_sql()}`. The medium half is
`human_medium` / `pix_conf`. The reject half is `state = 'live'` itself: the
`reject` stage retires live rows over its cut (5.48M by 2026-10-07), so a
live row has survived it. Two different things use the word "reject", and
the other one is not a gate. Suspects' `tier = 'reject'` retires nothing,
since 2026-10-07 gates nothing, and since 2026-10-09 nothing writes it: the
stage is retired and the column is history (§ 14ii). It has meant "not certified clean" since
REJECT_SEARCH went off on 2026-09-14 (v38's P(bad) >= 0.0143), which was 79%
of live rows and 78% of pixeljoint, and as the captioners' gate it held 4.1M
live rows uncaptioned beside an idle card. So `pg.gate_sql()` no longer reads
it, and a train tier is a low cut on `reject_p` certified when a generator
needs one. The gate is applied to the deal, to the deck's serving query and
to the training rows, because each is filtered separately.

There are two exceptions. The first is the decks that grade the gates
themselves: medium, suspects/holdout/rejectlike, and readgate. They exist to
see the rows on both sides of the gate. The second is a stated reason in a
comment, for example a probe whose question is how a model fails on bad
images. Before you deal, count the gated pool, and widen the slice rather
than drop the gate if it is short (`objects.deal(width=)`).

**Never delete an image or a row.** Rejection is `ingest.retire`: the same row
with `state = 'rejected'` and a `reason`, its id, vector, captions and edges
untouched, and `pad restore` is one UPDATE back. A too-aggressive rule is
otherwise unrecoverable, and several have been. So every query over `images`
says which state it means (`pg.LIVE`; `pg.pending()` adds it). The
file's bytes are the exception and only through `pad purge`: what makes a
rejection reversible is the row, the url inside its `meta` and the stored
vector, not the copy on disk, and 1.47M of those copies were 130 GB of
a 91%-full nvme (§ 14ds). `derived/` goes the same way - it is one `clean`
re-run - but a *live* image's file is never touched by anything.

**A derived file that would be a copy of the original is not written.** `clean`
writes one only when it changed the pixels; otherwise `clean_path = path`, the
state an unreadable file has always landed in. 71% of `derived/` was a **1.01x
re-encode** of a file already on disk - 2.66M files, 326.5 GB of a 1.34 TB
store - and the rest is lossless **WebP**, 0.34x the PNG and *faster* to read
back (§ 14dt). Two rules come out of that pass and are easy to undo by
accident. `exact=True` on every WebP write, or libwebp zeroes the RGB under
fully transparent pixels and 4% of the `variants` hashes silently move. And a
row cannot tell you whether its original was capped - `images.width` is already
post-`fit` - so anything deciding that a path is safe to hand to
`variants.signature` or `groups.cells`, which open it *without* `fit`, asks
`Image.open(path).size` and not the row. Byte-identical originals share an
inode (`pad purge --link`, 107.9 GB): no row moves, and `rsync -H` keeps it.
The three passes together were **518 GB** of a 1.34 TB store.

**Keep [TODO.md](TODO.md) current, best entry first.** It is the ranking and
nothing else: each entry is its own file under `todo/`, and a finished one
moves to `todo/done/` keeping its number, so editing an entry never touches
another's words. It is the backlog and
the record of what was already tried: finish something and delete its entry,
learn something that changes an entry's worth and move it, rule something out
and replace it with a measurement in `docs/measured/README.md`. "Best" is expected
value **per hour of work** - a change that lifts every stage outranks one that
polishes a single one, and a half-hour fix outranks a bigger question that
costs days of card. Every entry opens with the same four lines - **Status
quo**, **Improvement** (with its yardstick), **Code ready**, **Time** - so two
entries can be compared without reading either in full; an entry with no
yardstick is not ready to work on.

**A phase that prints nothing is a phase nobody measures.** `variants.fill`
reports every 2,000 rows and was known to be fine; `variants.group` printed one
dict at the end, and five hours of it was indistinguishable from a lock wait
from outside. Anything that can run for minutes says where it is.

**Every stage must be resumable and must never starve the ones below it.** A
stage is "pending" purely by SQL over columns it writes. A row that fails
permanently has to leave the pending set — heal it or retire it via
`ingest.unusable` — because the scheduler runs the cheapest stage with work, so
one immortal failure stalls everything cheaper than it. This has happened.

**Keep transactions short.** The scrapers, four pipeline lanes (one process
each - `run-all.sh`, § 14hp) and the browser
all write to one Postgres database. Commit per row or per small batch: an open
transaction pins autovacuum and makes every `CREATE INDEX CONCURRENTLY` wait
(`pad browse` held one for five hours - `db.connect` commits its own `SET`s
for that reason), and two lanes updating the same rows deadlock, which
`db.commit_retry` redoes.

## Pixel art is not a photo

Every image library's defaults assume a photograph, and on pixel art each one
is a silent bug. Averaging filters are the defaults in Pillow's `resize`
(BICUBIC), `thumbnail` and every HF image processor. `convert("RGB")` is how
everyone drops alpha. These rules come from what already broke here and from
what § 14eo measured.

* **A measurement reads pixels that exist.** Colour counts, palettes, hashes,
  grids and `pixels` stats run on the native grid (`clean` restores it), and
  any shrink on the way is NEAREST (`features.fit`). BILINEAR, BICUBIC,
  LANCZOS and BOX all invent colours that were never in the palette, so every
  count and hash read after them is wrong.
* **Enlarge by an integer, with NEAREST.** A 16px sprite handed to a 384px
  encoder is otherwise a 24x bicubic upsample, and the whole drawing becomes a
  gradient (`embed._open`). A non-integer NEAREST factor is wrong as well: it
  makes pixels of uneven width. `caption.prepare` is the one function that
  does this. Call it rather than writing another.
* **The model's own final resize is the model's business.** What a model saw
  in training is what it reads best. SigLIP trained on bilinear web images,
  and the textbook pixel-art finish for its last approach to 384 was worse:
  per-axis integer NEAREST, then BOX, cost **-0.010 top-1** on proved families
  (§ 14eo). Correct-for-the-eye is not correct-for-the-encoder. A change to
  what a stored model sees needs its eval *and* a re-embed, because the
  vectors move (p1 cos 0.90).
* **Alpha is not a colour.** The RGB under alpha=0 is undefined: 5.5% of live
  files carry junk there, and `exact=True` keeps it deliberately for the
  hashes. Dropping alpha also shows semi-transparent pixels (10%) at full
  strength. So anything that reads colour masks by alpha. A palette (`P`)
  image with a transparency index goes through `convert("RGBA")` first, or the
  index turns into a colour. A new stage that feeds a model composites onto
  one fixed background and says which. The stored embedders keep
  `convert("RGB")` because compositing measured neutral and would move their
  vectors (§ 14eo). Nor is pixel art's alpha 1-bit. 31% of transparent live
  files have semi-transparent pixels, which are mostly glows and shadows
  inside the sprite rather than on the edge. So a semi-transparent pixel does
  not mark an image as not pixel art (§ 14ep).
* **Tolerance is only for lossy files.** `detect_scale` forgives JPEG noise
  and `pixel_scale` does not (see below). Applied to a lossless file,
  tolerance invents a grid that is not there.
* **Augment inside the medium.** A training transform for pixel art uses
  flips, right-angle rotations, grid-aligned crops and integer scales. Colour
  jitter, bilinear random-resized-crop and arbitrary-angle rotation all make
  images that are no longer pixel art, and they teach the model that they
  are.

## Layout

* `pad/cli.py` — one `cmd_<name>(db, args)` per command plus an
  `add_<name>(parser)` for its flags, wired in the `COMMANDS` dict. Adding a
  command means adding those two functions and one dict entry, nothing else.
  Commands do presentation only; the work lives in the module they import.
* **The generator is `pad/gen/`, and [its README](pad/gen/README.md) is the map.** It has one file per job and
  two run paths, `pad gen-train` and `pad gen-draw`. A TOML recipe is the whole configuration, and it is checked on
  load and on resume. Nothing in it reads an env var: duo6 trained for hours without duo5's recipe because its
  knobs came from another launcher's shell. `probes/iris_*.py` are the measurements that chose its pieces, not a
  second trainer to extend.
* **`browse.py` is the server; the views are `browse_util` -> `browse_views`
  -> `browse_review` -> `browse_dash` -> `browse_label`, in that dependency
  order.** `browse.py` re-exports all of them, so every caller still says
  `browse.<name>` - but a `monkeypatch.setattr` must name the owning module,
  because a function resolves its helpers in its own globals.
* `browse*.py` render HTML; they hold neither a stylesheet nor a script.
  Pico.css is vendored in `pad/static/`, `app.css` beside it is our layer, and
  `label.js` / `pair.js` / `cut.js` / `dupe.js` / `ab.js` are the review
  pages' behaviour - all seven served by `browse.static()`, which is a membership test
  over seven names because everything else this server hands out is named by the
  database. Colours go through the tokens at the top of `app.css`, never as
  literals. **One theme, dark**, pinned by `head()` before the body paints:
  Pico's own dark rules are `:root:not([data-theme=light])` behind a
  `prefers-color-scheme` query, so an OS set to light served Pico's light
  palette *under* our dark tokens, and set after the paint it is a white flash
  on a tool used in the dark. The light half is deleted, not disabled.
* **Nothing in the browse modules is reachable only by typing a url.** Every query
  parameter a view branches on gets a control in its filter bar or a link that
  arrives with it set; `?st=` and `?fam=` were live filters nothing in the app
  could produce. `tests/test_browse_reachable.py` walks the source of every
  `browse*.py` as one tree and is offline, so it costs nothing to keep passing
  - a new parameter means a new `sel()`, `check()` or `scoped()` in the same
  edit.
* **A sub-deck's place in the default `/label` deck is its priority number in
  `browse_label.QUEUE`, and nothing else.** Highest with cards left is served;
  0 is off (by name only). The number comes from what the labels are worth to
  the pipeline, then goes above the rest while work is waiting on them. Do
  not add a second rule (row order, targets, runs) - the comment there says
  what the last three cost.
* **Run `./restart-browse.sh` after changing a `browse*.py`.** The page's HTML
  lives in the running process, so a reload in the browser re-serves the *old*
  view and the change reads as one that did not work. `app.css`, `label.js` and
  `pair.js` come off disk per request and need only a reload. It takes a second
  and every stage the server touches is read-only.
* **One document is one topic, and a long one is a directory.**
  `docs/measured/` is three levels - the topic map, each topic's list of its
  sections with a one-line claim apiece, and one file per measurement at
  `<topic>/<id>-<slug>.md` - and `pipeline.md`, `redesign.md`,
  `generation.md` and `model-research.md` have the same shape: the parent
  file is the index, its parts are files beside it. Citations name the parent
  and the section (`docs/measured/embedder.md § 14ee`), so the parent keeps
  listing every id it owns. Same reason as the TODO split: a grep for an id
  lands on a short file, and two of us can write up different measurements
  without either losing the other's words.
* **A probe whose number is quoted lives in `probes/`; everything else is
  `scratchpad/`, which is untracked.** `docs/measured/` cites the script that
  produced each figure, so those scripts are the evidence and cannot sit in a
  directory that is one `rm -rf` from gone - nine of them had already been
  committed from `scratchpad/` by accident, and one citation
  (`scratchpad/pick2.py`) had already been lost. `docs/` is prose only.
* Imports of torch/transformers/scipy stay **inside** the function that needs
  them. `pad stats` must not pay 4 seconds to load torch.
* **Facets are read through `image_facets`, never off `images` directly.**
  `attrs` ran once per variant family (`groups.rep`, retired 2026-10-16 with
  its facts kept) and the other members
  inherit the colour-independent columns - `pg.FACETS` less `pg.COLOURED` - through that
  view. an `image_facts` row with source `attrs` means "what attrs computed for
  *this* image", and the
  difference is the point: copying an answer into a member would make a re-run
  untargetable and a family split silently wrong. `content_tags` is built on the
  view, so downstream sees inherited facets for free.
* **`pad/pg.py` holds the whole schema; Alembic moves it.** A new column,
  index or view goes in `pg.py` *and* in a revision under `alembic/versions/`,
  applied with `alembic upgrade head` (`pad migrate` only prints the current
  revision). `pad/db.py` is the connection and nothing else. An index on
  `images` is `CREATE INDEX CONCURRENTLY`, which waits on every open
  transaction - stop the pipeline or expect it to hang behind a long pass.
* **A stage's pending set is its predicate in `pg.PENDING` and the partial
  index built from it**, and its "done" is a `*_at` stamp written in the same
  statement as the result. A pass that rewrites a stored input clears every
  stamp computed from it in the same edit (`clean` clears `measured_at` and
  `aligned_at`; every writer of a caption clears `aligned_at`): `notpix` was
  stale on 28.5% of rows because nothing did (§ 14de).
* **Facts are tall, not wide.** A categorical claim about an image is an
  `image_facts` row `(image_id, attr, source, value, conf)` written through
  `pg.FACT`, where `source` says whose answer it is (`human`, `probe:<model>`,
  `attrs`); a float axis is a column of `image_stats`; a scalar the gate reads
  per row (`pix_conf`, `tier`, `human_medium`, `reject_p`) is on `images`.
* **A new column has no index, and `EXPLAIN` is the three-minute check.**
  Every query on the family column was written to be correct and none to be
  fast, so `pad variants` spent **4h47m** electing family representatives with
  a 694k-row scan apiece - 999ms against 0.4ms through an index that already
  existed (docs/measured/duplicates.md § 13c). Run the plan over the queries a
  new column introduces before the pass, not after it; no sequential scan of
  `images` is the bar (redesign.md's yardsticks). The fix is usually a
  predicate, not an index.
* **A vector table does not fit in memory by accident.** `SELECT image_id,
  embedding ... ORDER BY image_id` built 14.5 GB of sorter for a 7.3 GB matrix
  under SQLite, and under psycopg an unnamed cursor buffers the whole result
  set. Order the *ids* in one statement, read the vectors through a named
  (server-side) cursor, and place each in the slot its id already claimed.
  **the whole corpus is a memory budget now, not a constant.** `dupes.vectors`
  is the one loader for a vector table and `dupes.topk_sim` the one matmul -
  both fp16, both with a CPU fallback, and `topk_sim` streams the corpus in
  column blocks because 6.2M vectors are 14 GB, past the card (a whole-matrix
  matmul fell back to CPU and stalled the vec lane 70+ min, 2026-09-23) - and a stage that writes its own instead
  gets the ceiling the corpus passed two million images ago. `suspects._iso` had
  both and was oom-killed 21 times in a day at `MemoryMax=64G`; through them it
  peaks at 10.5 GB (docs/measured/bookkeeping.md § 14du).

* **A shared job has one helper; reach for it before writing another.** The
  2026-09-28 cleanup folded the copies into: `db.utcnow()` for every `*_at`
  stamp (a naive datetime reads as server-local time), `util.device()`,
  `util.cores()` / `util.ram_gb()` / `util.vram_mb()` for what the machine has
  left right now (`util.imap` and `pipeline.fits` size from them, § 14hp),
  `util.ci(k, n)` for any quoted proportion, `pg.FACT` / `pg.CAPTION` for the
  upserts, `attrs.ask` for every llama-swap request, `ingest.images_under` for
  a directory walk, `dupes.vectors` + `dupes.topk_sim` for vectors, and
  `pref.data` / `pref.model` / `pref.weights` for the taste model - `pad/`
  imports nothing from `probes/`. The one exception is on purpose: a probe's
  bootstrap keeps its own seed, because the number it produced is cited.

* **A slow stage is guilty until the scheduler is cleared, and the standalone
  rate is how you clear it.** `embed-text` ran at 53.8 rows/s in the pipeline
  and **147** in a six-chunk loop of the identical code with nothing around it;
  the whole gap was `align`, parked below its `BATCH_FLOOR`, paying a 2.75s
  pending probe ahead of every 1.74s chunk (docs/measured/bookkeeping.md § 10c). Run the
  stage's own runner in a loop before profiling anything inside it - the answer
  arrives in a minute and it is not always in the stage.

## Taking the GPU

**Development work has the highest priority on this machine.** If a probe,
a fit or a bench would finish sooner on the card than on the idle cores, stop
the pipeline and take the card - do not run it slowly beside the pipeline to
spare a backlog that is days long either way (owner, 2026-10-09).

**Stop the pipeline when you need the card; restart it when you are done.**
Measuring a stage against the live corpus beats guessing at it, and a 4070 fits
one model at a time - sharing it with a running `pad run` means an OOM, or a
benchmark that measures contention.

```bash
systemctl --user stop pad-pipeline.scope   # ...work...
./run-all.sh                               # both jobs, idempotent
```

**Run development jobs detached, with `./gpu-job.sh`.** A measurement pass or
a training run started as a plain background child of the shell dies when the
session is interrupted - the whole process group goes, and `nohup` does not
help, because it only ignores SIGHUP. This cost three partial runs before it
was diagnosed (no OOM, `oom_kill` 0: a group SIGKILL, which takes idle
`sleep` watchers down alongside the GPU job, and that asymmetry is how to
recognise it). `gpu-job.sh` wraps the job in `setsid` + `systemd-run --user
--scope`, the same idiom and for the same reason as `run-all.sh`:

```bash
./gpu-job.sh finetune-build .venv/bin/python -m pad finetune --build
tail -f logs/pad-job-finetune-build.log
```

Long passes should also checkpoint their expensive half, so an interrupted one
resumes. `finetune.TEXTCACHE` was 5.5 minutes of text tower and is ~80 now,
written only at the end - and the cache it feeds is stale, so the next text
run starts with this build (TODO entry 152, § 14jl). **A training run
saves on a 30-minute clock of train time, not on a step count**: one
overwritten `last.pt`, plus `best.pt` whenever the intermediate eval improves
(`probes/objects_m2f.py`'s `EVAL_S`). Evals every 2,000 steps cost nothing on
EoMT-S and were 1.8 h on EoMT-L at 896, so when the owner stopped that run at
step 1,400 it had saved nothing.

**Reduced precision is the default on the card; fp32 needs a reason.** The
4070 is Ada (sm_89), and bf16 runs on its tensor cores. Train under
`torch.autocast("cuda", torch.bfloat16)`. bf16 has fp32's exponent range, so
it needs no `GradScaler`, which fp16 does. Load inference models in bf16 (or
fp16 where a model ships in it), and call
`torch.set_float32_matmul_precision("high")` so whatever autocast leaves in
fp32 runs as TF32. A loss that refuses autocast (BCE) stays fp32 with a
comment saying so. The older probes' fp16 + `GradScaler` predate this rule
and are not a pattern to copy.

**FP8 is for inference of a big encoder whose output nothing has stored, and
only compiled.** torchao's float8 on the encoder's Linears is +9-19% on
EoMT-L at bf16's cut quality and +37% on SigLIP2's forward (97.3 against
71.1 img/s) - with `layer.compile()`; eager it is 0.62x of bf16 at the same
100% card. It never trains: it ties bf16 at 0.44 s/step at batch 2 and frees
no memory, because the masters stay fp32. And **a stored embedder keeps the
dtype that wrote its table**: FP8 SigLIP2 is p1 cos 0.9907 to `emb_image`
and -0.0110 [-0.0173, -0.0050] family top-1, the whole cost of § 14eo's
wrong resize, and even bf16 is -0.0060 [-0.0111, -0.0010] against the fp16
that is stored. Check the output is finite before reading the rate - one
Linear (SigLIP2's block 0 `fc1`, PerRow) made every vector NaN at 100.9
img/s (docs/measured/throughput.md § 14il).

**A CPU bench does not need the card at all.** llama-swap's models are
`taskset`ed to the 8 P-cores, so cores 8-19 are idle while the GPU is busy and
`PAD_DEVICE=cpu` runs an embedder there: SigLIP2 measures 55.9 img/min on them,
which is 9 minutes for `EVAL_N`, in parallel with a running pipeline
(docs/measured/throughput.md § 14b). Scoring a challenger under a new name is therefore a
scheduling non-event - do it before arguing about a model card.

```bash
taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 .venv/bin/python -m pad bench embed ...
```

Give LightGBM an explicit `n_jobs` under that `taskset`. Its default took
**241s** for a fit that `n_jobs=4` does in 2.8s on the same cores; without
`taskset` the default takes 4.9s (§ 14ep).

`PAD_DEVICE` is read in one place, `util.device()`, and everything that picks
a device asks it. It also falls back to the CPU when the card is too full to
hand out a context, because most callers run while the pipeline holds the GPU:
a full 12GB is not a reason to kill a pass that CPU can finish, and it *was*
one. The stage models (`embed`, `caption`) pass `fallback=False` - a GPU lane
quietly on the CPU looks alive at a fraction of its rate.

`pad-scrape` is CPU and network only, so leave it up; `./stop-all.sh` takes
both and Postgres too (its 24 GB of shared_buffers, for a shutdown or a RAM-hungry
guest like Strata; sudo), not for development. llama-swap is a third holder
of the card and unloads on its own idle timeout (`attrs.unload()` asks it to).
Nothing is lost by stopping: every stage is resumable by construction, so a
stop costs the in-flight chunk. Leaving the pipeline down afterwards is the
only real mistake - check `./status.py` before you walk away.

## Tests

`env -u PYTHONPATH .venv/bin/python -m pytest`, and the `env -u` is not
decoration: `/opt/ros/jazzy` is on this machine's `PYTHONPATH`, its `launch`
pytest plugin is auto-loaded from there, and a bare `pytest` dies in
`ModuleNotFoundError: No module named 'lark'` before collecting anything. It
reads as the repo being broken and is not.

Tests live only in `tests/` — modules carry no `demo()` self-checks
any more, so there is one place to look and one command to run.

**A bare `pytest` is the offline suite, 27s; run all of it before claiming a
change works.** It was 535s until `conftest.py` capped the thread pools:
LightGBM and torch each took every core, and with the pipeline up every OpenMP
barrier waited on a descheduled thread - one medium round was 228s and is 1.4s.
A test that fits a model and is slow is that, before it is the model.

**While editing, a file's tests are named after it**: `pad/<m>.py` is
`pytest tests/test_<m>*.py`, so `suspects.py` is the eight `test_suspects*`
files and any `browse*.py` is `tests/test_browse*`. A probe is
`tests/test_probe_<name>.py`. A module with no file of its own is tested
where it is used (`aa` and `dither` in `test_pixels`, `caption` in
`test_attrs_order`, `viscache` in `test_visreg`), and `pg`, `db`, `util`,
`ingest` and `features` sit under everything, so an edit there is the whole
suite. A new test file takes its module's name as its prefix.

Anything taking the `db` or `rows` fixture is auto-marked `store`, needs the
live corpus and is deselected by default: `pytest -m store` is 13 tests and 7
minutes, nearly all of it `browse` views over 8M rows, and is for after a
schema change or a `browse*.py` edit. Nothing in either suite needs the card -
`conftest.py` hides it. Prefer
writing a test that builds its own images over one that needs the store.

The offline suite must stay offline. Two tests in it grabbed the GPU through
`dupes.vectors` and died of `CUDA error: out of memory` whenever a caption job
was up - so the documented dev loop was unrunnable during normal operation,
which is the one time you need it. Fixed in the function, not the tests. If a
test needs a device, it goes through something that honours `PAD_DEVICE`.

Before claiming a change works, run `pytest` and say what actually passed. If a
test was already failing when you arrived, say that too rather than quietly
adjusting it — `groups.demo()`'s gradient assertion had been stale for a while,
and the right fix was to assert the defence that exists (`_weak` plus the
embedding veto), not to retune the detector until an old line passed.

## Things that look wrong and are not

* `pixel_scale` in `features.py` is exact; `detect_scale` in `clean.py` is
  tolerant. Two functions on purpose — tolerance applied to a lossless file
  invents a grid that isn't there.
* `db.connect()` hands back sqlite3's surface (`?` placeholders, `r["path"]`
  and `r[0]`) over psycopg. Deliberate: it held several hundred call sites
  still while the query shapes changed. The SQL itself is Postgres.
* `images` holds rejected rows too. `state = 'live'` is not optional.
* Every stage runner's first `ORDER BY` key is `dupes.last()`. On a caught-up
  corpus it looks like a no-op; it is what keeps the 96,084 suspected
  duplicates behind the originals (TODO entry 16), and as a WHERE it would
  strand them pending forever. `tests/test_pipeline.py` fails if a runner
  drops it.
* `emb_image` is SigLIP2's table and the name predates the model registry.
  Changing the `siglip2` repo silently invalidates 17.5M stored vectors —
  benchmark a challenger under a new name instead.
* The GPU stages all require `clean_path IS NOT NULL`. With the lanes running
  concurrently, that dependency is what stops an image being embedded from the
  JPEG-damaged original.
