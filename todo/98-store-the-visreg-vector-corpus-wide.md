## 98. Store the VISReg vector corpus-wide for retrieval: style and author neighbours

* **Status quo** - entry 78's main run finished 2026-09-26 (70,600 steps,
  `visreg/runs/main/step-0070600.pt`). mAP@10 against SigLIP2 on the same rows,
  with a 95% label bootstrap (`probes/visreg_eval.json`):

  | set | n / labels | SigLIP2 | visreg | stacked | stacked - SigLIP2 |
  |---|---|---|---|---|---|
  | held-out authors | 12,333 / 1,500 | .246 | .264 | .283 | **+.037 [+.033, +.041]** |
  | GIF frames | 3,667 / 1,000 | .888 | .890 | .900 | **+.012 [+.007, +.017]** |
  | proved variants | 4,929 / 2,102 | .860 | .673 | .768 | **-.092 [-.101, -.083]** |

  "Stacked" is `[unit(siglip2), unit(visreg)] / sqrt(2)`, so its cosine is
  the mean of the two cosines. The variants loss is recolours alone: copies
  score .995. It follows from the hue-fixed palette nudge, and `variants.py`
  proves recolours by `shape_sha` without an embedding (entry 78,
  `probes/visreg_vardiag.py`). The vector exists nowhere but in probe npzs.
* **Improvement** - an `emb_visreg` table for every live image, a pipeline
  stage that keeps it current, and the *retrieval* consumers switched to the
  stacked vector where their own yardstick says so. The heads are out of
  scope: their gate ran 2026-09-26/27 and closed (below). What this is for is
  style - the held-out-authors row is a same-artist test, and style is a facet
  the generator is to be conditioned on, so authors mAP@10 is the yardstick
  that decides every switch. Two questions, the second answered:
  1. **Retrieval** (image-only neighbours, `/similar`, dupe suspicion,
     `/pairs`): the table above is already the yardstick. What is left is to
     serve a stacked neighbour fast; see the index choice below.
  2. **Heads** (reject, medium pixel/kind, the SEEN four): does appending the
     1920-d vector lift any task? Use entry 51's harness, `probes/multitask.py
     --extra`, with entry 78's rule: a task's CI excludes zero and no other
     task regresses. **The prior is low.** DINOv3-S appended the same way
     (§ 14dh) moved reject by +0.0007 [-0.0010, +0.0024] and pixel by +0.0010
     [+0.0003, +0.0016]. Those two sit at .986/.990, where the CI is ±0.0015,
     so they cannot show much of a gain. Dither was +0.036, but a plain lgbm
     over the existing features already got +0.028 of that.
     This question is a **kill-gate on a sample**: the labelled rows need
     minutes of card, not the corpus pass.
* **Code ready** - partial. There is:
  * `visreg.load` / `visreg.vectors` for the cached rows;
  * `viscache.encode` + `viscache.g1` for a file outside the cache
    (`probes/visreg_eval.py::_ours_frames` is the pattern);
  * `visreg.embed` writing the `(ids, D)` npz that `--extra` reads;
  * a `table=` parameter on `dupes.vectors` / `veto` / `rescore` /
    `semantic` (`groups.cluster_variants` went with `pad group`,
    2026-09-28).

  There is no table, stage, migration or stacked loader. The heads gate's
  harness is ported to Postgres, and `--rows` / `--extra` score a
  representation and the run without it on the same rows
  (`probes/visreg_gate.py` builds the vectors).
* **Time** - the heads gate is ~1-2h of human work and minutes of card. The
  store and the stage are ~a day of human work plus ~1h15 of card (below).
  Each consumer switch is an hour or two, and each is gated on its own
  yardstick.

### Rates, measured 2026-09-26

`step-0070600.pt` embedded 100,000 cached rows in 45s, which is **2,208
img/s**. `nvidia-smi` showed 98-100%, 193-199 W of a 200 W cap and 2.8 GB, so
the card is the limit. All vectors were finite, at batch 512 with 8 workers
under bf16 autocast (`probes/visreg_rate.py`).

| part | rows | rate | time |
|---|---|---|---|
| cached rows on the card | 4,987,575 | 2,208 img/s, measured | **38 min** |
| rows added since the cache froze, CPU encode | ~0.91M (5,900,732 live - cache) | 452 img/s, from `viscache.build`'s log | 34 min, overlaps the card |
| those same rows on the card | ~0.91M | 2,208 img/s | 7 min |
| worst case: every row from files | 5.9M | 452 img/s | 3.6h, CPU-bound |

The 452 img/s comes from the build log, and whether the pipeline was running
during that build is not recorded. Re-measure it on the stage itself. For
comparison, SigLIP2's `embed-image` runs at 61.5 img/s (§ 14v), so on the card
this is **~36x cheaper per image**. For an arrival, the cost is the CPU encode
(~2.2 ms), not the card (~0.45 ms).

**Storage.** 1920 x fp16 x 5.9M = **22.7 GB**, before any index. An HNSW index
over it should be about the same size again; that is extrapolated from
`emb_image`'s index and was not measured. Root has 1.1 TB free (70% used). The
daily backups (last 3 plus ~1 and ~2 weeks old) each grow by the table.

### The heads gate first, because many of its labels have lost their files

Recounted 2026-09-26 after `pad refetch` restored 8,418 labelled files
(`probes/label_coverage.py`). For each labelled image: is there a cache row or
a file on disk (`have`), is the file gone but a url kept in `image_side.meta`
(`url`), or is there neither (`gone`)?

| task | labels | have | url | gone |
|---|---|---|---|---|
| reject, positive (1.0) | 7,306 | **2,290** | 3,224 | 1,792 |
| reject, negative (0.0) | 6,003 | 3,892 | 432 | 1,679 |
| pixel (1 / 0) | 7,279 / 5,247 | 5,043 / 5,193 | 458 / 0 | 1,778 / 54 |
| kind | 3,994 | 3,964 | 0 | 30 |
| outline / viewpoint / dither / edges | 208 / 264 / 810 / 525 | 175 / 224 / 689 / 381 | 8 / 9 / 16 / 77 | 25 / 31 / 105 / 67 |

Before the refetch, reject positives were 21 `have`. Every one of the 5,016
positives still missing is a cell from `sheets/` (4,722), or its dataset dir
is gone (294). The 3,224 `url` rows are the *parent sheet's* url, and the
cutter was deleted in b36f521, so nothing can be fetched there. Three
consequences:

* **Every arm must be scored on the same rows.** `--extra` fills a missing
  vector with NaN for the boosters and 0 for the MLP. With about two thirds
  of reject positives missing, missingness would carry the label, and the
  "gain" would be measuring the purge. Restrict base, lgbm and extra alike to
  rows that have a vector, before the folds are drawn.
* **Reject can be asked now, on 2,290 positives against 3,892 negatives.**
  The positives that survive are the non-sheet ones, so report the gain as a
  gain on that subset. `pad purge` no longer unlinks a labelled file unless
  it is given `--labelled`.
* **Pixel, kind and the SEEN four** can be asked today on the `have` rows. At
  2,208 img/s, ~15k rows is seconds of card; most of the time goes on the
  CPU encode for the rows outside the cache.

### The heads gate, run 2026-09-26: append
`probes/visreg_gate.py` embedded 19,575 labelled rows with `step-0070600.pt`
(sha256 `0247f117e7853fc0…`). 11,817 came from the cache, 1,252 from derived
files, and 6,506 from originals put through `clean.restore` in memory; 2 errored.
The forward pass was 11s at 97% / 191 W. `probes/multitask.py --rows` and
`--extra visreg_gate.npz` were then scored on the same 13,482 rows with both
vectors (reject 6,257 / 2,359 yes), three seeds, with
`probes/multitask_compare.py multitask_visreg_gate.json
multitask_rows_visreg_gate.json`. Each difference is append minus SigLIP2
alone, same arm, same folds:

| task | SigLIP2 best arm | lgbm | stack | best CI clear of zero |
|---|---|---|---|---|
| reject (AUC) | .9631 lgbm | +.0004 [-.0061, +.0076] | +.0039 [-.0030, +.0119] | mlp +.0144 [+.0035, +.0283], to .9636 |
| pixel (AUC) | .9635 stack | **+.0018 [+.0006, +.0030]** | +.0010 [-.0002, +.0022] | lgbm, to .9642 |
| kind (bal. acc.) | .5604 stack | +.0044 [-.0123, +.0218] | +.0004 [-.0168, +.0176] | none |
| outline (acc.) | .7589 solo | +.0151 [-.0490, +.0735] | -.0056 [-.0659, +.0527] | none |
| viewpoint (acc.) | .6872 base | -.0073 [-.0455, +.0279] | -.0044 [-.0441, +.0353] | none |
| dither (acc.) | .8218 lgbm | +.0067 [-.0163, +.0284] | +.0163 [-.0072, +.0389] | solo +.0355 [+.0077, +.0634], to .7954 |
| edges (acc.) | .6127 stack | +.0096 [-.0252, +.0461] | +.0087 [-.0253, +.0453] | none |

No task's interval sits below zero. Read with the bounds:

* **Only pixel gains on an arm that ships.** It is +.0018 AUC, the same size as
  DINOv3-S's +.0009 (§ 14dh) and a wider LightGBM's +.0007 (§ 14df).
* **The other two intervals that clear zero are on weak arms, and they catch
  up rather than lead.** Reject's mlp rises to .9636, level with SigLIP2's lgbm
  at .9631. Dither's solo rises to .7954, below the shipped `image_stats.dither`
  cut's .8069.
* **Reject is a null, bounded to ±.007 AUC on the non-sheet subset.** That
  bound is 4x § 14dh's ±.0015, because only 2,359 positives remain.
* **Kind and the SEEN four stay blind,** at ±.02 to ±.06.

**Replace** (`--replace`: the visreg vector *instead of* SigLIP2's, with the
prompt cosines kept on SigLIP2, since visreg has no text tower; 1,839s,
2026-09-27) clears zero nowhere. lgbm: reject +.0043 [-.0026, +.0127], pixel
+.0013 [-.0001, +.0027], kind -.0089 [-.0283, +.0096], and the SEEN four
within ±.07. So on the heads, the vector ties SigLIP2 when it replaces it
rather than losing to it, and adds +.0018 on pixel when it is appended. The
run's `load()` peaks at ~30 GB and needs the pipeline down: with it up, the
first attempt was a global OOM kill.

**Verdict (2026-09-27): the heads stay on SigLIP2 alone.** Pixel's +.0018
passes entry 78's rule by the letter, and is closed on value: it is +.0007
over the best arm that ships (stack .9635), the size of the wider LightGBM
(§ 14df) and DINOv3-S (§ 14dh), neither of which was adopted, and it would put
a second 1920-d vector on every head's load path. Seven representation changes
now sit inside ±.002 on these heads, so the limit is the labels, not the
vector. The entry is retrieval only: most of the human day goes on the stage
and on serving neighbours.

### What has to change downstream, in order

1. **Pin the model.** Copy `step-0070600.pt` out of `visreg/runs/main/`,
   which a new run would overwrite, and record its sha256 next to the table's
   name. A new checkpoint is a new table (`emb_visreg2`), for the reason
   `emb_image` is SigLIP2's alone: vectors from two checkpoints in one table
   cannot be compared. Re-embedding costs 45 min, so the continuation question
   from entry 78 (~22h for an estimated +.005-.010 on authors) does not block
   this one.
2. **Schema** (`pad/pg.py`):
   * `emb_visreg = vectors("emb_visreg", 1920)`, which is under the 4,000-d
     halfvec index cap;
   * an `images.visreg_at` column like `embedded_at`, so the pending set is a
     predicate on `images` with its own partial index (§ 14dw's under-0.1s
     rule), not an anti-join against the table;
   * run `alembic upgrade head` with the pipeline stopped.
3. **Stage `embed-visreg`** (`pad/pipeline.py`):
   * pending: `live AND clean_path IS NOT NULL AND visreg_at IS NULL`, first
     `ORDER BY` key `dupes.last()` (`tests/test_pipeline.py` enforces it);
   * `viscache.encode` + `g1` on `util.tmap` workers, never on the thread
     that feeds the card;
   * commit per chunk, report progress, and send a file that will not decode
     through `ingest.unusable` so it leaves the pending set.

   `viscache.encode` reads `clean_path`, so it gets the same guard as the
   other GPU stages. The model is 2.8 GB. It must be run in the lane that owns
   the card, and it adds one more model load to the swapping between models.
4. **Backfill.** Take the 4,987,575 cached rows from the cache (38 min of
   card) and let the stage encode the rest from files. `viscache.Cache` is
   frozen by `rows.npz`, so do not rebuild it. Its only use is training.
5. **A stacked loader.** `dupes.vectors(db, "emb_image")` and `(db,
   "emb_visreg")`, both unit-normalised, then `hstack / sqrt(2)`. At 5.9M rows
   that is **36 GB of fp16 in RAM**, against 14 GB for SigLIP2 alone.
   `topk_sim` streams the columns but not the rows it is handed, so anything
   that loads the whole corpus stacked runs in its own scope with a
   `MemoryMax`, as `suspects._iso` learned (§ 14du). A corpus-wide pass can
   instead stream the two matmuls and average the similarities, which never
   builds the 36 GB matrix.
6. **Serving neighbours (`/similar`, `neighbors.topk`).** Stacked cosine is
   the mean of the two cosines, and no single-column HNSW gives that. Choose
   by recall, measured on a sample with `probes/hnsw_recall.py`:
   * (a) the SigLIP2 HNSW shortlists k' rows, which are re-ranked by the mean
     cosine. This needs no new index but can never find a neighbour that
     SigLIP2 ranks badly, and those are the authors-set wins;
   * (b) an expression HNSW over the 3072-d concatenation, which is under the
     4,000-d cap. The index is ~36 GB and its build time is unknown; extrapolate
     it from `emb_image`'s ~20 minutes before booking it;
   * (c) the union of both tables' HNSW top-k, re-ranked by the mean cosine.
     Two cheap indexes, and it misses only a neighbour that neither shortlist
     holds.

   Yardstick: recall@10 against exact stacked search on 1,000 queries. (c) is
   the likely answer.
7. **Dupe suspicion and `/pairs`** (`dupes.semantic`, `veto`, `rescore`,
   `groups.cluster_variants`). Stacked loses .092 on proved families, all of
   it recolours. Those are proved by hash, not found by cosine, but a
   recolour *plus an edit* that `shape_sha` misses reaches a person only
   through suspicion. So suspicion takes the **union** of the SigLIP2 and
   stacked top-k, never stacked alone. That way it can only gain edges, and
   the frames +.012 is the gain it is after. `/pairs` volume goes up by the
   extra edges, so count them on a sample before switching.
8. **Stays on SigLIP2**: every head (the gate above), and, because the
   vector is image-only (§ 14bb) and has no text tower, `align`, `notpix`, search, `medium`'s prompt cosines (`C = V @
   text`), `groups._prompt_vectors` and `suspects.nearest`'s distance
   feature. A head can only *append* the VISReg vector, never replace one of
   these.
9. **Dashboard.** `browse_dash`'s "embedded" KPI reads `embedded_at`. Add a
   "visreg" KPI beside it so a stalled stage shows up.
10. **Docs.** Add a `docs/measured/embedder.md` section with the main-run
    curve and this rate table; the gate's result is § 14ey. Entry 78 is
    in `todo/done/` (2026-10-04).

### The stacking weight, tuned 2026-10-09: it stays 1/2

`[w * siglip2, (1 - w) * visreg]` for w in [0.3, 0.7], picked on a second
sample of 1,500 held-out authors and checked on frames and variants
(`probes/visreg_stack_w.py`, § 14ho). Nothing beats w = 1/2: 0.4 is within
±.0024 of it and 0.3, 0.6 and 0.7 are below it. The author gain replicates on
the new sample, +.0370 [+.0327, +.0414]. w = 0.7 would take the variants loss
from -.085 to -.0165 and cost authors -.0196, which step 7's union already
avoids paying. So the stacked loader is `hstack / sqrt(2)` as written.

**2026-09-27 — whether the store is worth its day is entry 103's call.** The
authors row is a proxy for style, confounded both ways (redrawn subjects,
artists with several styles). Entry 103's triplet deck is the clean eval: if
stacked beats SigLIP2 there too, store it; if only the author proxy moves, the
gain was partly content.
