# TODO

What to do next, best first. **Best is expected value per hour of work**: an
entry that lifts every stage outranks one that polishes a single one, and a
half-hour fix that stops the corpus losing data outranks a research question
worth more and costing days of card. Every entry opens with four lines, so two
can be compared without reading either:

* **Status quo** — what happens today, in numbers.
* **Improvement** — what changes, and the yardstick that decides whether it
  did. No yardstick, not ready.
* **Code ready** — yes / partial / no, and exactly what exists.
* **Time** — in the unit that binds: human hours, or hours of card.

Finish an entry and delete it; learn something that changes its worth and move
it; rule something out and it becomes a section in
[docs/measured/](docs/measured/README.md), so nothing is re-litigated from
memory. Numbers are stable identifiers, cited from `docs/` and the code: a
promoted entry keeps its number, a missing number was spent (the table at the
end says where), and 24 and 27 were folded into entry 5.

The file is cut in two - **Runs without the card** and **Needs the GPU** -
because one 4070 holds one model and the pipeline is mid-pass most of the time.
The split is a projection of the one ordering, not a second ranking.

---

## Where this stands (2026-09-14)

* **The suspects loop is parked at v36** (2026-09-14, § 14dc). Of the 663,428
  images it scored:
  - 578,456 are the train tier: <= 2% bad, ub 2.4%; 1.60% weighted, ub 2.63%.
  - 84,634 are middle.

  516,479 more were retired as v31's reject tier, and 40/40 of them were
  re-read as bad. Pushing the train tier to its 591,628 ceiling adds at most
  2%, so entry 46 waits behind entry 50, which gives the tier its first reader.
* **The corpus is 689,529 live and 1,363,600 in `rejects`** (2026-09-14), the
  first time the retired half is the larger one - v31's reject tier took
  516,294 with it and a reject takes its recolours (652,403 rows carry one).
  Entry 16's restore had brought back 277,508, and since then every proved copy
  has been retired, whether it was restored or already there (§ 14ci, § 14cj).
  Nothing was deleted to get here, so `pad restore --reason` still inverts any
  of it. The per-source breakdown is docs/dataset.md § Scale; what still pends
  is `./status.py`.
* **A duplicate is worked last, never retired on a cutoff.** 96,084 suspects
  sort last in `dupes.last()` after the veto re-scored every edge. `--apply`
  retires only equal bytes, or equal cleaned pixels whose original files decode
  equal. A person's reject takes its byte copies and its recolours with it
  (`ingest.retire_family`, 2026-09-13), sparing any file a person kept.
* **Entry 35 is done:** a person rejected 91 of the top 100 [0.836, 0.958]
  (§ 14ck). **Entry 39's gate passed, weakly** (§ 14cg). **Entry 42 is
  declined:** the merge gain does not clear zero (§ 14ch).
* **Entry 44 is done** (§ 14cp): `retire` writes the vector to `emb_retired` on
  its way out, and `--recover` re-embedded the 4,829 already orphaned, so the
  labelled set is 4,584 rejects against the 4 it had. The six-field fingerprint
  it was going to cost was never needed - the card snapshot named the file all
  along. **Entry 45's comparison passes** (§ 14cq): the 450 uniform cards were
  drawn and answered, and at n=754 the vector is **+0.0232 [+0.0078, +0.0390]**
  over the scalars - excluding zero, at the n § 14cp predicted. The winner is
  **both together**, +0.0011 [+0.0001, +0.0021] over the vector alone, so the
  scalars are not redundant and are not dropped. Cutting near-duplicate leakage
  out of the held-out set *widens* the gap to +0.0440, so it was flattering the
  scalars. Nothing is wired: the rule entry 43 certifies is still the scalars.
* **The instruments.** Answer key 2,621 answers; `/pairs` 304 verdicts (174
  copy, 76 recolour, 32 different, 22 frame); caption ruler 866 `gt-opus`
  subjects plus ~50 verdicts per captioner.
* **The measurement log is split by question** into `docs/measured/`, with an
  index that marks every correction.
* **Three stages became two** (2026-09-14). `dither` + `aa` are one `pixels`
  stage off one decode, 1.35x for identical answers (§ 14dd); `notpix` is
  folded into `medium`, which computed its score as a by-product all along
  (§ 14de) - and that merge found `stats.notpix` stale on 28.5% of rows since
  the § 14l re-embed, now repaired. `emb_naflex` (5.5 GB) and `idx_unfaceted`
  are dropped, and `browse.py` is five modules with its javascript in
  `pad/static/`.

**The method lessons, one line each** (each cost a wrong conclusion or a
booked pass):

* Split by source or class before quoting a difference (§ 14af, § 14ah, § 14ai).
* Ask a kill-gate of a few hundred rows before booking the pass (§ 14u, § 14ah).
* Read the card while the stage runs (§ 14f, § 14g).
* A single-process bench of a CPU stage is a floor, 1.4x low twice (§ 14am).
* A phase that prints nothing is a phase nobody measures (§ 13c, § 10b, § 10c).
* A hand-labelled queue is its own residue, not a clean population (§ 14bk, § 14bl).
* A bar without its bound is decoration, and a perfect run is where a point
  estimate misleads most (§ 14bh).
* Re-derive a pre-registered bar when the population under it changed: 23
  pairs became 54 and "clears chance" became "clears the majority" (§ 14cg).
* A filter on a column an audit wrote is only as complete as the audit; where
  a proof is cheap, filter on the proof (§ 14ci).
* A pending set over the columns a stage *writes* is only resumable while its
  *inputs* are immutable: the re-embed left `stats.notpix` wrong on 28.5% of
  rows and unable to re-pend (§ 14de).
* Read the row before pricing a probabilistic join. The snapshot had held the
  path since the day it was written, and a 70.5% fingerprint was specified,
  measured and nearly booked around a field nobody re-read (§ 14cp).

# Runs without the card

## 50. The train tier has no reader

* **Status quo** — v36 froze a train tier of 578,456 of the 663,428 images it
  scored: 14/990 pooled cards rejected, 1.60% weighted, ub 2.63% (§ 14dc). It
  exists only as `t_train` in `v36.json`. Nothing downstream reads it, so the
  training set is still "every live image". 25,832 live images sit outside the
  scored population: 4,888 answered (4,864 keeps), the holdout, and rows with
  no vector.
* **Improvement** — `pad suspects --train v36` lists the tier the way
  `--retire` lists fires: live images whose frozen score is <= `t_train`, plus
  the person's keeps, minus the holdout. It is written once beside the model,
  like `v9.retire.txt`, so a later round cannot move the set under a training
  run. Images ingested after v36 are listed apart: the bound was read on the
  population v36 scored, not on them. Yardstick: the listed fresh count equals
  v36's `train`, 578,456, less what was retired or answered since.
* **Code ready** — partial: `score_all` scores a frozen round, and
  `retire_fires` has the list-then-apply shape. The listing is not written.
* **Time** — an hour. No card.

## 51. One model for every per-image judgement: the harness, on stored SigLIP2

* **Status quo** — six per-image tasks, each a separate head. Scored against
  what a person answered:

  | task | labels | head today | score |
  |---|---|---|---|
  | reject | ~18.3k suspects cards | LightGBM over 21 z-scores, cosine and vector | AUC 0.994 on the test deck (§ 14cw) |
  | pixel art | 5,645 | `medium.py`, LightGBM | AUC 0.987 |
  | kind | 497 | `medium.py`, logistic | balanced accuracy 0.729 (§ 4g) |
  | outline | 226 | NaFlex probe | 0.791 |
  | viewpoint | 333, 35 of them `perspective` | probe | +0.021 over its baseline, not shipped (§ 14ak) |
  | dither | 890 | `stats.dither` | 0.761 |
  | edges | 571 | per-source rules | 0.44 in r/PixelArt against a 0.568 majority |

  No head reads another task's labels, except `medium` taking suspects keeps
  and `p`.
* **Improvement** — the owner's idea (2026-09-14). One model with an output per
  task might gain from correlations between labels: a `p` keep is a
  not-pixel-art kind, and 3D renders are `perspective`. Excluded on purpose:
  - arithmetic, which is exact (pixel_scale, colours, aa, noise);
  - relations between two images (pairs, dupes);
  - verdicts on a caption rather than the image;
  - the sheet cut, which is geometry, and has 260 of 262 answers "sheet".

  Two heads over the same stored features (SigLIP2 vector, the suspects
  scalars, medium's 122 prompt cosines):
  - (a) per-task LightGBM with the other tasks' out-of-fold predictions stacked
    in;
  - (b) a shared MLP trunk with one output per task and a loss masked where a
    task has no label.

  Each head is scored per task against today's head, paired, with a 95%
  interval, on today's protocol for that task:
  - reject: `probes/suspects_search.py`'s folds, 3 seeds, near-copies of the
    test side removed; AUC and log loss. The test deck is spent (§ 14cw), so
    none is re-quoted.
  - medium: family folds (`probes/medium_features.py`).
  - SEEN: `facets._fit`'s variant-grouped folds, strict and lenient
    (`facets.agree`).

  Also report the corpus scoring rate and each task's label count, since some
  may need more cards (the owner expects it). **Adoption is the owner's call
  per task once results exist.** A clear gain on one task or on efficiency is
  enough; a task that gets worse keeps its current head. This arm is also the
  baseline entry 52 is read against.
* **Code ready** — partial:
  - fold, interval and near-copy code in `probes/suspects_search.py` and
    `probes/medium_features.py`;
  - labels in `suspects._training`, `medium.labels` and `attributes`.

  Not written: one loader joining those per image with a missing-label mask,
  the stacked arm, and the MLP.
* **Time** — about a day. Minutes of CPU or card: every input is stored.

## 48. Does a tier wipe out a style? Clusters that empty out

* **Status quo** — nothing measures *which* images a tier drops, only how many.
  v36's train tier leaves out 84,972 of the 663,428 it scored (§ 14dc).
  `image_facets.style` is filled on ~5k images, so it cannot answer.
* **Improvement** — the owner's neighbourhood idea (2026-09-13): good images
  dropped at random are noise; good images dropped together, with their whole
  neighbourhood, are a style lost. `MiniBatchKMeans` with ~1,000 clusters over
  the SigLIP2 vectors; per cluster, the share of members reaching the train
  tier; cards dealt from the clusters that empty out. Yardstick: of the emptied
  clusters, the share a person would keep - a photo cluster *should* empty, a
  kept one is the loss. Its bar is set when the first numbers exist. SigLIP2
  groups by content more than rendering, the known weakness of the proxy.
* **Code ready** — no. Read it on v36's frozen scores, the tier entry 50
  lists.
* **Time** — ~half a day. The clustering pass over 1.39M x 1152 is unmeasured:
  time it on 100k first.

## 16. Duplicates are tracked and worked last, never retired on a cutoff

* **Status quo** — the mechanism has run end to end (§ 14ce, § 14ci, § 14cj).
  `dupe_edges` holds every retirement by path, and `dupes.last()` is the first
  ORDER BY key of all fourteen runners (+0.2 to +0.4s a selection, pinned by
  `tests/test_pipeline.py`). The veto re-scored 147,912 edges and left **96,084
  suspects**. Every proved copy is retired (115,721 today), and inside a stage
  no original waits behind a suspect.
* **Improvement** — (1) Across stages a suspect still goes first: the CPU lane
  ran 21,190 suspects through `stats` while 2,114 originals waited in `sign`
  (§ 14ce). Whether that is worth a scheduler change is open, because the delay
  lasts about as long as those suspects take in `stats`. Yardstick: originals
  pending behind a suspect in another stage of the same lane, from
  `probes/dupes_last.py`. (2) A threshold and N-way groups set by a person in
  `/pairs`, stored as entry 41's `membership`.
* **Code ready** — no for either.
* **Time** — an hour for 1, a day for 2.

`embed-text` carries +0.21s of ordering on a ~1.74s chunk. A chunk multiplier
like `_align`'s would amortise it; measure it standalone first (CLAUDE.md,
§ 10c).

What stays closed: `copy` and `recolour` are proved predicates (99/99 and 38/38
hand cards, § 14by); `frame` against `different` cannot be handed to an
embedding at any n (§ 14bk) and is entry 39's.

## 43. A rule that may reject without asking, certified on its own fire set

* **Status quo** — v9 retired its 3,642 live fires on 2026-09-12, the first
  rule here ever to reject without asking. A person walked the `/outliers`
  axis views on 2026-09-11 and rejected ~430 (after byte copies): many on
  `dom_share`, a lot on `brightness`/`luma_range`, some on `sat_std`,
  `cast_rg`, `hue_conc`, `edge_density`, `aspect`, `n_colors`, `emb_iso`, a
  few on `colorfulness`/`noise`, none on `contrast` or `area`. Entry 35's
  cosine ranking was 0.91 [0.836, 0.958] at its top 100 (§ 14ck).
* **Improvement** — a logistic over every outlier z plus cosine to the
  nearest frozen reject, relearned each round of hand filtering (single axes
  and cosine cutoffs are ruled out, § 14cl).
  Yardstick: **exact two-sided 95% lower bound >= 0.95 on a uniform sample of
  the frozen rule's fire set, twice** (72/72, or ~93 with one miss), byte
  copies of a frozen reject excluded: the round's own `v<N>:top` row, then
  the next deck's `certify:v<N> fresh` row.
  Only then a pipeline filter; until then it retires nothing. v9 is the first
  rule to meet it and be spent: `v9:top` 147/148 (lb 0.9629) then
  `certify:v9 fresh` 123/123 (lb 0.9705).
* **Code ready** — partial: `pad suspects` draws the pilot (both
  tails per axis in rank bands, cosine bands, 20 random) with each card's z,
  raw and cosine snapshotted into `image_probes`, because a reject loses its
  `stats` row and vector; `/label?q=suspects` labels it. `pad suspects
  --certify RULE --n 92` draws a uniform cohort from where
  `suspects.RULES[RULE]` fires (own attr, so pilot cards join it; the pilot's
  retired rejects re-read from their snapshots) into the same queue, and the
  deck's tally reads `certify:RULE` with its exact interval. Drawn 2026-09-11
  22:31: **138 cards** against 1,249 frozen `manual_review` rejects, all
  answered. The fit is `probes/suspects_fit.py` (§ 14cl): no single axis and
  no cosine cutoff can pass (rejectlike's cos >= 0.9995 band is 0.937
  [0.884, 0.971]; raw `dom_share` = 1 is 14/17), and a logistic over all z plus
  cos beats the best axis held out by +0.042 AUC [+0.019, +0.060]. Its
  candidates: `>= 0.9` fires on 38,135 (deck 18/18, 9 known keeps), `>= 0.95`
  on 14,536 (14/14, 8 keeps). **Now a loop** (`suspects.next_round`, the
  person's call on 2026-09-11): each round fits on every answer, freezes the
  model as `v<N>` in `store/suspect_models/` with its threshold at the top
  5,000, and deals 100 uniform from that fire set, 20 from ranks 5k-20k and 20
  random. The person filters by hand; the `v<N>:top` row is the frozen rule's
  first look on cards its fit never saw, and a first pass puts
  `certify:v<N>` (100 fresh cards, same frozen rule) into the next deck. An
  emptied deck deals the next round from `/label?q=suspects` by itself
  (`browse.suspects_round`, via gpu-job.sh). The bar is two-sided, as
  `dupes.low` reads it: 72/72 clean, not the 59/59 above. Seven rounds in
  (§ 14cm): 1,326 cards, held-out AUC 0.853 -> 0.948. The four 100-card bands
  could not pass at all (99/100 is 0.9455, read three times), so `TOP_CARDS`
  is 150 - and **v6 has now passed twice: 149/150 (lb 0.9634) then
  `certify:v6 fresh` 126/127 (lb 0.957)**, the first rule to clear both looks.
  v7 cleared its first at 148/150 (lb 0.953). The person puts their own slip rate at one or
  two per 150 and reads the bound as it stands: symmetric slips understate a
  precision above 0.5, so this is the conservative direction. A group
  (`meta.url`, the OGA submission) is certifiable as a rule too:
  `--certify group:<url>`, which is the unbiased per-group rate the 20-card
  random bands cannot reach. The first one answered - 144 cards from
  `lpc-expanded-sit-run-jump-more` - reads **0.708 [0.627, 0.781]**, so no
  submission-wide rule: a group is a feature for the fit, not a rule to fire.
  **One derived feature added on 2026-09-12** (§ 14cn), from the person's "I
  reject small and/or blurred objects": `opaque_area`, the log of
  `width*height*(1-alpha_ratio)` - the size of the *drawing*, where `area` is
  the size of the canvas, and outside the span of the other 21 features. Worth
  **2.15x the fire set at the same held-out cut** (17,979 -> 38,642 unanswered
  images at precision 0.99) for no pixel pass, AUC 0.9414 -> 0.9579, and it
  refits at -3.028, the largest weight in the model. `colors_per_px` was
  measured beside it and not taken (-0.030 recall). Blur and anti-aliasing
  proper are unmeasured and now behind a harder gate: a 1.2M-image pass that
  must beat `n_colors`, `edge_density` and `pixel_scale` incrementally.
  **v6 cleared both looks and was allowed to lapse unretired** (the person's
  call, 2026-09-12): dealing v9 spends its standing, and the 4,568 images it
  fires on are caught by the fuller model anyway. A rule retires its 5,000 and
  no more, against **427k-590k rejectable images corpus-wide** (pooled random
  strata, now 101/280 = 0.361 [0.304, 0.420], § 14co). The loop is the
  instrument, not the cure - and § 14co prices how far it can be pushed: the
  five certified rules reach **0.83%** of that mass, the precision profile is
  perfect out to rank 10,000 and still lb 0.9521 at 30,000, and below rank ~300k
  the ranking carries no detectable signal at all. Entries 44 and 45 are the
  successors: keep the vector a retire deletes, then build the instrument that
  needs it.
  **That step is now written and spent once** (`suspects.retire_fires`, the
  person's call, 2026-09-12): `pad suspects --retire v9` lists, `--apply`
  retires exactly the listed ids. Two invocations on purpose - the fire set
  shrank 3,904 -> 3,642 *within one session* as the deck ate into it, so
  enumerating again at apply time would retire a set nobody approved. The gate
  is `_certified`, a pure function over `tally` rows requiring both looks over
  BAR and failing closed on a missing key (`tests/test_suspects_retire.py`).
  **v9 retired 3,642** of its frozen 5,000; the rest had already been answered
  by rounds 10-13. Reason `reject_suspect:v9`, which no other reason shares a
  prefix with, so `pad restore --reason 'reject_suspect:v9'` is an exact undo.
  Excluded and worth keeping excluded: anyone a person answered (0 here - which
  covers the `p` answer for free, since notpix is a *keep* carrying its own
  verdict) and anything ingested after the model froze (0 here).
  **The check that had to pass first** (`probes/suspects_drift.py`): `t` is
  frozen but the z it scores are pool-relative, so retiring tail members shrinks
  the robust scale and inflates every survivor's z - a mechanism for images that
  were *below* `t` at freeze to drift into the fire set having never been in the
  certified population, and one `added_at` cannot catch. On 1,003 live
  snapshots: 199 fire then and now, 2 fired then and not now, **0 drifted in**.
  Disagreement 0.0020, all outward, which only ever shrinks a retire set. Note
  this is not the cross-model Jaccard (v9/v10/v11 top-30k overlap 0.774-0.858,
  which is why rank bins still do *not* pool into a cut): one model, two
  instants, and the two questions have opposite answers.
  **What the retire cost, and it is not nothing**: it took 197 *unanswered*
  cards with it, because a later round's strata overlap an earlier round's fire
  set heavily by construction. `v13:top` was drawn at 150 and **is now n=77**
  (0 had been answered, so no labelling was wasted); `certify:v12` fell to n=51
  of 150 (35 answered, 64 lost). Both remnants are still uniform over their
  rule's *live* fire set - all 77 and all 51 were re-checked to sit inside it,
  and the images that left are gone from what those rules could retire today -
  so they are valid, just
  smaller. What is lost is margin: `v13:top` at 77/77 is lb 0.9532 and **one
  miss kills it** (76/77 = 0.9298), where 150 survived two (148/150 = 0.9527).
  `certify:v12` was worse - 51/51 is 0.9302, so v12 could not have cleared the
  bar at all. Read a truncated `v<N>:top` with that in mind: `tally` prints the
  bound without knowing the draw was 150.
  **Both topped up** (the person's call, 2026-09-12): `--certify v12 --n 150`
  took that cohort to 300, and `--certify v13 --n 150` opened v13's second look
  early - legitimate, because `_certified` reads `v13:top` and
  `certify:v13 fresh` as separate looks that must each clear. 541 cards pend.
  **A topped-up cohort's headline row is not its certification, and the jump is
  startling**: `certify:v12` went 35 -> 87 answered the instant it was drawn,
  because `certify` deliberately admits images that already hold a deck verdict
  - and those are the verdicts that *fitted* v12, concentrated where it fires
  hardest. So `certify:v12` reads 87/87 (lb 0.9585) while the row that counts,
  `certify:v12 fresh`, is **12/12 (lb 0.7354)**; v13 is 44/44 against a fresh
  11/11 (lb 0.7151). The 141 and 99 live-unanswered cards are what grow those
  fresh rows, and a fresh row needs ~72 clean to clear. Quoting the cohort row
  instead of its ` fresh` row would certify a rule on its own training answers.
  **Counting trap, cost an hour**: `certify` reuses the stored `value` of a
  retired image's snapshot, which keeps that card's original `stratum`, so 83 of
  `certify:v12`'s 300 rows say `v10:top`, `v9:top`, `v12:rank:0`... Group a
  cohort by `coalesce(json_extract(value,'$.stratum'), attr)` and it reads 122
  when it is 150. `tally` is right because it groups certify rows by `attr`
  alone. Relatedly, any `json_extract` over `image_probes` must be guarded by an
  `AND attr = ...`, never an `OR` beside it: the 622k `outline` rows hold
  non-JSON values and SQLite raises `malformed JSON` on the whole query.
  A guard excluding images that hold an unanswered certification card was
  considered and **rejected**: it would make the eligible set a function of
  which cards happen to be pending, which is exactly the coupling the frozen
  list removes, and it would spare certain rejects at lb 0.97 in order to ask a
  person about them again.
  **The deck now samples everywhere, not just the top** (2026-09-12): the
  strata are rank decades of the fresh score order (`RANK_BINS`, 1k/3k/10k/
  30k/100k/300k/end) at 40 cards each, which is 450 a round against 190, and a
  bin pools across rounds because 40 never reaches a bound. Score quantiles
  were the obvious choice and are useless here - the scores are top-heavy
  enough that deciles put ~99.6% of the corpus in one bin. Retirement then goes
  per bin on that bin's own lower bound, which is what puts the false deletions
  in the marginal bins by construction rather than by hope. Corpus recall as a
  *fraction* is a different budget - sum(N_b * p_b), dominated by the bottom
  bin - and pinning it to +-5% is ~3,000 uniform labels, so random stays a
  20-card trickle and retirement is reported in absolute images.
  **A third answer on the card**, `p` (2026-09-12): not pixel art, but keep -
  a photograph, a UI screenshot, a diagram the generator or entry 13's
  detector can learn from. It counts as a keep, so a bin that would retire one
  fails its bound; the category lands under `reject_suspect:notpix` and
  deliberately *not* under `is_pixel_art = 0`, which the subject and tags
  queues both read as "stop asking about this".
* **Time** — `emb_iso` recomputed first (2.2h on cores 8-19 beside the live
  pipeline, 177 rows/s against 182 timed standalone), the reject embed (23 min
  on the same cores, 1,249 files), then 138 pilot cards and ~800 certify
  cards: two to four rules, not twelve.

## 39. Can a VLM tell an animation frame from a different sprite?

* **Status quo** — the gate passed, weakly (§ 14cg). qwen3-vl shown both images
  of each of 54 labelled pairs (22 frame, 32 different): balanced accuracy
  **0.642 [0.537, 0.744]**, AUC of P(same) **0.670 [0.521, 0.810]**, against
  chance for both towers (§ 14bk). It answers "same" to about two thirds of
  the different pairs.
* **Improvement** — labels, not model: at n=54 the AUC interval is ±0.145.
  Yardstick: AUC lower bound at or above 0.70 on at least 150 frame/different
  pairs, with the P(same) threshold fitted on half and read on the other,
  before any corpus pass is priced.
* **Code ready** — yes: `probes/frame_gate.py`, and `/pairs` for the labels.
* **Time** — a person working `/pairs` until ~100 more frame/different verdicts
  exist, then a minute of card.

## 41. One schema for facts, one for relations

* **Status quo** — "what is true about this image" lives in four shapes (ten
  paused columns on `images`, wide `stats`, the tall `attributes` and
  `image_probes`, and `facets.measured()` stored nowhere) and "these two are
  related" in six (`pix_sha`/`shape_sha`, `variant_id`, `group_id`,
  `images.sheet`, `meta.$.sheet_of`, and now `dupe_edges`; architecture.md
  § 3, § 4). A new `stats` axis is an `ALTER TABLE`, a hand-edited pending
  predicate and a refill; wd-tagger's tags - the one axis on every image - are a
  comma list the `/label` draw cannot `GROUP BY`.
* **Improvement** — two tables in the shape `captions` and `align` already
  chose:

  ```sql
  CREATE TABLE image_facts (image_id INTEGER NOT NULL, attr TEXT NOT NULL,
      value TEXT NOT NULL, conf REAL, source TEXT NOT NULL, at REAL NOT NULL,
      PRIMARY KEY (image_id, attr, source));
  CREATE TABLE membership (image_id INTEGER NOT NULL, group_id INTEGER NOT NULL,
      PRIMARY KEY (image_id, group_id));
  ```

  `image_facts` absorbs `attributes` (`source='human'`), `image_probes`, the
  paused columns, `stats.dither`/`aa`/`notpix` and the tags (`attr='tag'`);
  `membership` takes sheet, variant and animation groups and deletes
  `meta.$.sheet_of`. `dupe_edges` stays a pair table - a suspicion is not a
  membership - and grouping it is entry 16's third part. **Yardsticks:**
  nothing moves (row counts per (attr, source) and `image_tags` identical on
  10,000 sampled images); no new scan class (`EXPLAIN QUERY PLAN` over every
  rewritten query, on a copy, first); `/label`'s draw no slower than 3.8s per
  400 cards.
* **Code ready** — no, but priced (§ 14bu): 20.3M rows, 0.5 GB, one minute of
  insert, every read an index. The read paths to rewrite: `image_facets`,
  `image_tags`, the `stats` pending predicates, `facets.probe`/`_fit`,
  `outliers.run`, `variants.SHARED`, `/label` and `/outliers`.
* **Time** — 2 to 3 days, as one cutover window with the pipeline stopped and
  `./backup-db.sh` first; additive would leave both shapes alive.

In the same window, because it needs the same lock: an ANN index if `/similar`
is ever wanted interactively (brute force is ~14s idle, 280s with both lanes
up). `idx_unfaceted` is already gone (2026-09-14, via the new `db.DROPPED`) and
so is `emb_naflex`, 5.5 GB for a stage retired five days earlier. Do **not** tall-ify `stats`' twelve measurement axes:
the robust z-scores read them as one vector.

## 30. The attribute answer key, and the instruments to score against it

* **Status quo** — `facets.py` sorts every attribute by who can answer it:
  MEASURED (arithmetic), SEEN (`viewpoint`, `outline`, `dither`, `edges`, a
  person in `/label`), SAID (the caption). 2,621 answers.
* **Improvement** — per SEEN attribute, the cheapest instrument that clears
  **precision at a coverage against the 0.86 inter-annotator bar** (§ 14af),
  never accuracy at full coverage.
* **Code ready** — yes: the one-deck draw (§ 14av), `pad probe` →
  `image_probes`, `stats.dither`, `stats.aa`, `tests/test_facets.py`.
* **Time** — a person; no card.

| attribute | state |
|---|---|
| `outline` | **settled**: 0.791 [0.719, 0.852] against a 0.544 majority, shipped on 622,421 rows (§ 14aj) |
| `viewpoint` | **resolved and weak**: clears its baseline by 0.021 and what it learned is flat-vs-not (§ 14ak) |
| `dither` | **an instrument**: `stats.dither` 0.761 [0.668, 0.844] over 8,122 rows at >= 0.056; the deck is exhausted (§ 14at) |
| `edges` | **provenance, not a probe**: 0.440 against a 0.568 within-source majority inside r/PixelArt (§ 14bn). Ships as source rules: `hf:lpc-4view` soft shading (lb 0.93, § 14bm), `hf:opengameart` not hard pixels (lb 0.90), `pixelgpt` hard pixels (lb 0.72), and `aa <= 0.0033` as not anti-aliased |

**Next, in order.** (1) ~150 more `edges` cards inside `reddit:PixelArt` only;
yardstick three-class accuracy there beating 0.568 with its lower bound, re-read
by `probes/edges_v3.py`. If it stays at 0.44, `edges` is a group column and this
entry closes on the four rules. (2) The tag axis as a table (entry 41's
`attr='tag'`): 32 tags separate `viewpoint` at p<0.01 and the 47 `source` tags
score `edges` at 0.673. (3) One more non-top-first label in `dither`'s
0.18-0.32 bin. (4) Further `outline` labels are worth most in
`hf:opengameart`, `hf:lpc-4view` and `reddit:PixelArt`.

## 5. `verify-tags`: the ensemble is 0.8038 and nothing reads it

* **Status quo** — nothing scores a tag. On the negative control the
  whole-image cosine is 0.9348 on hand-written subjects and 0.6170 on
  wd-tagger's own tags (§ 14p); the six-feature out-of-fold ensemble with the
  neighbour vote is **0.8038 [0.785, 0.822]** (§ 14z).
* **Improvement** — the loose and strict operating points, read off FPR, and a
  consumer. Yardstick: AUC on the negative control against the best single
  feature, cross-validated.
* **Code ready** — yes (`pad verify --ensemble`); the feature list is closed:
  23 dead (§ 14u), 26 in (§ 14z), 28 priced out.
* **Time** — hours. The weights are the point (an unweighted rank-sum is
  0.6236), silence enters as its own term, and 450 verdicts over 38 images fit
  three or four features, not per-tag calibration.

SAM3 and LocateAnything-3B both failed this slot's gate - localisation carries
nothing on sprites (§ 14n, § 14p, § 14cd). SAM3.1 is unmeasured: it needs a
hand-written key map, and the run that seemed to score it scored random
weights.

## 13. Medium tags: the starved kinds, by the medium deck

* **Status quo** — `pad/medium.py` (2026-09-14): P(pixel art) at 0.948 on
  r/PixelArt held out against notpix's 0.828 (§ 4f), and a kind head at 0.632
  balanced accuracy over seven kinds - 3d render 112/118 and UI/text 107/114,
  but digital painting 3/10, screenshot 0/5, vector 4/7.
* **Improvement** — every kind to 100 answers, which is what the deck's kind
  strata deal toward. Yardstick: per-kind recall under family folds
  (`pad medium --fit`) and the round's top kind against the answers on
  `:random` cards (`medium.tally`). A kind under `MIN_KIND` has no column and
  nothing finds it - the zero-shot cosine to its MEDIA name is the fallback if
  one stalls.
* **Code ready** — yes: `/label?q=medium` deals its own rounds, and `p` in the
  suspects decks now takes a kind chip.
* **Time** — a person: ~340 cards a round, a few minutes of CPU between them.

Decided 2026-09-03: a photograph in a pixel art corpus is a labelled
photograph. Decided 2026-09-14: one medium per image, from `attrs.MEDIA`
unchanged, so the ~690 older `human_medium` answers stay training data.

## 14. The ruler is the limiting instrument, not the models

* **Status quo** — 866 `gt-opus` subjects give ±0.035 on a paired difference,
  the size of everything argued about. The verdict half is ~50 rows per
  captioner (±0.084 to ±0.139), not the pooled count (§ 14bh).
* **Improvement** — ±0.022, which settles entries 2 and 4 and the small-sprite
  half of § 2d. Yardstick: CI width on a paired difference, read from
  `verdicts`.
* **Code ready** — yes: `/label`, from a phone; its tally prints what each
  captioner's interval still costs in cards.
* **Time** — ~800 verdicts on the best-placed captioner and ~1,200 on the
  worst, per captioner, or 1,200 more `gt-opus` subjects. No card.

## 46. Push the train tier to its ceiling (parked at v36)

* **Status quo** — the LightGBM head is in the round loop (§ 14cv, § 14cw), and
  v31's reject tier is retired: 516,479 rows, 40/40 re-read bad (§ 14dc). The
  loop is parked at v36 on the owner's call (2026-09-14). Of 663,428 scored:
  - train tier 578,456 (87.2%);
  - middle 84,634;
  - an uncertified 338-image reject tier.

  The curve's ceiling is 591,628, so this entry can still add at most 13,172
  images, 2.0% of the population. `REJECT_SEARCH` is off: past ~480k, 10-22% of
  band cards were real keepers on a second look, above the crossfire the owner
  accepts.
* **Improvement** — the tier up to the ceiling, still confirmed. Yardstick per
  round: the train tier's move while `train_confirmed` holds, and `:tband`
  answers against 2%. Loose ends that ride along:
  - `_train_share` pools unweighted: 1.41% against 1.60% weighted at 578k
    (`probes/suspects_train_weighted.py`). Weight it if that gap nears the 3% ub.
  - v34's 5 reject-band keeps have not been asked again.
  - 5 wrongly retired `rejectlike` keeps have no recoverable path.
* **Code ready** — yes: `pad suspects --round`, dealt when `/label?q=suspects`
  empties. v36's deck is dealt and unanswered (510 cards, plus 40 re-asks), so
  resuming means answering it.
* **Time** — labelling only, about two rounds (~1,100 cards). No card.

# Needs the GPU

## 52. The same model on pixels: a very small DINOv3, frozen and LoRA, at 384 without downscaling

* **Status quo** — every head reads SigLIP2 at 384, so a large image is
  downscaled before any head sees it. Pixel-level tasks score worst: edges
  0.44, dither 0.761. Two image-side attempts found nothing on reject:
  - frozen DINOv3-L added nothing: 0.955 against 0.953, interval about ±0.011
    (§ 14cu);
  - a LoRA on SigLIP2 lost: −0.012 [−0.027, +0.002] after memorising 10k cards
    (§ 14cv).

  Neither was tried at native pixel scale or on any other task.
* **Improvement** — the owner's design (2026-09-14): entry 51's tasks and both
  heads, on two more representations.
  - **Model:** the smallest DINOv3, `facebook/dinov3-vits16-pretrain-lvd1689m`
    (21M). `dinov3-convnext-tiny-pretrain-lvd1689m` (29M) is the alternative
    if ViT-S loses.
  - **Input:** a fixed 384x384 from the cleaned file. A side over 384 is
    **centre-cropped, never downscaled**, so pixels stay pixels. A smaller
    image is upscaled nearest-neighbour as `embed._open` does, then padded.
    Known cost: a crop can miss the subject of a large sheet or scene, so
    report per task how many labels are cropped.
  - **Arms:** (1) frozen features; (2) a LoRA with one output per task, as in
    `probes/suspects_finetune.py`.

  At 21M a fold is cheap enough to fix § 14cv's flaw: vectors for the stacked
  LightGBM's training side come from out-of-fold fine-tunes, not from the tower
  that memorised them. Same yardsticks and adoption as entry 51, read against
  its stored-SigLIP2 arm. Efficiency is scored too:
  - the corpus img/s beside `nvidia-smi` (CLAUDE.md);
  - that a fine-tuned tower means re-embedding the corpus per retrain, while
    both round loops refit a head in ~24s. So a win ships as a frozen snapshot
    between rounds.
* **Code ready** — partial:
  - the LoRA loop and card-file loader (`probes/suspects_finetune.py`);
  - the registry shape (`embed.IMAGE_MODELS` has `dinov3` L);
  - every labelled card has a cleaned file (11,459 of 11,459, `suspects.orphans`).

  Not written: the crop preprocessing, the multi-task loss, and the ViT-S
  registry entry.
* **Time** — after 51's harness. Unmeasured: time one epoch on 1,000 cards
  first. With the pipeline stopped (`./gpu-job.sh`), the ~25k labelled files
  are minutes frozen and likely under an hour per LoRA fold at 21M.

## 12. wd-tagger is not a labeller, and its threshold is unmeasured

* **Status quo** — tags on every image at `thresh=0.35`, names only; on honest
  input it names the subject 0.140 [0.117, 0.164] and corroborates at 0.509
  (§ 14j), and its confidence is a prior, not evidence (§ 14u).
* **Improvement** — precision per confidence band against hand labels, or a
  stated "there is no usable threshold". Settled already: `image_tags` must not
  surface these as subject evidence; `bench.agreement` may count them.
* **Code ready** — partial: the confidence column is not written.
* **Time** — a column, a migration, ~6h of card to re-tag, and a measurement -
  for one number, which is why it sits here.

## 37. Cut the corpus over to `emb_pixel_img`, or decide not to

* **Status quo** — trained and unused. It takes the duplicate cosine on proved
  pairs from 0.4505 to 0.8393 held out (§ 14bg) and retrieval cannot see it.
* **Improvement** — the corpus judged by a tower that separates families a
  third better. Yardstick: the five thresholds calibrated on siglip2 cosines,
  re-read rather than assumed - `notpix.FLOOR`, the duplicate `VETO` (now what
  `dupes.last` and `propose` read), the outlier scores, `groups.sheetness`,
  `align.GATE`/`ARTIST_GATE` (§ 4c is the worked example).
* **Code ready** — partial: `pad embed` routes by name; the recalibration is
  unwritten.
* **Time** — ~6.1h of card for 1.35M images at 61.5 img/s, plus hours
  re-reading thresholds - **on a few thousand E-core embeddings first**
  (`probes/dupes_sep.py` does one of them in ~40 minutes with the pipeline up).

## 4. Promote `neighbours` from last resort to a primary source

* **Status quo** — fires on 1.7% of the corpus, only where every source is
  below `GATE`. At k=16, 44.9% of images have a neighbour whose own text names
  their subject, against qwen3-vl's 38.9% (§ 2g); a model-free vote tops out at
  0.412 precision.
* **Improvement** — subject accuracy on `opus` for the images it fires on,
  against captioning them, at a stated cost per image.
* **Code ready** — partial: a threshold move, plus re-measuring coverage on
  the collapsed neighbour texts (0.9 similarity since 2026-09-02).
* **Time** — a measurement and a threshold. After entry 37 if that reaches the
  image tower: the ceiling is a property of `emb_image`. Keep `QUORUM`.

## 17. Does a family member need its own merged caption?

* **Status quo** — a non-representative member gets no `attrs` call; it keeps
  its own `florence2`/`wd-tagger` captions and exact palette. 5 members hold a
  `merged` caption corpus-wide (§ 13d), so the comparison arm does not exist.
* **Improvement** — subj@12 and R@1 of family facets plus the member's palette
  and cheap captions, against a per-member merge, paired.
* **Code ready** — partial: `/label?q=members` collects the arm as entry 14's
  labels arrive.
* **Time** — blocked on entry 14's labels, nothing else. Not the fix: telling
  captioners to drop colour (fixed-weight models, colour-defined subjects, and
  a leak is worse than a gap).

## 15. What a merge call has to cost, on the rows that keep it

* **Status quo** — `attrs` is 127 calls/min on qwen3-vl (§ 14ai); the backlog
  it once shortened is days, not weeks.
* **Improvement** — arm 3, moving `attrs.PROMPT`'s literals ahead of its
  interpolations (~21% of the call, a prompt edit), and arm 4, the schema split
  (ceiling ~1.4x). Yardstick: subj@12 on `opus` via `attrs.run(blind=True)`,
  paired, calls/min under concurrency.
* **Code ready** — partial: `attrs.build_prompt` builds the real prompt with
  no model; `PAD_LLM` points an arm at another port.
* **Time** — 15 minutes of card to confirm the split under a live grammar, ~2h
  per arm. Qwen3.8-27B and Spark-X2.5-4B were measured as reconcilers and lost
  (0.365, 0.259 against 0.444, § 14cd); vLLM helps only a model that fits in
  12GB.

## 2. Which Florence-2 task token?

* **Status quo** — `caption.florence` sends `<MORE_DETAILED_CAPTION>`;
  `caption.PROMPT` never reaches it. On the 150 hardest images `<CAPTION>` won
  at half the cost (74ms against 145ms) - measured on failures only.
* **Improvement** — throughput and maybe accuracy. Yardstick: `<CAPTION>` for a
  few hundred random rows, scored by `align` against the stored caption.
* **Code ready** — yes: one argument.
* **Time** — hours for the comparison; the change is a re-caption of the corpus
  plus the `align` and `embed-text` passes behind it.

## 7. CapFilt round two: fine-tune the captioner

* **Status quo** — the captioner nearly every image has is an out-of-domain
  model nobody trained here.
* **Improvement** — mine (image, caption) pairs with the sharpened filter and
  fine-tune Florence-2; yardstick subj@12 on `opus` against the model it
  replaces. Never point it at `hf:opengameart`, where 40% has no subject a
  human can name (§ 2c).
* **Code ready** — no training script.
* **Time** — days of card per round.

---

**Ruled out, with numbers** — all in [docs/measured/](docs/measured/README.md):

* re-rolls, `<OD>` as a proposer, retry loops, a fourth captioner, wd-tagger or
  joycaption as label sources (§ 1, § 2);
* `bench.score_captions` as the fine-grained ruler - resolves nothing below
  0.057 and inverts the human read; its judge is Qwen3-Embedding (§ 2b, § 2c);
* one pass emitting the whole schema from the image (§ 14t), and one sighted
  call replacing four stages: -0.1233 subject (§ 14bv);
* `align.cos` or agreement as an arbitrator: 0.290 and 0.320 against the
  fixed order's 0.397 (§ 2h);
* a 0.6-4B model in place of the merge: -0.040 [-0.074, -0.006] (§ 9);
* a model-free neighbour vote: 0.412 precision at best (§ 2g);
* skipping `attrs` on the uncorroborated rows, or abstaining on subject below
  the tier boundary: those are the rows the merge is worth +0.111 on (§ 12b);
* the closed yes/no question per tag with a logprob: ~6 calls an image;
* `qwen-daily`'s prompt-cache fix: moot, no stage uses that endpoint (§ 14h);
* `hf:opengameart`'s missing per-image text as a task - no field is per-image;
  it stays a constraint on entry 7 (§ 2c, § 14m);
* retiring duplicates on a cosine cut: a third of 417,268 were not copies
  (§ 14by, § 14bz) - entry 16 replaced it.

**Where the spent numbers went:**

| # | What it was | Landed |
|---|---|---|
| 0 | Recaption the five weakest slices with qwen3-vl | § 2i, § 14t — +0.091 pooled, predicted to three places |
| 1 | Fine-tune the embedder on our own pairs | § 4–4c, § 14ax, § 14ba, § 14bc, § 14bi — text half saturated; image half became 36 and 37 |
| 8 | Cut `attrs` rows by tier | § 12b, § 14ai — dead: the merge earns its call on exactly those rows |
| 9 | Report the caption server's abort upstream | § 14s — fixed upstream a day after our build |
| 18 | wd-tagger was fed RGB | § 14d, § 14e, § 14i, § 14j — re-tagged; right colours, same subjects |
| 19 | Read the card while `attrs` runs | § 14g — 9.2x, and the entry's own fix was the wrong one |
| 20 | Conditional llama-swap unload | § 14aa — 3.54s a chunk, 1.50%, deployed |
| 22 | Re-embed `emb_image` as one encoder | § 14l, § 14v, § 14w, § 14y |
| 23 | wd-tagger's confidence as a verifier feature | § 14u — 0.3382, a frequency prior |
| 25 | Rank a verifier with no human labels | § 14p — the true tag against a stolen one |
| 26 | The neighbour vote | § 14z — +0.078 |
| 29 | A per-tag calibration deck | § 14ao — `/label?q=tags` |
| 31 | The two sheet sources with `sheet = 0` | § 14ag — two unrelated bugs |
| 32 | A deterministic dither detector | § 14al, § 14at — `stats.dither` |
| 33 | Repair the grain-overlay images | § 14ay — declined: 91 repairable |
| 34 | Re-clean the rows the grid detector damaged | § 14bd, § 14bf — 222,804 changed, 518,374 captions retired |
| 35 | Walk the reject-like deck | § 14cf, § 14ck — 91 of the top 100 rejected [0.836, 0.958] |
| 36 | Ask a stage whether `emb_pixel_img` is better | § 14bg — retrieval blind, `dupes` 0.4505 -> 0.8393 |
| 38 | Re-cut the sheets the grid detector mis-cut | § 14bo–§ 14bx — 0 stale cells left |
| 40 | Collapse the ensemble into one qwen3-vl call | § 14bv — -0.1233 subject |
| 42 | Eagle2.5 as a stage below 32px | § 14ch — declined: the merge gains +0.037 [-0.005, +0.079], not clear of zero |
| 45 | Take the combined rule's round loop to certification | § 14cs-§ 14dc — v31 certified on two looks, 516,479 retired |
| 47 | How often does a person agree with their own answer? | § 14cw, § 14cx — stricter over time; re-asks feed a soft label |
| 49 | Fine-tune an image model for the suspects head | § 14cv — the LoRA fine-tune of the tower loses |
| 53 | `notpix` recomputes a column `medium` already has | § 14de — 1.2e-07 apart; the stage is retired and the stale column repaired |
| 54 | `browse.py` is one module for eleven views | no § — it buys no measurement: five modules plus `pad/static/*.js`, 25 views rendered byte-identical before and after |
| 55 | `dither` and `aa` as one stage | § 14dd — 1.35x, identical answers; shipped as `pixels` |
