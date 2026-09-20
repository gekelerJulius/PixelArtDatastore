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

## Where this stands (2026-09-20)

* **The corpus is 8,012,543 live and 1,842,691 retired** (2026-09-20), twelve
  times the 689,529 the rules below were written against, and the source mix
  moved with it: spriters 4.42M, pixilart 2.10M, reddit-authors 474k. Entries
  74-77 are what that growth changed - sheets stop being cut (4.9M pending, 25
  days), their 1,428,930 cells are retired, GIFs become keyframe sheets, and
  the medium gate is armed to retire rather than only to skip (§ 14ea). The
  owner's call the same day: the 1,921,959 live rows in v36's `tier='reject'`
  **stay live** until a rule is certified on this population - they skip the
  captioners and cost only disk.

* **The suspects loop is parked at v36** (2026-09-14, § 14dc). Of the 663,428
  images it scored:
  - 578,456 are the train tier: <= 2% bad, ub 2.4%; 1.60% weighted, ub 2.63%.
  - 84,634 are middle.

  516,479 more were retired as v31's reject tier, and 40/40 of them were
  re-read as bad. Pushing the train tier to its 591,628 ceiling adds at most
  2%, so entry 46 waits behind entry 50, which gives the tier its first reader.
* **On 2026-09-14 the corpus was 689,529 live and 1,363,600 retired**, the
  first time the retired half was the larger one - v31's reject tier took
  516,294 with it and a reject takes its recolours (652,403 rows carry one).
  Since 2026-09-19 "retired" is `state <> 'live'` on the same row rather than a
  second table, so those ids are still the ids they always were.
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

## 74. Sheets stay whole: delete the cut, keep the grid

* **Status quo** - `split` has **4,902,856 rows pending at 137 rows/min: 25
  days** of the vec lane, the most expensive pending set in the pipeline. What
  it has bought is **1,428,930 cell rows, 17.8% of the live corpus**, each
  paying a `clean`, an `embed-image`, two captioners, an `align` and an `attrs`
  of its own - and each a fragment of an image the corpus already holds, since
  `groups.run` keeps the parent by design (§ 14ea).
* **Improvement** - the stage writes what it found and cuts nothing: `sheet` is
  the number of cells *detected*, and the geometry goes to
  `image_side.meta.grid = {rows, cols, cw, ch}`, so anything downstream can
  still cut on demand and a person can still check the detector in `/cuts`.
  Three things that only a whole sheet gives: the related parts are grouped by
  construction rather than by a `groups` row, a generative model can learn the
  sheet as a form, and a re-detection stops being a re-ingest. Yardstick: the
  stage's standalone rate on 2,000 rows against today's 23.2 rows/s (measured
  before the pass is booked, per the kill-gate rule), and **0 rows inserted
  into `images`** by a full pass.
* **Code ready** - partial: `groups.verdict` is exactly the split-free half and
  already writes nothing; `tests/test_sheets.py` covers the detector. The
  deletions (`groups.split`, `unsplit`, `SHEETS`, the `sheet` group kind,
  `cmd_split`'s cutting flags) and the `meta.grid` write are not done. Keep
  `SPLIT_READY`: `sheetness` still needs the vector, and geometry alone split
  one artwork in twenty.
* **Time** - ~2h, no card. The 25-day pass becomes hours.

## 75. Unsplit the 1,428,930 cells, and take their bytes with them

* **Status quo** - the cells of entry 74 are live rows beside their parents.
  Their files are `sheets/` (2.9 GB) plus their share of `derived/`, and the
  sampling weight they carry is a sprite counted twice. `pad purge` on today's
  corpus is worth **42.8 GB** over all 1,842,691 retired rows - only 374,417 of
  them still have a file - and non-live `derived/` is already down to 0.1 GB
  (§ 14ea), so the cells are most of what a purge has left to reclaim.
* **Improvement** - retire every row whose `image_side.meta` carries
  `sheet_of`, reason `unsplit: parent is not a sheet` (already a
  `purge.DETERMINISTIC` prefix), in 20k batches over the GIN index - **not**
  `groups.unsplit` per parent (60k lookups) and **not** one commit per row.
  Then two things that are easy to forget and both cost a wrong corpus:
  `pad variants --group`, because a retired cell may be its family's elected
  `groups.rep` and `attrs` runs once per family through it; then
  `pad purge --tier deterministic --apply`. Yardstick: live count falls by
  1,428,930 to ~6.58M, `df` read before and after, and
  `pad restore --reason 'unsplit%'` inverts the whole pass.
* **Code ready** - partial: `ingest.retire`, the reason string and the purge
  tier all exist; the batched driver does not.
* **Time** - ~2h wall, no card. Behind 74: retiring cells while the stage still
  cuts new ones is a treadmill.

## 76. Arm the medium gate to retire, on one deck of 110 cards

* **Status quo** - `medium.GATE = 0.05` is a **skip, not a retirement**: an
  image under it is held back from the captioners and stays live forever. The
  one retirement it ever made is entry 59's - 16,439 rows on **104/104** gate
  cards, lb 0.965 - and deliberately only over the population those cards were
  drawn from (§ 14dp). Since then the corpus went 689,529 -> 8,012,543 live and
  the source mix moved under it, so that bound now describes a twelfth of this
  corpus. **36,471 live scored rows sit under the gate unanswered** (17,262
  under 0.02); 3,925,794 rows are not scored at all yet, so the set grows as
  `medium` catches up.
* **The head is accurate enough, and that is measured, not assumed**
  (`pad medium --fit`, 2026-09-20, 7,623 answers / 2,021 not pixel art):
  P(pixel art) **AUC 0.9846** under family folds, and held out by whole source
  it beats the zero-shot score everywhere - hf:opengameart 0.9782 (0.9770),
  reddit:PixelArt 0.9611 (0.9211), itch 0.9191 (0.8000), reddit:IndieDev 0.9026
  (0.8240), reddit:gamedevscreens 0.8935 (0.8417). So what stands between the
  gate and a retirement is **not the model's accuracy**; it is that no bound
  has been read on *this* population.
* **Improvement** - make the gate standing instead of one-off:
  `pad medium --gate-deck 110`, answer it, `pad medium --retire-gate --apply`,
  and repeat per round rather than once per corpus. Yardstick: unchanged and
  already coded - `retire_gate` refuses to fire below `suspects.BAR` (exact
  two-sided 95% lower bound 0.95, so 72/72 clean or ~93 with one miss) and
  retires only rows dealt-before, so a cohort that misses costs 110 cards and
  nothing else. **Two looks before it is standing**, as entry 43 requires of any
  rule that rejects without asking: the first clean cohort fires once, a second
  fresh cohort arms it per round. If 0.05 misses, the fallback is 0.02 (17,262
  rows) and another deck - not a retune of the head.
* **The labels this needs, and it is the whole ask: 110 + 40 cards.** 110
  `:gate` cards is the certification. The 40 `:random` cards the next
  `pad medium --round` deals anyway are worth answering beside them, because
  the labelled set is where the corpus no longer is: **spriters has 210 labels
  against 4.42M live rows and pixilart has none against 2.10M** - together 81%
  of the corpus and neither one big enough in the labels to be held out as a
  source at all. The gate deck is uniform over what the gate holds back, which
  is 17,012 spriters rows today, so one deck repairs the larger half of that
  gap for free. The **kind** head is the weak one (balanced accuracy 0.713;
  screenshot 52/112, vector 37/61, digital painting 86/152) and needs **no
  cards for this**: nothing in the retirement reads the kind, only P(pixel
  art). Those cards belong to entry 13.
* **Code ready** - **yes, all of it**: `deal_gate`, `retire_gate`,
  `_gated(before=)`, the `:gate` stratum and `/label?q=medium`.
* **Time** - one labelling session (~150 cards), minutes of CPU. No card.

## 77. A reject head trained on every retired row, not on 5k cards

* **Status quo** - **1,921,959 live rows sit in v36's `tier='reject'`** and are
  retired by nothing: they skip the captioners and cost only disk (the owner's
  call, 2026-09-20 - they stay live until a rule is certified). Meanwhile
  1,842,691 rows *are* retired and keep their vector under their own id since
  the state-column redesign, and entry 75 adds ~1.43M more. The suspects head
  that decides tiers was fit on ~11k hand cards; the retired half of the corpus
  has never been a training set.
* **Improvement** - two steps, in order, and the first is what the owner asked
  for on 2026-09-20:
  - **a few hundred uniform cards from v36's live reject tier**, to measure how
    far the model's judgement is from the owner's *on today's corpus* - the
    same shape as `:top`, read as a disagreement rate with an interval, not as
    a certification.
  - then a head fit on the retired rows as positives against the train tier as
    negatives. **Restrict the positives to judgements** (`manual_review%`,
    `reject_suspect%`, `medium:%`): `blank`, `too small`, `duplicate` and
    `unsplit` are rules the head would simply relearn, and they are the
    majority of the retired half. Yardstick, and it is the § 14u lesson: score
    it **only** where the label did not come from the rule being scored - a
    person's `/label` verdicts and a fresh uniform draw - never on
    `reason LIKE 'reject_suspect%'`, which separates the classes by
    construction. Before it retires anything it clears entry 43's bar twice.
* **Code ready** - partial: `suspects.fit`, `write_tiers`, `retire_fires` and
  the deck are the template and need a different label source, not new
  machinery. `emb_retired` is gone as a separate table; the vectors are under
  the rows' own ids.
* **Time** - ~a day plus the cards. No card for the fit; the vectors are
  stored. Behind 74-76: unsplitting 1.43M cells and re-cleaning 459k GIFs moves
  the population any of this would be fit on.

## 73. The Postgres redesign: the three yardsticks that missed

* **Status quo** - the re-measure is **done** (`docs/measured/bookkeeping.md`
  § 14dz, 2026-09-19): five yardsticks, **two pass, three miss**, and running
  the probes is what found two bugs the offline suite cannot see. The pending
  probes' clock passes everywhere (0.1ms-39.1ms against a 100ms gate, where
  SQLite was 3.2-8.3s) but the **plan fails on the three gated stages** -
  `idx_pend_caption_florence2`, `_wd_tagger` and `attrs` cover the stage's own
  predicate and nothing in `pg.GATE`, so the planner takes four parallel
  workers over `images`: 25,895 buffers for 64 rows. The viewer is under 0.5s
  on everything except `?q=knight` (**12.05s**, the documented LIKE scan over
  `captions`/`image_facts`/`meta->>`) and `scoring()` (**66.2s** once per
  process, 4,969,547 rows x 20 axes, and the first hit on `/outliers` *and*
  every detail page). `/similar` is **0.03s** against 14s idle and 280s loaded.
  The dashboard is 3.8s warm against a 1s gate, held up by `dash_rows` 2.78s
  and `pending_counts` 2.79s. The merged `measure` is 50.8 rows/s against the
  pair's 48.0, **1.06x against a 1.08x gate**, on a baseline measured on
  another store and a corpus twelve times smaller - a miss that cannot be
  settled without the code the merge deleted. Two bugs fixed on the way: five
  view functions raised rather than rendering (`scoring`, `similar`,
  `dupes_view`, `groups_view`, `dupe_calibration`), so the entire review half
  of the viewer had been a 500 since the cutover, and the ETL's COPY never
  advanced the identity sequences, so the first `INSERT ... RETURNING id`
  after it died on `groups_pkey` - `pg.sync_sequences` now runs after the
  vectors stage.
* **Improvement** - the three that missed, cheapest first. One partial index
  per gated stage over `(pending predicate AND gate)`, yardstick: no
  `Seq Scan on images` in `probes/pending_plans_pg.py` and the buffer count
  under 1,000. A GIN trigram index for `?q=`, yardstick: under 0.5s. Then
  `scoring()`, which wants a sample or a materialized view rather than 20 axes
  over five million rows, yardstick: under 1s on first hit. `dash_rows` and
  `pending_counts` fall out of the first of those.
* **Code ready** - all three are DDL plus an Alembic revision; the probes that
  score them all exist and run (`probes/pending_plans_pg.py`,
  `probes/browse_cost.py`, `probes/lane_rates.py`).
* **Time** - half a day, no card.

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

## 67. The preference score has no reader, and no model predicts it

* **Status quo** - `/label?q=pref` writes one discrete score per image to
  `attributes` (`attr='pref'`, value `1`-`5` or `notpix`, 2026-09-17). A `1`
  retires the image through `retire_family`; the label survives the retirement,
  because nothing cascades out of `attributes` (ingest.retire). Nothing reads
  the column: no training set is filtered by it and no model predicts it.
* **Improvement** - two consumers, in order:
  - the anneal set: `pad pref --list 5` written once beside the round it was
    read in, the way `suspects --train` lists a tier, so a later session cannot
    move the set under a training run;
  - a head on the stored SigLIP2 vectors predicting the score, fitted exactly
    as the suspects head is (`suspects.fit`, LightGBM, family folds).
  Yardstick for the head: Spearman against held-out hand scores, and the
  precision of its top decile as "a 4 or a 5" - it has to beat the corpus base
  rate of 4/5 by its own lower bound before anything downstream reads it.
* **Code ready** - partial: the deck and the column exist; the listing and the
  head are not written. `suspects.py` is the template for both.
* **Time** - ~2h for the listing, ~half a day for the head. No card for the
  fit; the vectors are stored.

## 68. How many preference scores are enough, and does the person agree with themselves?

* **Status quo** - the deck is a uniform random draw over live images with a
  cleaned file (rejection sampling on the id space, 7ms a draw), so the scores
  *are* a corpus sample and the histogram is an unbiased estimate of the
  corpus's score distribution. Nothing bounds either that histogram or the
  person's self-agreement, and § 14cw already measured that the suspects deck's
  answers drift stricter over time - a 1-5 scale has more room to drift than a
  keep/reject does.
* **Improvement** - (1) the count at which each bin's share is known to +-2%,
  which is the number a session should be planned against, and (2) a re-ask
  deck in the shape `?q=again` already has: a slice of scored images dealt back
  blind, scored again, read as exact agreement and as mean absolute difference
  on the 1-5 scale. Yardstick: if |second - first| is above ~0.5 on average,
  the scale is finer than the judgement and 1-5 should collapse to three
  levels before any head is fitted on it.
* **Code ready** - no. `suspects.draw_reask` and `again_tally` are the shape;
  the deck's `?q=again` plumbing is reusable almost as it stands.
* **Time** - ~3h plus the labelling. No card.

## 69. Decompose the preference score into what it is made of (low priority)

* **Status quo** - one number carries style, subject, colour and execution at
  once, which is what makes it cheap to give and opaque to explain. `attrs`
  already computes the facets a decomposition would use, and `image_facets` is
  where they are read.
* **Improvement** - once entry 67's head works, ask what it learned: the
  score's partial dependence on each `attrs` facet, and per-facet mean scores
  with intervals. Only then, if the single number is measurably ambiguous
  (entry 68's self-agreement is the test), a second deck asking two or three
  sub-scores. Deliberately behind both: a sub-score deck triples the cost of a
  card and nothing yet says the single number is insufficient.
* **Code ready** - no.
* **Time** - ~a day, after 67 and 68.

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
  `/pairs`, stored as entry 73's `membership` (docs/redesign.md § 4).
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
entry closes on the four rules. (2) The tag axis as a table (entry 73's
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

## 56. Animation sequences: ordered frames out of sheets and GIFs (low priority)

* **Status quo** - nothing records an animation as an ordered sequence.
  `groups.split` wrote 1,428,930 cells with `meta.cell = [row, col]`, dropping
  any cell whose bytes repeated an earlier one - so a ping-pong idle lost its
  return frames and any held frame. Entry 74 stops the cutting and entry 75
  retires those cells, which **helps this entry rather than hurting it**: the
  order and the repeats are read off the whole sheet and its recorded grid,
  where a cell row could only ever lose them. Nothing marks which rows are
  animations and which are tilesets. The 459,069 live animated files are one
  image each (18,977,937 frames, § 14ea); entry 66's montage indexes them but
  stores no durations. This entry is the generative-sequence half only.
* **Improvement** - training data for downstream animation generation, if it
  is ever wanted. A deterministic proposal:
  - a sheet row is a sequence when its cells share one size and consecutive
    cells differ by a small, non-zero share of pixels;
  - its frame order and repeats are read back from the parent sheet, which is
    kept;
  - a GIF with `n_frames > 1` gives its frames and durations directly.
  Yardstick: a person checks 100 proposed sequences, and the lower bound of
  "a real animation, in the right order" is at least 0.80 before a corpus
  pass is priced. Entry 39's frame/different verdicts are free negatives.
* **Code ready** - partial: `groups.frames`, the cell grid, and the kept
  parent sheet. The sequence table (entry 73's relation shape), the row
  detector and the GIF frame extraction are not written.
* **Time** - ~2 days of work, CPU only. Time GIF extraction on 1,000 files
  first; the rate is unmeasured.

## 57. Tile and sprite geometry in the `pixels` stage (low priority)

* **Status quo** - no column says whether an image tiles, what its tile unit
  is, or where the subject sits. Captions almost never say "seamless".
* **Improvement** - four facts from the decode `pixels` already does
  (§ 14dd):
  - a seamless score (opposite edges compared across the wrap);
  - the tile unit (8/16/32/64 from `native_w`/`native_h`);
  - the subject's bounding box;
  - the share of the canvas it fills, from alpha.
  Yardstick: a person checks 300 images flagged seamless for precision, and
  the stage's rate is measured before and after on the same 400 rows
  (probes/pixels_decode.py).
* **Code ready** - no. `pixels.COLS` is the slot. New `stats` columns mean
  a `pad migrate`, and a wider pending predicate re-pends all 689k rows:
  ~4.2h of CPU at today's rate.
* **Time** - ~half a day, then the CPU pass.

## 58. Known-palette match (low priority, likely a small population)

* **Status quo** - `true_palette` is stored and never compared to anything.
* **Improvement** - tag an image with the published palette it uses
  (PICO-8, NES, Game Boy, DB16/DB32, Endesga-32, AAP-64, ... from Lospec's
  list), as a filter and a colour label the captions never state. The
  owner's prior is that palettes here are individual, so the entry is its
  kill-gate: on 5,000 uniform rows, the share with >= 90% of their colours
  inside one known palette, with tolerance for JPEG damage. Under ~2%, it
  closes.
* **Code ready** - no; a numpy pass over a stored column, plus the palette
  list as a data file.
* **Time** - ~2h, no card.

## 65. A purged rejection cannot be restored from its url (low priority)

* **Status quo** - `pad purge` unlinks the file behind 1.47M rejections
  (§ 14ds). The row, the `meta.url` and the `emb_retired` vector all stay, but
  `ingest.restore` only re-reads the path: a purged one fails
  `features.extract` and lands back in `rejects` as `unreadable:`. 87-100% of
  rows per bucket carry a url or a post page.
* **Improvement** - restore fetches the url first when the file is gone, so
  the review tiers stay as reversible as the rule says they are. Yardstick:
  the share of a 200-row sample of `manual_review` whose url still serves the
  same `sha256` - under ~50% and the url is not the backup it looks like, and
  the entry closes in favour of never purging that tier.
* **Code ready** - partial: `scrape.py` already fetches and `restore` already
  has the row in hand; it is one branch plus the sample.
* **Time** - ~1h, no card. Nothing needs it until someone restores one.

# Needs the GPU

## 66. Every stage reads a GIF's frame 0: the montage is specified, on measured keyframes

* **Status quo** - **459,069 live animated files, 18,977,937 frames** (median
  11, max 54,028), and every stage opens the path without seeking, so all of it
  is embedded, hashed, captioned, tagged and tier-scored as whatever frame 0
  happens to be. That is not a representative frame: 53% of animated GIFs have
  a frame below 0.95 cosine from it, 21% below 0.80, where two unrelated corpus
  images sit at p50 0.6208 (§ 14dv). `images.n_frames` is filled, so the set is
  nameable; nothing else about an animation is stored.
* **Improvement** - **the montage, now fully specified** (§ 14ea,
  `probes/gif_keyframes.py`, the owner 2026-09-20). A keyframe is a frame
  differing from the *last kept* frame on at least `MIN_CHANGE = 0.01` of its
  pixels - one test, which collapses exact repeats as its zero case. Floor 4
  keyframes (under it the file stays the still it is today, 77.5% pass), cap 32
  cells sampled evenly with first and last always in (24% are capped), montage
  in reading order at `cols = ceil(sqrt(n))`. It goes **inside `clean`**, not in
  a new stage: `clean` already decides "did the pixels change", already writes
  lossless WebP with `exact=True`, and already points `clean_path` at what it
  wrote - so there is no second decode, no new pending set and no new lane.
  `sheet = n` and `meta.grid` are written with it so entry 74's stage never
  re-examines the montage. Re-pending is
  `UPDATE images SET clean_path=NULL WHERE n_frames>1 AND state='live'`, and
  `clean`'s `rewrote` branch correctly drops the vector, the stats, the align
  rows, the hashes and the dupe cosines - but **not the captions**, every one of
  which describes frame 0, so `pad retire-captions` over those ids is part of
  this entry and not an afterthought.
  Yardstick, unchanged and still the gate: a person reads 100 captions written
  from a montage against the same 100 from frame 0 and prefers the montage on a
  0.80 lower bound. 100 cards, no migration, nothing else priced until it
  clears. Two guards the probe found: coalesce each frame to RGBA or a montage
  is disposal patches on transparent scraps, and cap the decode by frames *and*
  pixels - the workers run under `RLIMIT_AS` and a 54,028-frame file is real.
  A screen recording eating a whole montage needs no new rule: `medium` and the
  suspects tier already gate it (§ 14ea).
  The **embedding** half stays open and is not priced here: a better single
  frame is ruled out (the medoid is +0.0172 mean cos against a +-0.005
  equivalence band, § 14dv), and k vectors per GIF breaks the one-row-one-vector
  assumption `dupes`, `outliers.isolation` and `suspects` are built on.
* **Code ready** - partial: the column, `probes/gif_keyframes.py` (keyframe
  selection, the even-spaced pick and the montage builder in the shape the
  stage needs), `probes/gif_frame0.py` and `probes/gif_frames.py`. The `clean`
  branch, the re-pend and the 100-card deck are not written.
* **Time** - ~3h of work; **~12 h across the CPU pool** for the pass (684 ms a
  GIF on one core, 87 h of one core) and ~2 h of card to re-embed. ~356,000
  GIFs become sheets at ~17.6 cells each. Supersedes the indexing half of entry
  56, which stays for the generative-sequence half.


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
| 51 | One model for every per-image judgement, on stored SigLIP2 | § 14df — no task gains from another's labels; the shared MLP loses reject by 0.0055 |
| 53 | `notpix` recomputes a column `medium` already has | § 14de — 1.2e-07 apart; the stage is retired and the stale column repaired |
| 64 | `clean`'s PNG compression level | § 14dt — the wrong knob: lossless WebP is 0.34x *and* faster to read, and 71% of `derived/` should not have existed at all |
| 54 | `browse.py` is one module for eleven views | no § — it buys no measurement: five modules plus `pad/static/*.js`, 25 views rendered byte-identical before and after |
| 55 | `dither` and `aa` as one stage | § 14dd — 1.35x, identical answers; shipped as `pixels` |
| 52 | DINOv3-S on unscaled pixels, frozen and nested LoRA | § 14dh — LoRA ties frozen on every task, its heads lose; frozen +0.0009 pixel-art AUC; not adopted |
| 4 | Promote `neighbours` to a primary source | § 14di — -0.164 [-0.217, -0.114] against `merged` where it fires; last resort stays |
| 15 | What a merge call has to cost | § 14dj — literals first 1.12x and +0.023 subject, shipped; the schema split 1.19x at -0.011, declined |
| 2 | Which Florence-2 task token? | § 14dk, § 14do — `<CAPTION>` ties alone at 1.6x, but the merge loses -0.026 [-0.046, -0.008] from it; the detailed token stays |
| 12 | Raise the wd-tagger cut to 0.50 | § 14dg, § 14dm — declined 2026-09-15: 0.50 drops a quarter of the shipped tags and three in four of those are right; 0.35 stays |
| 37 | Cut the corpus over to `emb_pixel_img` | § 14dl, § 14dn — declined 2026-09-15: no per-image head moves, and the one gain (a tenth of the false duplicate suspects at `VETO` 0.997) does not buy ~6.1h of card plus a `dupes` re-score. The adapter stays in `STORE` |
| 59 | Answer the medium gate's cards and retire what they bound | § 14dp — 104/104 not pixel art, lb 0.965; 16,439 retired, only the population the cards were drawn from |
| 60 | Scraper yield per source | § 14dp — every source clears 100 gated/h but Pixilart (384/h, a quarter of a page new); rate limits now cool the whole host, and `pad status` reads it daily |
| 61 | Scrapers never retried a transient failure, and walked past zips | § 14dq — `seen.err` + `pad scrape retry` a day later; zips land per member; Pixilart 3.0x on curl_cffi |
| 62 | `embed-image` starves while llama-server holds the card | § 14dr — the card reading busy hid every card-hungry stage, so `_evict_llm` never ran; `step` now takes back a card our own LLM holds |
| 63 | The pipeline's lanes, chunks and per-image costs for a 10k images/min scrape | § 14dr — four lanes with round-robin in the CPU pair, `medium` off the card, 14 pool workers, 8-chunk calls, `stats` 2.05x on OpenCV's median |
