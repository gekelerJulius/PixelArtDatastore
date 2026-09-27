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

**Closed 2026-09-25.** Done by its successors: v9 was the first rule retired
on two certified looks, v31's reject tier followed through entry 45, and the
standing rule that rejects without asking is now entry 96's v4 gate
(3,251,999 retired as `reject_gate:v4`) beside entry 76's medium gate. The
certification method above is what those used; what is still open about them
lives in 96 and 76.
