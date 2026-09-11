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

## Where this stands (2026-09-11)

* **The corpus is 1,350,192** after entry 16's restore brought back 277,508
  images and the proved copies among them were retired again (§ 14ce,
  § 14ci). The restored rows are draining through every stage *behind* the
  originals - what pends is `./status.py`.
* **A duplicate is worked last, never retired on a cutoff.** 561,560 edges in
  `dupe_edges`, 149,651 images `dupes.last()` sorts last, and `--apply` retires
  only equal bytes or pixels. Two decisions are Juli's, both below: the
  ~114,858 proved copies that predate today, and whether a manual reject takes
  its byte copies with it.
* **Entry 35's deck exists** (`/label?q=rejectlike`, § 14cf) and has no
  answers yet. **Entry 39's gate passed, weakly** (§ 14cg). **Entry 42's split
  holds and the merge takes most of it back** (§ 14ch).
* **The instruments.** Answer key 2,621 answers; `/pairs` 304 verdicts (174
  copy, 76 recolour, 32 different, 22 frame); caption ruler 866 `gt-opus`
  subjects plus ~50 verdicts per captioner.
* **The measurement log is split by question** into `docs/measured/`, with an
  index that marks every correction.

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

# Runs without the card

## 16. Duplicates are tracked and worked last, never retired on a cutoff

* **Status quo** — the mechanism is live (§ 14ce, § 14ci). `dupe_edges` holds
  every 2026-08-31 retirement by path (420,257, two of them recovered from
  backups) plus 141,303 `apply` edges; `dupes.last()` is the first ORDER BY key
  of all fourteen runners (+0.2 to +0.4s a selection, pinned by
  `tests/test_pipeline.py`); `restore` writes the edge before it drops the
  reason; `--apply` retires equal `sha256` or `pix_sha` and nothing else.
  149,651 suspects. `rescore` and `propose` have not run, because the restored
  rows have no vectors until `embed-image` drains them.
* **Improvement** — (1) `pad dupes --veto` the moment `embed-image` reaches
  zero: today's cosine onto every edge, then the live pairs re-proposed, so the
  non-duplicates stop sorting last before `caption-florence2` reaches them.
  Yardstick: the suspect count falls, by about what § 14bz predicts (0.400
  [0.293, 0.515] of `moved` spared). (2) Across stages a suspect still goes
  first: the CPU lane runs 21,190 suspects through `stats` while 2,114 originals
  wait in `sign` (§ 14ce, `probes/dupes_last.py`; inside a stage no original
  waits). Whether that is worth a scheduler change is open, because the delay
  lasts about as long as those suspects take in `stats`. (3) A threshold and
  N-way groups set by a person in `/pairs`, stored as entry 41's `membership`.
* **Code ready** — yes for 1 (armed: `pad-job-dupes-veto-after-embed`); no for
  2 and 3.
* **Time** — minutes of CPU for 1, an hour for 2, a day for 3.

**Two decisions waiting, both one command once decided.** `pad dupes --dedupe`
counts **~114,858 proved copies** that were in the corpus before today and were
never retired - retire them with `--apply`, or keep copies as family members.
And `embed-text` carries +0.21s of ordering on a ~1.74s chunk; a chunk
multiplier like `_align`'s would amortise it, measured standalone first
(CLAUDE.md, § 10c).

What stays closed: `copy` and `recolour` are proved predicates (99/99 and 38/38
hand cards, § 14by); `frame` against `different` cannot be handed to an
embedding at any n (§ 14bk) and is entry 39's.

## 35. Walk the reject-like deck

* **Status quo** — ranked on the repaired vectors (§ 14cf): 5,000 candidates at
  cosine >= 0.9770 to the nearest of 501 manual rejects, 10.5 minutes on the
  E-cores. **40 of the top 100 are byte-identical to the reject beside them**,
  7 are near-blank. `/label?q=rejectlike` - in `/label`'s queue bar and linked
  from `/images` - shows each candidate beside its nearest reject; `y`, `enter`
  or a swipe right keeps, `n` or a swipe left rejects for real, `u` restores
  it. The tally is the fraction rejected in the top 25, 50 and 100 with exact
  intervals. No answers yet.
* **Improvement** — the ranking's precision at the top 100, lower bound
  stated. `notpix` sees this class at AUC 0.6693 (§ 14be), so this is the
  number the class has. Nothing is retired automatically: a ranking built from
  one person's 501 judgements is not a verdict.
* **Code ready** — yes, with `tests/test_label.py`.
* **Time** — a person, about ten minutes a hundred cards, no card.

**Decide first:** should a manual reject also retire the byte-identical copies
of what it rejects? 40 of the top 100 say the reject button leaves them
behind. It is a rule in `ingest.retire`, and a policy rather than a bug.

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

In the same window, because they need the same lock: drop `idx_unfaceted`
(its `style IS NULL` predicate is now true of all but 3,209 rows), and add an
ANN index if `/similar` is ever wanted interactively (brute force is ~14s idle,
280s with both lanes up). Do **not** tall-ify `stats`' twelve measurement axes:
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

## 13. `notpix` names a class, and nothing is retired for it

* **Status quo** — `FLOOR` (+0.049) catches 17% of real negatives; about
  15,000 photographs, renders and UI grabs sit in `reddit:PixelArt` alone
  (§ 4e). 370 `is_pixel_art` verdicts exist.
* **Improvement** — the column becomes a label: `/label?q=notpix` asks what the
  worst-scoring images *are* and writes `images.human_medium`, which `attrs`
  reads as fact. Yardstick: precision of the ranking at each candidate cutoff,
  printed live by `notpix.precision`.
* **Code ready** — yes for the queue; not written: the wider `NOT_PIXEL` list
  the scrape exposed, re-scored on § 4e's yardstick (one CPU pass over stored
  vectors).
* **Time** — a person, then an hour.

Decided 2026-09-03: a photograph in a pixel art corpus is a labelled
photograph. The prompt list stays open-set - a probe trained on three
subreddits loses when a whole class is held out (§ 4e).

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

# Needs the GPU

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

## 42. Eagle2.5 reads small sprites better; the merge takes most of it back

* **Status quo** — at n=500 Eagle2.5-8B is **+0.103 [+0.037, +0.168]** subj@12
  over qwen3-vl below 32px native and -0.099 above (§ 14ch). In the merge, on
  the same 214 small rows, it is **+0.037 [-0.005, +0.079]**, inside the ±0.042
  that sample resolves.
* **Improvement** — at most +0.079 subject on the 3.3% of the corpus drawn
  below 32px. Yardstick unchanged: `merged` subj@12 on the small slice with and
  without it, now needing more hand-labelled small sprites to resolve.
* **Code ready** — yes for the measurement (`probes/eagle_merge.py`,
  `.venv-eagle`); no for a stage: its remote code is transformers 4.57, so a
  stage is a second interpreter or a GGUF nobody has made.
* **Time** — 6.0h of card for the slice at 113 img/min, plus the packaging.
  NSCLv1 is not a blocker (private corpus). Entry 7 is the alternative on the
  same slice.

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
| 36 | Ask a stage whether `emb_pixel_img` is better | § 14bg — retrieval blind, `dupes` 0.4505 -> 0.8393 |
| 38 | Re-cut the sheets the grid detector mis-cut | § 14bo–§ 14bx — 0 stale cells left |
| 40 | Collapse the ensemble into one qwen3-vl call | § 14bv — -0.1233 subject |
