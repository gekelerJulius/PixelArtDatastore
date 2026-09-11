# Duplicates, copies, recolours and families

Part of the measurement log; [the index](README.md) maps every section to its file. Append new sections at the end of the file whose question they answer, under the next free id, and correct an old one with a new one rather than editing it.

## 13. The duplicate cosine cannot tell a recolour from a copy (2026-09-03)

`dupes.VETO` was set at 0.99 by eye, against the fact that 99.4% of sha256
pairs sit at 0.995 and above. `pad dupes --apply` has retired **508,922
images** against it. The question nobody had asked is what those were.

Classified over the 3,000 strongest surviving dhash pairs (`cos > 0.98`), by
the exact tests in `variants.py`:

| what the pair is | share | cos p50 | cos p10 |
|---|---|---|---|
| copy — the same pixels | 10% | 0.98980 | 0.98964 |
| **recolour** — same drawing, different palette | 39% | 0.98980 | 0.98964 |
| frame / pose — same palette, shape moved | 18% | 0.98980 | 0.98964 |
| a different sprite from the same pack | 32% | 0.98980 | 0.98964 |

**The cosine is identical to five decimal places across all four.** No value of
`VETO` separates them; moving it changes how many pairs are cut, never which
kind. SigLIP2 is answering "is this the same sort of picture", which they all
are. 100% of these pairs share a source and 64-77% share an author: the band is
asset packs, not scrapes colliding.

**Two of the four have an exact test, and it is the definition rather than a
proxy.** A recolour is a map from A's palette to B's carrying every pixel of A
onto B. The injective case needs no pair at all: replace each pixel by the rank
of its colour in *first appearance* order and the bijection cancels, so equal
index-image hashes are the equivalence class and one `GROUP BY` finds every
recolour family in the corpus — including families no perceptual hash ever
proposed. Sorted order does not work; a bijection does not preserve the
ordering of the colour values themselves.

That decides **49%** of the band (45% bijections, another 4% recolours that
merge two shades and so are a function but not a bijection, which only the
pairwise `relation()` can see). An integer upscale is undone exactly by taking
every nth pixel, which matters because "the same sprite at 1x and 4x" is the
commonest reason a pair has two canvases here.

**The other half has no test and no threshold either.** Among pairs that
genuinely moved, the fraction of pixels differing decays smoothly from 0 to 1
with no valley to cut at — p50 0.039, p90 0.141, and a thin tail to 0.95 —
because 2% of pixels is a different hairstyle and 80% is both a walk cycle and
a different character. The silhouette barely moves at all (p50 0.003), so most
of them are interior edits rather than poses. Those go to `/pairs` for a person
to name, and the tally there is a confusion matrix against the exact test
rather than a precision number.

**Cost.** One signature is 1.0 ms an image over 6 workers, so the corpus is
about 90 minutes of CPU and nothing else; the pairwise test is two file reads.
Neither needs the card.

**Changed:** `pad variants` and `pad variants --audit`, `/pairs`,
`pair_verdicts`, and `images.pix_sha` / `shape_sha` / `variant_id`. Not
changed: `VETO`, which stays where it is until the labels say otherwise, and
nothing new is retired. A recolour is a second (image, facets) pair with a
different answer to the colour half of what `attrs` conditions on, and the best
positive pair entry 1's embedder fine-tune will get. Retiring one is one stage
deleting another stage's training data; the over-weighting it causes is a
sampling problem (one member per group per epoch) rather than a storage one.

## 13b. What a recolour is worth, and what it costs to keep (2026-09-03)

§ 13 established that copies and recolours can be decided exactly. This is what
follows from it, measured over the 193,000 rows signed at the time:

| relation | families | images | redundant |
|---|---|---|---|
| identical pixels (`copy`) | 481 | 2,050 | **1,569** — 0.8% |
| same drawing (`copy` or `recolour`) | 5,219 | 56,486 | **51,267** — 26.6% |

**Retiring copies is not worth a mechanism.** 0.8% of the surviving corpus,
because `pad dupes --apply` already took them - along with roughly twice as
many recolours. The 26.6% is the whole prize, and the mechanism that handles
it handles copies for free.

**The saving is per stage, not per image.** A recolour changes exactly one
thing, and the stages divide on whether they depend on it:

| stage | shareable | why |
|---|---|---|
| `attrs` facets in `variants.SHARED` | yes | style, medium, perspective, objects, characters, items, scenery: a palette changes none of them |
| `attrs` time_of_day / mood / setting | no | a palette is exactly what changes them - a blue recolour reads as night |
| `caption-*` | no | "a red flower" / "a blue flower" |
| `embed-*` | never | colour-sensitive, and the pair is entry 1's best positive |
| `clean`, `stats`, `align`, `notpix` | no, and cheap | per-file, milliseconds |

`attrs` is 8.4s a call and 68 days for its 693,498 pending rows, so running it
once per family is the single largest lever on it found so far - larger than
either half of entry 8, and composable with them. At 26.6% that is ~18 days.

**Facets are inherited through a view, never copied into the member's row.**
The alternative writes the rep's answer into every member, which makes "attrs
computed this" and "a sibling did" indistinguishable: a re-run cannot be
targeted, and a family that later splits keeps wrong values with nothing to
find them by. `image_facets` resolves at read time, `images.style` keeps its
old meaning, and `image_tags` - the surface downstream already reads - is
rebuilt on top so an inherited style is findable. `inherited` is a column on
the view, so nothing has to guess.

**Colour is already a first-class column,** which is why dropping the merged
caption for a member costs less than it looks: `palette`, `true_palette` and
`n_colors` are exact and per image, so a generator conditioned on facets plus
palette loses nothing a VLM would have told it about colour.

**A recolour family is a free segmentation.** Colours that change as a set
across the family are a part; the ones that never change are the outline and
background. `variants.parts()` returns that partition - exact, no annotation,
no model - and it is derived on demand rather than stored, being one pass over
files already on disk.

### One thing that had to be guarded

A single flat colour canonicalises to a *constant* index image, so every 64x64
flat tile hashed alike and 79 unrelated ones came out as one recolour family.
True by the definition (a red square is a recolour of a blue one) and useless.
0.58% of the corpus, nearly all opengameart tiles that `clean` reduced to one
colour. Guarded in `signature` for new rows and in `group` on the stored
colour count for rows already signed.

### Checked, and clean

The recolour families do **not** contaminate the embedder benchmark:
`pixelgpt`, which `pad bench embed` scores leave-one-out retrieval over, has
**zero** within-set families, so entry 1's decision stands. The hand-labelled
set has 3 families over 7 of its 362 signed images (~2%) - small, and worth
knowing for entry 14 rather than acting on.

## 13c. `pad variants` spent 5 hours electing representatives (2026-09-03)

The signing half of the pass wrote 287,675 signatures and finished. The
grouping half then ran for **4h47m** without printing anything, and the reason
is one query:

```sql
SELECT id FROM images WHERE variant_id=? ORDER BY ... LIMIT 1   -- 999.3 ms
SELECT id FROM images WHERE shape_sha=? AND variant_id=? ...    --   0.4 ms
```

**Nothing indexes `images.variant_id`.** `group()` runs this once per family to
elect the representative, so each one is a scan of 694k rows - and `REP_ORDER`
opens with `coalesce((SELECT max(cos) FROM align a WHERE a.image_id =
images.id), -2)`, a correlated lookup into `align` for every row scanned. Over
the 18,906 `copy` and `variant` families that is **5.25 hours**; with the
signature in the predicate it is **8 seconds**, a factor of 2,500.

The fix is the predicate, not an index. The rows are the same set either way -
the `UPDATE` immediately above the query has just written this `gid` onto
exactly the rows carrying this signature - and `idx_shape_sha` / `idx_pix_sha`
already exist, so it costs no DDL, no migration and no exclusive lock on 694k
rows. `_attach_one` had the same query for the same reason and is fixed with
it; there it is per *arriving image*, in the `sign` pipeline stage, so a
scraped image that formed a new family paid a second of scan inside a stage
budgeted at 1.0ms.

Two general readings, both of which have bitten this file before:

* **A column added by `ALTER TABLE` gets no index by default.** `variant_id`
  arrived with entry 16 and every query on it was written to be correct, not
  fast. `EXPLAIN QUERY PLAN` on the queries a new column introduces is a
  three-minute check that would have caught this before the pass ran.
* **A phase that prints nothing is a phase nobody measures.** `fill()` reports
  every 2,000 rows and was known to be fine; `group()` reports one dict at the
  end, and five hours of it looked identical to a lock wait from outside.

## 13d. Entry 17 has five rows to work with, and `REP_ORDER` is why (2026-09-03)

Entry 17 asks whether a non-representative family member needs a `merged`
caption of its own, and proposed to answer it by scoring, on the hand-labelled
set, a member's inherited-facet conditioning string against its own merged one.
Counted before building any of it:

| | rows |
|---|---|
| non-representative members with their own `merged` caption, corpus-wide | **5** |
| `opus`-labelled rows in any family at all | 102 |
| ...of which non-representative | 5 |

**This is not a sampling accident, it is `REP_ORDER` working.** Its first term
is `(style IS NOT NULL) DESC` - a member `attrs` has already answered is
elected representative, because electing anyone else discards 8.4s and then
pays it again for the same facets. So a member can only hold a merged caption
when *two* rows of one family were answered before the family existed, which is
the 5. The experiment's own control was designed out by the mechanism it is
testing.

The 102 is the second half of it: the `opus` set was drawn before entry 16, and
before the restore, from a corpus whose recolours `dupes --apply` had already
retired - so 88% of the ruler is on rows with no family. Even manufacturing the
missing arm by spending 8.4s a row, the paired comparison ceilings at ~100 rows
and a CI near +/-0.10, against a difference entry 12b measures at +/-0.045.

So entry 17 is **not "an afternoon, no card"**, which is what it claimed. It is
blocked on the same instrument as everything else (entry 14), and the cheap
thing that unblocks it is a `/label` queue restricted to family members, so
that the labels a person is writing anyway land where this question can read
them. The restore of 88,665 recolours raises the natural rate at which the
existing queue draws a member - 34% of the corpus is now in a family - but it
does nothing for the 866 labels already written.

## 14k. The restore cost a quarter of what it looked like (2026-09-05)

Entry 16 left one claim to check when the backlog drained: `variants.attach()`
should put each of the 88,665 restored recolours into the family whose
representative already answers for it, so bringing them back costs the cheap
lane and not `attrs`. Counted over `added_at` now that `sign` is at 0 pending:

| added | rows | inheriting members | reps / singletons | unsigned |
|---|---|---|---|---|
| 2026-09-03 (the restore) | 88,665 | **66,052 (74.5%)** | 22,613 | 0 |
| 2026-09-04 (a scrape pass) | 62,092 | 56,558 (91.1%) | 5,534 | 0 |

So the restore added **22,613** rows to `attrs`, not 88,665: at § 14g's 62.25
calls/min that is 6.1 hours of card rather than 23.7, and `attrs` pending is
**511,752** against the 484,593 entry 16 measured before it - the arithmetic
closes to within a thousand rows on the two days' reps alone. Nothing is
unsigned, which is the incremental half working: `sign` is a stage, so a
restored or scraped row joins its family on the way in rather than waiting for
the next corpus-wide `pad variants`.

The scrape day is the more interesting row. 91% of what the scraper brought in
is a recolour of something already here - higher than the corpus's 26.6%,
because a fresh scrape of the same subreddits re-finds sprite sheets and their
palette swaps - and every one of those is a row `attrs` never has to answer.

## 14bh. The two labelling queues were quoting point estimates as results, and one of them could not score a class it emits (2026-09-08)

Entries 14, 16 and 30 are all "a person labels things", so the thing that
decides their cost is not the deck, it is the readout that says when to stop.
Both readouts were wrong, in the same direction, and neither was a hard bug.
Nothing on disk changed; this is a correction to what was being *reported* off
rows that were already there.

**Entry 16's yardstick, read for the first time.** 108 pairs judged in `/pairs`
(the entry was written at 11), against `variants.relation()`:

| the test said | copy | recolour | frame | different | agrees | at worst | cards left |
|---|---|---|---|---|---|---|---|
| `copy` | 32 | | | | 1.000 | **0.891** | 151 |
| `recolour` | | 20 | | | 1.000 | **0.832** | 163 |
| `recolour-merged` | | 3 | | | 1.000 | **0.292** | 180 |
| `undecided` | 21 | 13 | 11 | 8 | – | – | – |

**The classifier has not been wrong once in 55 proved judgements**, and that is
also why the entry is still open: 32 of 32 is a point estimate of 1.000 and an
exact lower bound of 0.891, against a bar of 0.98. On a clean run the bound is
`0.025 ** (1/n)` and nothing else, so 0.98 is **183 cards** — arithmetic, not
luck, and not a thing that gets there faster by being right more often. `/pairs`
now prints the bound and the remaining count above the deck rather than leaving
a binomial to be done in the reviewer's head.

**A perfect run is the case where a bare point estimate misleads most, and it is
the case a labelling queue spends most of its life in.** This is the same rule
CLAUDE.md states for a null result, in the other direction: a difference of zero
and a precision of one are both unreadable without a bound, and both had been
sitting on a page for weeks looking like answers.

**`agreement()` could not score a class `relation()` emits.** Each `auto` value
was scored against its own name — `cells.get((a, a))`. `relation()` returns
`recolour-merged` when the colour map is a function but not injective, i.e. a
recolour that merged two shades. There is no such button in `/pairs`, and there
should not be: what that answer *claims to a reviewer* is "recolour". So the
class could never be right, its three correct answers were reported as an
unscored row, and the corpus's `recolour` denominator was 20 when it was 23.
Fixed with a `CLAIM` map from what the classifier answers to what it is
claiming. `"different canvas"` maps to nothing on purpose: `relation()` says in
as many words that it may still be a rescaled copy, so it is a non-claim and is
counted without being scored, like `undecided`.

**`bench.verdicts` was quoting a Wald half-width, which is identically zero at 0
and at 1.** `1.96 * sqrt(p(1-p)/n)` at p=0 is 0.000 whatever n is, so
`qwen3-vl-noun` — which has gone **0 for 3** — printed `0.000 ± 0.000` in
`/label`'s tally and sorted as the best-measured captioner on the page. On the
exact interval it is ±0.354. Every row moved:

| model | n | was (Wald) | is (exact) | verdicts to ±0.022 |
|---|---|---|---|---|
| florence2 | 60 | 0.900 ± 0.076 | 0.900 ± 0.084 | +810 |
| merged | 52 | 0.904 ± 0.080 | 0.904 ± 0.089 | +803 |
| wd-tagger | 54 | 0.852 ± 0.095 | 0.852 ± 0.103 | +1119 |
| qwen3-vl | 51 | 0.843 ± 0.100 | 0.843 ± 0.108 | +1174 |
| joycaption | 51 | 0.824 ± 0.105 | 0.824 ± 0.112 | +1280 |
| title | 44 | 0.727 ± 0.132 | 0.727 ± 0.139 | +1717 |
| qwen3-vl-noun | 3 | 0.000 ± **0.000** | 0.000 ± **0.354** | +773 |

**And that table is the real reading of entry 14, which the entry did not have.**
The headline count is 1,805 verdicts over 415 images, up from the 784/116 the
entry was written on — but `bench.verdicts` excludes `is_pixel_art`, `tag:%` and
`dupe:%` by name, and almost all the growth was tags. **The caption ruler is
~50 rows per model**, so the widths are ±0.084 to ±0.139 and **no two captioner
arms in this table are separable**. `n` is per model and does not pool, so
±0.022 is ~800 more verdicts on the best-placed arm and ~1,200 on the worst.
That is a materially larger bill than "1,200 more labels" and it is a different
bill from the `gt-opus` half (866 subjects), which is unchanged. The count is
now printed beside each row, so the entry's cost is on the page it is worked
from.

**What this does not touch.** § 14bg's finding that `pair_verdicts` cannot be a
*vector* instrument — 108 pairs, 3 with both sides live (*that count is
wrong; see § 14bj*) — is about scoring
embeddings, and does not reach entry 16: the confusion matrix is computed from
the files by `variants.relation()`, and `pair_queue` reconstructs the retired
half from `rejects`, whose files are still on disk. The 498 unjudged pairs in
the deck are all scoreable this way.

## 14bj. § 14bg's "3 of 108" was a join bug: 82 of 166 pairs have both sides live, and 23 of them are `frame`/`different` (2026-09-08)

**Corrects § 14bg.** That section concluded `pair_verdicts` "can never be an
instrument of this kind" from a count of 3 pairs with both sides live. The
count was wrong and the conclusion with it.

A `pair_verdicts` row is keyed by the path `/pairs` *displayed*, which is
`coalesce(clean_path, path)` - the derived file for a live image, the original
for a retired one. Joining on `images.path` alone therefore misses every live
image that has been cleaned, which is nearly all of them.

| kind | both sides live | judged |
|---|---|---|
| copy | 15 | 84 |
| recolour | 44 | 49 |
| frame | **16** | 17 |
| different | **7** | 16 |
| **total** | **82** | **166** |

All 163 distinct images in those 82 pairs have an `emb_image` vector - 163 of
163, no attrition at all. Confirmed three ways: a path->id map built in one
pass over `images` (both columns), a direct `i.path=v.a OR i.clean_path=v.a`
join, and a temp table, all agreeing.

**The half of § 14bg that survives.** A GIF is one `images` row, so an
animation-frame pair still cannot be derived from the columns; `frame` exists
only where a pack shipped the frames as separate files, and `pair_verdicts` is
the only place it is written down. That was the reason the class was missing
from § 14bg's two populations, and it stands.

**The half that does not.** "A labelled pair has a retired member by
construction" is true of `copy` and only of `copy` - 15 of 84 - because
judging a copy is the act that retires one side. `recolour` is kept on purpose
(CLAUDE.md: a recolour is a second answer to the colour half of `attrs`), and
`frame` and `different` are 16 of 17 and 7 of 16, so the hand labels are a
small but usable vector population, including the one class nothing else has.

23 `frame`/`different` pairs is a tiny arm and any AUC off it needs the
interval quoted beside it, per § 14bg's own third correction. But "tiny" is a
different claim from "impossible", and § 14bg made the second one.

Found by the session working entry 16, which is also scoring those 23 pairs
(`probes/pairs_sep.py`, reusing `dupes_sep`'s `stored`/`fresh`/`cosines`/`auc`
so the numbers are comparable to § 14bg's). `probes/dupes_sep.py`'s docstring
is corrected in place - it is code, not the log.

## 14bk. Neither tower can tell an animation frame from a different sprite, and the labels' real yield is a retirement audit (2026-09-08)

**Asked before booking a labelling pass, not after** - the kill-gate rule. Entry
16's deck has agreed with `variants.relation()` 79 times out of 79, so the only
classes left in it are the two no exact test reaches: a `frame` and a
`different` sprite from the same pack. § 13 found those inseparable, but on the
base model only, and the image tower has since moved the duplicate cosine
0.4505 -> 0.8393 (§ 14bg). If a tower separates them at all, more cards buy a
threshold; if neither does, no number of cards makes an embedding do it.

Population: the hand labels themselves, 82 pairs over 163 images, all with
`emb_image` rows (§ 14bj). `pixel_img` vectors computed fresh on cores 8-19,
50 seconds, pipeline untouched. `probes/pairs_sep.py`, reusing `dupes_sep`'s
instruments so these read against § 14bg's.

| class | n | `emb_image` p50 | `pixel_img` p50 |
|---|---|---|---|
| copy | 15 | 0.99021 | 0.98444 |
| recolour | 44 | 0.98985 | 0.99248 |
| frame | 16 | 0.99005 | 0.97577 |
| different | 7 | 0.99006 | 0.98056 |

| AUC | `emb_image` | `pixel_img` |
|---|---|---|
| exact relation vs not (59 v 7) | 0.4722 [0.2591, 0.6877] | **0.8208 [0.6901, 0.9274]** |
| copy vs recolour | 0.6970 [0.5364, 0.8424] | 0.2394 [0.1288, 0.3682] |
| **frame vs different (16 v 7)** | 0.536 [0.268, 0.804] | **0.429 [0.188, 0.679]** |

**The frame answer is no, from both towers.** Base is chance with a wide
interval, which is § 13 again on a population § 13 did not use - hand labels
rather than the dhash band, so the flatness is not an artefact of selecting on
the old cosine. The fine-tuned tower is chance too, and its point estimate sits
*below* 0.5: a frame pair is if anything further apart than two different
sprites. That is the opposite of the hypothesis and it has a reason - the
fine-tune's positives were proved copies and recolours (§ 14bc), so it learned
"same drawing, different palette", and an animation frame is the case where the
palette holds and the *drawing* moves. Nothing in its objective ever asked it
to keep those together.

Read the interval, not the estimate: 16 against 7 cannot show that the AUC is
0.5. What it does do is bound the ceiling - `pixel_img`'s interval tops out at
0.679, so a usable separator is already excluded there, and the base model's
0.804 is excluded by its own point estimate of 0.536 being where it is. Neither
arm is near the degenerate case `dupes_sep.auc`'s docstring warns about.

**The one thing that did reproduce is § 14bg.** `pixel_img` takes
exact-relation-vs-not to 0.8208 [0.6901, 0.9274] where the base model is 0.4722
- corroboration of § 14bg's 0.4505 -> 0.8393 on a population selected by *hand*
rather than by the old model's own cosine, which is the selection § 14bg had to
argue around. (*Corroboration, not an independent reading: only 3 of these 59
positives have both sides outside the families the fine-tune trained on, so
held out this arm is unreadable. See § 14bl.*) Entry 37's stage-level evidence is
stronger than it was this morning.

**One anomaly, flagged and not chased.** `pixel_img` puts copies *below*
recolours (0.2394 [0.1288, 0.3682], inverted from the base model's 0.6970). The
plausible cause is what survives in this table: judging a copy retires a side,
so the 15 `copy` pairs still live are the ones the automatic pass did *not*
take, i.e. rescaled or cropped copies, while `recolour` was the fine-tune's
explicit positive class. That is a guess about a selection effect and belongs to
entry 36, not here.

**What the labels actually bought, which is not what entry 16 asked for.** 83 of
the 166 judged pairs sit on a row that `dupes.dedupe` retired automatically
(`rejects.reason LIKE 'duplicate of %'`, written at `dupes.py:415`; a human
click writes `manual_review` instead). By policy only a `copy` is a retirable
duplicate - a recolour is kept deliberately, see `variants.py` and
`dupes.calibration`. Those 83 break down 69 `copy`, 4 `recolour`, 9
`different`, 1 `frame`:

| | k / 83 | rate | 95% |
|---|---|---|---|
| policy-correct (`copy`) | 69 | 0.831 | [0.733, 0.905] |
| retired but not a copy | 14 | 0.169 | [0.095, 0.267] |
| **retired and not a duplicate at all** | 10 | 0.120 | [0.059, 0.210] |

**This is not a corpus-wide error rate and must not be quoted as one.**
`pair_queue` draws deliberately from *both sides of the retirement boundary*
(`browse.py`, `PAIR_N`), so the sample is the region where the cut-off is
weakest by construction, and 12% is the disagreement rate there, not over the
retirements as a whole. It is also fully reversible: `ingest.retire` keeps
everything, `rejects.reason` names the keeper, and `pad restore --relation`
exists. But it is the first measured false-positive rate the 0.99 veto has ever
had, and it came out of a deck that was pointed at something else.

**Consequence for entry 16.** Its labelling question is answered and its
remaining cards are worth less than the entry claims: `copy`/`recolour` are
proved predicates that 79 hand cards have already agreed with, so the cheap
instrument for the residual doubt is a unit test on synthetic pairs rather than
235 more clicks at a binomial bound (*and those tests already exist:
`tests/test_variants.py` pins `copy`, `recolour`, `recolour-merged`, `different
canvas` and the rescaled case, so the cards would buy a second copy of an
answer we have*); and `frame`/`different` cannot be handed to
an embedding at any n. What is left is the boundary audit above, which wants a
different denominator - retirements sampled uniformly rather than near the cut -
and is a much smaller ask.

## 14bl. Why § 14bk's copies invert, and the caveat on its replication: 0 of 15 copy pairs are training positives, 32 of 44 recolours are (2026-09-08)

§ 14bk flagged `pixel_img` scoring the hand-labelled `copy` pairs *below* the
recolours (0.2394 against a base 0.6970) and left the cause as a guess about
entry 36's training set. It is checkable from the columns, and the guess holds:

| hand label | n | same `shape_sha` | same `variant_id` | both sides held out |
|---|---|---|---|---|
| copy | 15 | **0** | **0** | 1 |
| recolour | 44 | 32 | 32 | 2 |

**None of the 15 live `copy` pairs were ever a training positive.** `variants`
did not group a single one - no shared signature, no shared family - so the
fine-tune never saw them, while 32 of the 44 recolours are exactly the class it
was trained to pull together. The inversion is not the model preferring
recolours to copies; it is the automatic prover having already taken every copy
it could prove, so the ones a person still had to judge are the residue it
could not - all 15 at identical native dimensions but a different silhouette
hash. `/pairs` is the queue for what the exact test cannot answer, which is
what makes this set interesting and also what makes it unrepresentative of
"copies".

**The caveat this puts on § 14bk's replication.** Its 0.4722 -> 0.8208 is on
59 positives of which only 3 have both sides outside the fine-tune's families.
It is a valuable second reading - the population is selected by a person rather
than by the old model's own cosine, which is the selection § 14bg had to argue
around - but it is *corroboration on a differently-selected population, not an
independent held-out one*, and § 14bg's 0.4505 -> 0.8393 remains the number
entry 37 should be quoted on. Held out, § 14bk's arm is 3 pairs and cannot be
read at all.

## 14bt. `/pairs` can now draw uniformly, which is the only draw entry 16's rate can be read off (2026-09-09)

The 12% of automatic retirements that were not duplicates at all (§ 14bk) was
measured on a deck that draws *at* the veto by construction: the strongest
surviving pairs interleaved with one retirement per keeper. That is the rate
where the threshold is weakest, and quoting it as the pass's rate is the
mistake. `/pairs?draw=uniform` draws every retirement in a fixed permutation -
one row per retired *image*, not one per keeper - and the page reports "not a
copy" and "not a duplicate at all" over that draw with exact intervals, beside
the boundary numbers to compare against.

A fixed permutation of `rejects.rowid` rather than `ORDER BY random()`: an
audit accumulates over days and restarts, and a fresh random draw each time
makes the sample the process's rather than the corpus's. The two decks share
`pair_items`, `agreement()` and the verdict table, so the audit costs the
population and nothing else; it starts at n=0 because none of the 166 stored
verdicts was drawn this way.

## 14by. The uniform draw is worse than the boundary, not flatter: a third of the retirements are not copies (2026-09-10)

Entry 16's yardstick, off 113 hand cards drawn by `/pairs?draw=uniform` — one
row per retired *image*, in a fixed permutation of `rejects.rowid`, over all
417,268 automatic retirements rather than the ones sitting on the veto.

| draw | n | not a copy | not a duplicate at all |
|---|---|---|---|
| uniform (the pass) | 113 | **0.327** [0.242, 0.422] | **0.159** [0.097, 0.240] |
| boundary (§ 14bk) | 92 | 0.152 [0.086, 0.242] | 0.109 [0.053, 0.191] |

The entry expected the uniform rate to come in flat or lower — the boundary is
where a threshold is weakest by construction. It is **twice** the boundary rate
on "not a copy", and the intervals only touch (uniform lower bound 0.242,
boundary upper bound 0.242). So the veto's misses are not a boundary effect,
and § 14bk's 12% was an *under*-statement of the pass rather than an
over-statement of it. Counts behind the uniform row: 76 `copy`, 19 `recolour`,
14 `different`, 4 `frame`.

**`rejects.relation` — what `variants.audit` proved about each retirement — is
the axis that sorts them.** The same 113 cards, split by it:

| `relation` | rows in corpus | cards | not a duplicate at all |
|---|---|---|---|
| `copy` | 126,830 | 44 | **0.000**, 44 of 44 copies |
| `moved …` (no exact answer) | 189,794 | 62 | 0.226 [0.129, 0.348] |
| `different canvas` | 12,930 | 7 | 0.571 [0.184, 0.901] |
| NULL (keeper itself retired) | 87,714 | 0 | unauditable |

The proved half of the audit is exactly right and the unprovable half is where
everything went wrong. `agreement()` says the same from the other side: 99 of
99 `copy` and 38 of 38 `recolour` cards agree with `variants.relation()` (lower
bounds 0.963 and 0.907, both still short of `dupes.BAR`), and the only
off-diagonal on a proved class is one `recolour-merged` card answered `copy` -
which the code has proved is impossible, so it is a slip of the mouse, not a
bug.

## 14bz. The retirements were the old cleaner's: unrelated drawings at cosine 1.0000, 0.8673 once cleaned properly (2026-09-10)

`different canvas` retirements do not look like near-misses when you open
them - they are two unrelated pictures. 80 sampled pairs sit a **median 26
phash bits** apart, against 0 for the `copy` class and 2 for `moved`; 71% are
12 bits or more, which is two images drawn at random.

The cause is not the veto. `pad dupes --apply` ran once, on **2026-08-31**, and
every one of its 417,268 retirements was decided by a cosine over `derived/`
PNGs written by the `detect_scale` of § 14bd - the flat-block quantile that
wiped the artwork out of a fifth of the corpus. Two unrelated drawings whose
cleaned files are both blank are one vector. `probes/dupes_reclean.py` cleans
both originals of a sampled pair with each cleaner in turn (the old one loaded
out of git at `3872431^`, not paraphrased) and embeds on the CPU:

| `relation` | n | cleaner of 2026-08-31 | today's cleaner |
|---|---|---|---|
| `different canvas` | 60 | median **1.0000**, 98.3% ≥ VETO | median **0.8673**, **13.3%** ≥ VETO |
| `moved …` | 80 | median 0.9951, 95.0% ≥ VETO | median 0.9919, **60.0%** ≥ VETO |
| `copy` (control) | 60 | — | median 1.0000, 100% ≥ VETO |

Median 1.0000 between pictures 26 phash bits apart is the whole finding: the
old cleaner did not merely blur them, it rendered both sides to the *same*
image. The `copy` control is what makes the probe readable - 60 of 60 still at
1.0000 says the instrument separates the classes rather than disliking
everything it is shown.

**What that prices.** Of the 329,554 audited retirements, today's pixels would
spare 0.867 [0.753, 0.941] of the `different canvas` rows and 0.400 [0.293,
0.515] of the `moved` ones: **~87,000 images, 26% of the audited pass**, on top
of which the 87,714 NULL rows cannot be measured at all because their keeper
has since been retired too.

**The live table still holds those cosines.** `clean.run` drops the vector,
`stats`, `align` and the variant signatures when it rewrites an image's
pixels - but `dupes.cos` is a dot product of that dropped vector, and
`veto`'s pending set is `cos IS NULL`, so nothing ever recomputed it. A
`pad dupes --apply` run today would repeat 2026-08-31 out of the stale column.
Fixed in `clean.run` (one `UPDATE dupes SET cos=NULL WHERE a=? OR b=?`, two
index seeks per rewritten row, `tests/test_clean.py::test_pool_run`), which
covers every future re-clean; the rows re-cleaned *before* the fix still carry
their stale cosine and want one `--veto` pass before anything reads the column
again.

## 14ca. The repair ran: 12,930 images back, 10,241,811 cosines re-scored on today's pixels (2026-09-10)

Both halves of entry 16's step 1 and 2, with the pipeline left running - neither
touches the card.

**The restore.** `pad restore --reason 'duplicate of %' --relation 'different
canvas'`, 12,930 rows, ~8 minutes at 26 rows/s (`ingest.add` re-extracts
features per file). **12,930 restored, 0 still rejected** - not one of them is
something today's ingest filter rejects on its own account. The corpus is
1,183,574 -> **1,196,504**, and the restored rows pend the whole derived chain
behind them. What the restore costs to reverse is worth knowing: `ingest.restore`
deletes the `rejects` row, so the `relation` the audit wrote and the keeper the
reason named are gone from those 12,930 rows - re-retiring them is possible,
recovering *which* keeper displaced them is not.

**The re-score.** The whole `cos` column, not a scoped subset: nothing records
which rows were re-cleaned before `clean.run` learned to null it, and the
current `emb_image` is entirely post-re-clean (embed-image pending was 0), so
re-scoring everything is the only reading that is uniformly correct.

| | |
|---|---|
| pairs | 10,241,811 |
| null out, chunked at 200k | 7s |
| load the 1.19M x 1152 fp16 matrix (CPU) | 56s |
| score | 207s |
| `cos IS NULL` after | 0 |
| `cos = -2` (no vector to compare) after | 0 |

Priced on a 200k slice first, as a kill-gate should be: 60s for the slice of
which 56s was the one-time vector load, so the marginal rate is ~50k pairs/s
and the whole table is minutes, not the hours the row count suggests.

**What the fixed pixels now propose: 25,569 pairs at or above VETO** (12,546
`dhash`, 12,774 `phash`, 249 `sha256` - the last are duplicates by definition).
Every one of them is a pair the *old* cosine put below the cut, because
`dedupe` deletes the rows of everything it takes. **No `--apply` was run**: by
§ 14by the `moved` class wants judging on the re-scored table first, and the
12,930 restored images carry no `dupes` rows at all until a hash pass proposes
them again.

## 14cg. A VLM tells an animation frame from a different sprite, weakly: balanced accuracy 0.642 [0.537, 0.744] (2026-09-11)

TODO entry 39's gate. Neither tower separates the two classes (§ 14bk), so
`probes/frame_gate.py` shows qwen3-vl both images of a pair in one request
and asks "same subject in another frame or pose, or different images".

**The bar was rewritten before the run, and why.** The entry priced its gate
on 23 pairs (16 frame / 7 different) as "17 of 23 clears chance". `/pairs`
held **22 `frame` and 32 `different`** by the time it ran, and against a 32/54
majority, accuracy does not measure the model: always answering `different`
scores 0.593. So the registered gate - in the script's docstring before the
first request - is **balanced accuracy, the mean of the two recalls, with the
bootstrap lower bound above 0.5**.

| run | said same | recall frame | recall different | balanced accuracy | accuracy |
|---|---|---|---|---|---|
| 1 (the gate) | 41 / 54 | 0.909 | 0.344 | **0.626 [0.523, 0.729]** | 31/54 = 0.574 [0.432, 0.708] |
| 2 (with logprobs) | 40 / 54 | 0.909 | 0.375 | 0.642 [0.537, 0.744] | 32/54 = 0.593 [0.450, 0.724] |

**Exploratory, added after run 1:** the AUC of P(same) from the first token's
logprobs is **0.670 [0.521, 0.810]**. The two runs differ by one answer at
temperature 0. 11 seconds of card each, with the card at 99%.

**It passes the bar it was given, and it is a weak instrument.** Its whole
margin is the `frame` class: it calls about two thirds of the different
pairs "same", so it is a prior towards "same" with some signal under it - an
accuracy that does not beat the majority rate on either run, and an AUC
whose lower bound clears chance by 0.021. Against the towers on the same
question (base 0.536, fine-tuned 0.429, § 14bk, on 23 pairs) it is the only
route that points the right way. By the entry's own terms the labelled set is
now the bottleneck: at n=54 the AUC interval is ±0.145 wide.

## 14ce. Entry 16's mechanism: 420,257 edges by path, every runner works a suspect last, and 277,508 images are back (2026-09-11)

§ 14by and § 14bz settled what the 2026-08-31 `dupes --apply` was worth; this
is what replaces it. A duplicate is now recorded and worked last, never
retired on a cosine.

**The graph, snapshotted by path.** `dupe_edges (path, keeper_id, keeper,
relation, cos, origin, at)` holds one row per "this image duplicates that
one". By path, because `ingest.restore` re-adds a file under a new id and
deletes the `rejects` row whose reason was the only place the keeper was
named - § 14ca lost 12,930 edges exactly that way. `pad dupes --snapshot`
copies every `duplicate of <id>` retirement in, resolving the keeper's path
through the live store and then through a decompressed backup:

| source | edges |
|---|---|
| live `rejects` | 404,338 |
| `library-20260910-0438` (before § 14ca's restore at 12:31) | +12,930 |
| `library-20260904-0437` (retirements restored between the two) | +2,989 |
| **total** | **420,257** |

Keepers no store names any more: all **87,714** of the rows `variants.audit`
never reached (their keeper was retired before the oldest backup), and 4
others. `ingest.restore` now writes a duplicate's edge in the same transaction
that deletes its rejects row, so this cannot recur.

**The ordering.** `dupes.last()` is the first `ORDER BY` key of all fourteen
runner selections: 1 for a row with an edge whose keeper is in the corpus (or
unnamed), whose cosine on today's vectors is NULL or at least `VETO`, and that
no person has called a frame or a different drawing. An ORDER BY and never a
WHERE, so every stage still reaches zero. Priced before and after the table
existed:

| selection | without | with |
|---|---|---|
| a prototype over all 1.2M rows, a quarter suspect (temp table) | - | 1.18s |
| the same ordering read off the live `dupes` table instead | - | **12.0s** |
| `attrs` (78k pending) | 1.57s | 2.00s |
| `embed-text` (103k pending) | 0.66s | 0.87s |
| `embed-image` (34k pending) | 1.15s | 1.37s |

The 12.0s is why proposals are copied into the edge table (`dupes.propose`)
rather than joined at read time. Against the chunk each selection feeds, the
cost is small everywhere except `embed-text`, whose ~1.74s chunk (§ 10c) now
carries +0.21s; `embed-image` ran 256 rows every 7.5s at 100% card right after
the restart. `tests/test_pipeline.py` pins that every runner orders on it.

**`--apply` retires proved copies only** (equal non-empty `pix_sha`), and
writes the edge first. `rescore` puts today's cosine on every edge whose two
sides have vectors, and `propose` replaces the `veto` edges from the live
pairs; neither has run yet, because the restored rows have no vectors until
`embed-image` reaches them.

**The restore.** `pad restore --reason 'duplicate of %' --relation-not copy`:
**277,508** images (189,794 `moved`, 87,714 unaudited), **0** rejected again,
in **343s - 809 rows/s**, with feature extraction moved onto 8 threads. § 14ca
was 26 rows/s on the calling thread; the mix here is mostly small
opengameart sprites, so read the rate as a property of this pass, not a
constant. The corpus is **1,491,649**, of which **290,379** sort as suspects
(293,427 carry an edge; the rest have a keeper that is gone or a verdict that
cleared them); § 14ci corrects both.

**The yardstick holds within a stage.** Pending rows split by `dupes.last()`,
at 15:05 with the pipeline up, after § 14ci (`probes/dupes_last.py`):

| stage | pending | suspects | originals |
|---|---|---|---|
| `stats` | 21,190 | 21,190 | **0** |
| `embed-image` | 79,951 | 79,951 | **0** |
| `sign`, `dither`, `aa`, `caption-wd-tagger` | 138,694 | 136,580 | 2,114 |
| `caption-florence2` | 138,339 | 136,580 | 1,759 |
| `embed-text` | 111,296 | 0 | 111,296 |
| `attrs` | 70,595 | 2,446 | 68,149 |

The two stages being worked have no original left while 101,141 suspects
drain. The 2,114 originals in the stages below `stats` are waiting on the
scheduler, not on this order: `dupes.last()` sorts inside a stage, and the CPU
lane still runs a suspect's `stats` before an original's `sign`. Neither the
suspects nor the originals are stuck, since every stage reaches zero either way.
`attrs`' 2,446 pending suspects are rows captioned before today, now suspects
under the snapshot, so they neither confirm nor refute anything; the restored
rows reach `attrs` only through the captioners, which are ordering them last.

## 14ci. The restore over-reached: 141,457 of its rows were proved copies, and `--apply` now retires exactly those (2026-09-11)

**Corrects § 14ce's corpus and suspect counts.** Its restore filtered on
`--relation-not copy`, which trusts `rejects.relation` to name every copy - and
that column names only what `variants.audit` reached. The 87,714 rows it never
reached came back, and **87,691 of them are `sprites-5class` files whose
byte-identical twin was still in the corpus**.

The fix is in the mechanism, not a query: `dupes.dedupe` no longer reads cosine
pairs at all. A proved copy is an image whose `sha256`, or non-empty `pix_sha`,
equals a lower id's - two index seeks a row, over `images` itself, so it sees
rows that have no vector and no pair. Dry runs, pipeline up:

| scope | proved copies | time |
|---|---|---|
| rows restored by § 14ce | **141,457** (85,969 `sprites-5class`, 54,615 `hf:opengameart`, 263 `reddit:IndieDev`, 179 `reddit:PixelArt`, 109 `reddit:gamedevscreens`, ...) | 5.0s |
| the whole corpus | 256,315 | 15.1s |

Applied to the restored rows only (`pad dupes --dedupe --apply --where "path IN
(SELECT path FROM dupe_edges WHERE origin = 'dedupe')"`), with the pipeline up:
**141,457 retired in under a minute**, each with `rejects.relation = 'copy'` so
a later `--relation-not copy` leaves it alone, and an `apply` edge naming a live
keeper (141,303 new; the rest already held that pair).

| after | |
|---|---|
| corpus | **1,350,192** (not § 14ce's 1,491,649) |
| suspects `dupes.last()` sorts last | **149,651** (not 290,379) |
| `rejects` | 511,296, of which 268,287 copies |

Two things this leaves. The other **~114,858 proved copies** in the corpus
predate today and were never retired by anything; `--apply` over them is one
command and is a policy decision, not a repair. And the lesson is the one
§ 14bh taught about bounds, from the other side: **a filter on a column an
audit wrote is as complete as the audit.** Where a proof is cheap - equal bytes
is - filter on the proof.

## 14cj. A copy is proved on the original file: 115,721 retired, and the 161 the cleaner made equal stay (2026-09-11)

**Narrows § 14ci's rule.** `pix_sha` hashes the pixels `clean` wrote, not the
file that was scraped. `probes/copy_proof.py` decoded both original files for
every image that equal `pix_sha` alone called a copy, with the pipeline up:

| copies by § 14ci's rule | 115,883 |
|---|---|
| equal `sha256` | 113,707 |
| equal `pix_sha`, different bytes | 2,176 |
| ... originals decode to equal RGBA | **2,015** |
| ... originals differ in pixels | 93 |
| ... originals differ in size | 68 |

`dupes.dedupe` now treats equal `sha256` as proof and equal `pix_sha` only as
a proposal: it decodes both originals before it retires anything
(`dupes.same_pixels`). Retiring every copy that is proved this way was Juli's
decision.

**The veto first** (entry 16's step 1). `pad dupes --veto` ran the moment
`embed-image` drained, at 15:39. It re-scored 147,912 edges on today's vectors
and proposed 18,946 live pairs. **Then `pad dupes --dedupe --apply`** ran with
the pipeline up and retired **115,721** in about four minutes.

| `probes/dupes_last.py --total` | suspects | images |
|---|---|---|
| before the veto (15:28) | 149,621 | 1,349,936 |
| after the veto (job log) | 96,974 | |
| after `--apply` (15:47) | **96,084** | **1,234,215** |

The veto spared 52,647 of 149,621 suspects, **0.352**. That is inside § 14bz's
0.400 [0.293, 0.515], but § 14bz measured only the `moved` class, so this is a
consistency check, not a replication. Afterwards the old rule finds 159 copies
and the originals differ for every one of them. `rejects` holds 627,273 rows,
384,008 of them copies.

**A person's reject now takes its bytes with it.** § 14cf found 40 byte copies
of manual rejects among the reject-like top 100. `ingest.retire_copies`
retires every live row with the rejected file's `sha256`, and
`restore(copies=True)` brings the same set back, which is what the deck's undo
calls. The 11 live byte copies of 746 manual rejects were retired with
`pad reject`, and 0 are left against 757.
