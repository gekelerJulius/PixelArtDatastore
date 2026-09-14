# Verifying a tag against the image

Part of the measurement log; [the index](README.md) maps every section to its file. Append new sections at the end of the file whose question they answer, under the next free id, and correct an old one with a new one rather than editing it.

## 14n. SAM3 sees pixel art only above 128px, and its verifier is one scalar (2026-09-05)

Entry 5's step 1, the kill-gate: 200 images from the `opus` set, each prompted
with its own hand-written subject noun and with a noun stolen from another
image in the same set. The false noun comes from that set on purpose — drawing
it from an unrelated word list would measure the tokenizer rather than the
detector. Nearest-neighbour upscale to >=512 first, so a 32px sprite is not
measured through the processor's bilinear resize. CPU, 12 E-cores, 21.4s/image
while the card ran entry 0's caption pass; `PAD_DEVICE` does not reach this
model, it was run with `taskset` and `dtype=float32`.

### The model separates three signals and `post_process` hides two of them

`Sam3Model` returns `pred_logits` (per-query text match), `presence_logits`
(one scalar per image-text pair, from a dedicated presence token) and
`pred_masks`. `post_process_instance_segmentation` returns
`pred_logits.sigmoid() * presence_logits.sigmoid()` and thresholds it, which is
also what a web demo shows. That product is why SAM3 reads as all-or-nothing:
`presence_logits` is clamped to +-10, so its sigmoid is 0.9999 or 0.00005 and
it gates every box at once. The underlying per-query score is not bimodal.

| signal | AUC | true p50 | false p50 |
|---|---|---|---|
| `presence` | 0.6967 | 0.1418 | 0.0223 |
| `cls` (best query) | 0.6603 | 0.8348 | 0.7399 |
| `score` (= cls x presence) | 0.7012 | 0.1129 | 0.0161 |
| mask area | 0.5565 | 0.2672 | 0.2270 |

`cls` sits at 0.57-0.84 whether the noun is right or wrong: on its own it
barely discriminates. **The verifier is `presence`,** a single scalar — which
is cheaper than the mask pipeline, and directly comparable to the whole-image
cosine this entry already has.

### It fails the gate, and the size split says why

Entry 5's condition was "clearly above the 0.68-0.76 the cosine already has".

| slice | n | AUC | CI95 | true @ .5 | false @ .5 |
|---|---|---|---|---|---|
| pooled | 200 | 0.697 | [0.646, 0.745] | 0.255 | 0.080 |
| < 24px native | 52 | 0.670 | | 0.096 | 0.019 |
| 24-32px | 51 | 0.649 | | 0.059 | 0.020 |
| 64-128px | 20 | 0.610 | | 0.300 | 0.200 |
| >= 128px | 73 | 0.812 | [0.738, 0.882] | 0.493 | 0.123 |
| < 32px | 103 | 0.650 | [0.573, 0.724] | | |

Native size is `max(width,height)/pixel_scale`, so an 8x-stored 32px sprite
counts as 32. The upscale does not rescue the small end: below 32px the true
noun fires 6-10% of the time, which is a verifier that abstains on the slice
`hf:opengameart` is made of.

### And no threshold buys the precision the entry wanted

On the slice where it does work at all, >=128px:

| presence >= | recall | FPR | precision |
|---|---|---|---|
| 0.30 | 0.616 | 0.151 | 0.804 |
| 0.50 | 0.493 | 0.123 | 0.800 |
| 0.70 | 0.411 | 0.096 | 0.811 |
| 0.90 | 0.260 | 0.068 | 0.792 |
| 0.95 | 0.192 | 0.041 | 0.824 |
| 0.99 | 0.027 | 0.014 | 0.667 |

Precision is flat at ~0.80 across two orders of magnitude of threshold while
recall falls 0.62 -> 0.19. The score is not calibrated in the region that
matters, so tuning the cutoff trades recall for nothing, and entry 5's
98-99% target is not reachable by moving it. Precision here is against a 1:1
true:false prior; a real tag stream is not 1:1, so read the AUC and the FPR,
not this column, when comparing against another verifier.

**Mask area at AUC 0.557 is the finding behind the finding.** Localisation is
the property entry 5 wanted SAM3 for — "it either returns pixels or it does
not" — and localisation is the signal that carries nothing. What works is a
scene-level presence scalar, which is the same *kind* of instrument as the
cosine it was meant to beat.

### SAM3.1 was not measured, and the run that looked like it was is void

`facebook/sam3.1` ships `sam3.1_multiplex.pt` and no HF weights.
`convert_sam3_to_hf.py` runs to completion on it and reports 840,376,374
parameters, but it loads with `strict=False` and the mapping is a total miss:
**1468 missing keys, 1867 unexpected**. The result is a randomly initialised
model, and it scores like one — presence 0.502 for every prompt, true and
false alike. Anyone re-trying this needs a key map for the multiplex layout
first; the parameter count agreeing is not evidence of anything.

**Read § 14p before quoting the comparison above.** This section scored SAM3
against "the cosine's 0.68-0.76", which is § 5's fine-grain figure from a
different setup. Measured on these same 200 rows the cosine is 0.9348, so the
gap is 0.24, not a tie.

## 14o. What the tag-verification problem actually consists of (2026-09-05)

Taken before designing anything, because entry 5 was written as though `attrs`
were the thing to verify:

| tags | rows | distinct |
|---|---|---|
| `source` (scrape metadata) | 1,907,570 | 2,397 |
| `object` | 14,584 | 1,496 |
| `style` | 6,124 | 423 |
| `item` | 3,991 | 487 |
| `character` | 2,252 | 221 |
| `scenery` | 415 | 165 |

`attrs` has run on **6,124 images**, so its tags are not the corpus-scale
problem yet. `wd-tagger` is: 845,423 captions, one per image with a clean
derived file.

**wd-tagger's probabilities were never stored.** The row is the thresholded
list — `frog, mushroom, fire, english text, no humans, ...` — so the model's
own per-tag confidence, the strongest prior available for exactly this
question, exists at inference and is discarded. Recovering it is a re-run.

**The 184 tag verdicts are 25 images.** `verdicts` holds 184 rows with
`model LIKE 'tag:%'`, 134 of them `ok=1` (72.8%), over 118 distinct tags — but
only **25 distinct images**. That is enough to sanity-check a verifier and not
enough to calibrate one, and it is the same 184 rows § 14j could not collect.
Their vocabulary is Danbooru, which confirms the paragraph above: the labelled
set verifies wd-tagger, not `attrs`.

## 14p. The negative control, as a harness: the incumbent was under-reported by a quarter (2026-09-05)

Entry 25 built. `pad verify <scorers> -n N [--set opus|tags]` scores the tag an
image carries and a tag stolen from another image, and takes the AUC over the
two populations. No human label enters it, so ranking a verifier costs minutes
instead of a labelling session; `pad/verify.py` holds the draw, the scorers and
the arithmetic, and `probes/sam3probe.py` is now one instrument in it rather than
the whole experiment.

**Yardstick met:** the harness returns **0.6967** for SAM3's presence head on
the `opus` draw at seed 0 — § 14n's number to four places, because it replays
that run's stored scores against the same triples.

| scorer | AUC (opus, n=200) | 95% CI | dec | acc |
|---|---|---|---|---|
| `cosine` (pixel tower) | **0.9348** | [0.909, 0.956] | 1.000 | 0.965 |
| `cosine:siglip2` | 0.9251 | [0.897, 0.947] | 1.000 | 0.950 |
| `agree` (4 instruments) | 0.7108 | [0.675, 0.748] | 0.475 | 0.947 |
| `sam3` (presence) | 0.6967 | [0.651, 0.743] | 1.000 | 0.715 |
| `agree:qwen3-vl` | 0.6625 | [0.627, 0.698] | 0.375 | 0.933 |
| `agree:florence2` | 0.6500 | [0.615, 0.685] | 0.330 | 0.955 |
| `agree:dataset` | 0.5400 | [0.520, 0.562] | 0.100 | 0.900 |
| `agree:source` | 0.5025 | [0.500, 0.507] | 0.005 | 1.000 |

`dec` is the fraction of pairs the scorer separates at all and `acc` its
accuracy on those. Both are needed: a scorer silent on most rows and a scorer
wrong on most rows both land at AUC 0.5, and they are opposite problems.

**§ 14n compared SAM3 against the wrong number.** "The cosine is 0.68-0.76" is
§ 5's fine-grain figure from another setup; measured *on these rows* the
incumbent is **0.9348**, and the fine-tune is not the reason — base SigLIP2 is
0.9251, so this is not the `pixel` tower scoring its own training captions.
SAM3 does not sit inside the incumbent's band, it loses to it by 0.24, and it
is the only instrument here that answers every row and is right on just 0.715
of the ones it separates. The conclusion of § 14n hardens; the comparison it
made was too generous.

**The absolute numbers belong to this control, not to the problem.** A noun
stolen from another image is an easy negative — nothing here says the cosine
rejects a *plausible* wrong tag. The ranking is what transfers.

### The same table on the population a verifier will actually run on

`--set tags` draws one tag per image from wd-tagger's own output: 845,423 rows
rather than 866, and "true" means "the tagger wrote it", not "it is correct".

| scorer | AUC (tags, n=1000) | 95% CI | dec | acc |
|---|---|---|---|---|
| `cosine` | **0.6170** | [0.598, 0.636] | 1.000 | 0.631 |
| `agree` | 0.5587 | [0.540, 0.577] | 0.412 | 0.638 |
| `agree:florence2` | 0.5525 | [0.534, 0.571] | 0.395 | 0.633 |
| `agree:qwen3-vl` | 0.5130 | [0.507, 0.519] | **0.038** | **0.842** |
| `agree:dataset` | 0.5025 | [0.498, 0.507] | 0.021 | 0.619 |
| `agree:source` | 0.4995 | [0.497, 0.501] | 0.003 | 0.333 |

Everything collapses, and two of the three reasons are the control rather than
the verifiers: roughly half of wd-tagger's tags are wrong (entry 12), so the
"true" population is half negatives; a stolen booru tag (`no humans`, `simple
background`, `focus`) is often true of the thief's image too. The third reason
is real and is the ceiling this cluster is arguing about: at cos AUC 0.617 the
incumbent cannot police this tag stream.

**`agree:qwen3-vl` is the number to build on.** It speaks on 3.8% of pairs and
is right on **0.842** of them — the highest accuracy of any instrument
measured, on either draw, and its coverage is low only because qwen3-vl has
captioned 290,698 of 845,414 images and entry 0 is still running. A feature
that is silent 96% of the time and near-certain otherwise is exactly what a
logistic regression wants and exactly what a single-verifier threshold cannot
use, which is entry 5's case restated as a measurement.

**`source` tags are not an instrument.** They separate 0.3% of pairs and lose
the ones they separate. 1,907,570 rows of scrape metadata, and as a vote on
what is *in* the picture they are worth nothing — entry 24 counted four
independent opinions and there are three.

### The family vote is the best single feature on the real tags, and stacking naively loses

Entry 27, measured on the same harness the same afternoon. `verify.family`
asks whether an image's *recolour siblings* carry the tag too — `variants.group`
has already proved which images are the same artwork in another palette, and
each sibling's own wd-tagger row is an opinion nobody consulted. The image
itself is excluded from its family, or the true tag would score 1.0 by
construction.

| scorer | AUC on the 456 pairs `family` can speak for | dec | acc |
|---|---|---|---|
| `family` | **0.7779** | 0.831 | 0.823 |
| `cosine` | 0.6310 | 1.000 | 0.660 |
| `agree` | 0.5647 | 0.340 | 0.690 |

Pooled over all 1,000 it is 0.7624 at 43.8% coverage — the only feature that
clears 0.7 on the population a verifier would actually police, and it costs one
scan of `images` (41s for 1,000 pairs, all of it CPU).

**The caveat is not small.** A recolour is near-identical input, so a tag wrong
on one member is likely wrong on its sibling: this measures the tagger's
consistency as much as the tag's truth, and it is the *least* independent
feature in the cluster. It says a tag is out of family, not that it is false.

**An unweighted rank-sum of the three is worse than `family` alone**: 0.7385
for `family+cosine`, 0.6236 with `agree` added, against 0.7779. Two reasons,
both of which are instructions for entry 5. The features are far from equal and
an equal weight is the wrong prior — that is what the regression is for. And
silence is not a low score: `agree` is a tie on 66% of these pairs, and
substituting a floor for those NaNs actively misranks them. "Did this
instrument speak" has to enter the model as its own term.

## 14r. Entry 5's ensemble, per condition (2026-09-05)

`pad verify --ensemble` fits a logistic regression over the four features that
exist - `family`, `cosine`, `agree:qwen3-vl`, `freq`, plus a silence term per
instrument - out of fold and grouped by image (`verify.ensemble`, 5-fold
`GroupKFold`). Split by whether `family` can speak at all, because pooling the
two hides the only thing the fit is for:

| rows | ensemble | best single feature | delta |
|---|---|---|---|
| `family` speaks (43.8%) | **0.7802** | `family` 0.7702 | +0.010 |
| `family` silent | **0.6548** | `cosine` 0.6335 | +0.021 |

Real, and small. Worth having because it is ten lines over features that had to
exist anyway, not because stacking rescued anything: an unweighted rank-sum of
the same features scores 0.6236 against `family` alone at 0.7779 (§ 14p), so
the weights are the whole of it, and silence has to enter as its own term
rather than as a floor.

**This section is written up from the run's own report, three days late.** The
number was quoted by TODO.md entry 5 and by § 14x while § 14r did not exist -
two citations pointing at nothing, which is the failure mode this file is meant
to prevent. § 14x is the reproducible version of the same fit on a seeded draw
(0.7266 pooled), and it is the one to re-run.

## 14u. Entry 23 is dead: wd-tagger's confidence is a tag prior, not evidence (2026-09-05)

Entry 23 proposed storing the probability the 0.35 threshold throws away, on
the argument that it is "the strongest per-tag prior available" and that "every
ensemble below is uncalibrated without it". It costs a column, a migration and
a 4h30m corpus re-tag, and its own yardstick was a kill-gate: beat § 14p's
0.697 or do not build on it.

Measured first, on `verify.triples`' negative control, with no column and no
corpus pass - `caption.tagger(..., scores=True)` is the same forward pass over
400 images (`probes/wdprobe.py`). A word scores as the highest probability among
the tags that reduce to it, which is the mapping every other scorer in
`verify.py` is ranked through.

| draw | AUC | 95% CI | true>0 | false>0 |
|---|---|---|---|---|
| `opus` | **0.5564** | [0.540, 0.574] | 12.2% | 1.0% |
| `opus`, where either spoke (13.0%) | 0.9430 | [0.865, 0.999] | | |
| `tags` | 0.8546 | [0.824, 0.885] | 100% | 23.2% |
| `tags`, **where both spoke (23.2%)** | **0.3382** | [0.260, 0.423] | | |

**The 0.8546 is circular and must not be quoted.** On the `tags` draw "true"
*means* "the tagger wrote it", so `true>0` holds by construction: a pooled AUC
there scores the threshold decision the label was taken from, not the
probability. The only non-tautological subset is the 23.2% of pairs where the
stolen word also fired, and there the probability is **0.3382 - significantly
worse than a coin flip**, with the CI excluding 0.5.

**And it points the wrong way for a reason.** On that subset the stolen word is
systematically the *more common* one (mean log-frequency 10.14 against the true
word's 8.33), and probability correlates **+0.360** with corpus log-frequency.
`verify.freq` alone scores 0.1909 on the same rows - the same signal, inverted
and stronger. So wd's confidence is largely a **tag** prior, which the ensemble
already carries as `freq`, and not per-(image, tag) evidence at all. Entry 23's
premise was half right: it is a prior, and a prior over the wrong thing.

The `opus` row is the same shape as `agree:qwen3-vl` in § 14p - near-useless
pooled (0.5564), excellent on the 13% it speaks for (0.9430). That is a feature
with a silence term, not a verifier, and § 14p already established the
distinction. Entry 23 is deleted; no column was added and no re-tag was run.

**What it cost to find out: one 400-image forward pass, no card window, no
migration.** The entry had been sitting behind "blocked on a card slot" for the
4h30m re-tag it assumed it needed, when the number that killed it needed
minutes. Ask the kill-gate on a sample before booking the pass it gates.

### `verify.triples(source='tags')` was never seedable, and it produced a wrong number here

The `tags` branch drew with `ORDER BY random()`, which ignores `seed`. So the
argument `triples` documents as making scorers "directly comparable" did
nothing on the draw § 14p's real-population column was measured on: two runs of
`pad verify` ranked their scorers on different pairs.

It bit immediately. This probe cached its score vector under `(source, n)`, and
the second run zipped that cache against a **fresh** draw - different images,
different words - and printed **AUC 0.7940** out of nothing. The number was
plausible, sat between the two honest ones, and was pure artefact. It is § 5's
rule again: the inputs were wrong, not the model.

Fixed to a multiplicative hash over `image_id`, which is uniform, stable across
runs and processes, still a pushed predicate rather than a sort over 845,423
rows, and shifted by `seed` so a second independent draw is still available.
The probe's cache is now keyed on a hash of the draw itself, so a mismatch
cannot recur silently. **Any `tags`-column number in § 14p predates this and is
not reproducible from its stated command**; the scorers were ranked against
each other within a run, which is what those rankings claimed, but the pairs
are gone.

## 14x. § 14p's tags column, re-collected on a draw that reproduces (2026-09-05)

§ 14u found `verify.triples(source='tags')` was never seedable, which left every
number in § 14p's real-population column un-re-derivable from its own command.
Re-run on the seeded hash draw, `-n 1000 --set tags --seed 0`, on the E-cores
while the card ran entry 22's pass:

| scorer | AUC | 95% CI | pairs | decided | acc | § 14p |
|---|---|---|---|---|---|---|
| `family` | **0.7695** | [0.737, 0.798] | 455 | 0.815 | 0.822 | 0.7779 |
| `cosine` | 0.6120 | [0.592, 0.631] | 1000 | 1.000 | 0.640 | 0.6170 |
| `agree` | 0.5677 | [0.548, 0.588] | 1000 | 0.435 | 0.657 | 0.5587 |
| `freq` | 0.5175 | [0.491, 0.543] | 1000 | 1.000 | 0.506 | — |

**The old numbers were sound, just unreproducible.** Every scorer lands inside
or beside its § 14p value and the ordering is unchanged, so nothing built on
that column has to be revisited - which is worth stating explicitly, because
"the draw was broken" and "the results were wrong" are different claims and
only the first one is true here.

Entry 5's ensemble on the same draw is **AUC 0.7266 [0.705, 0.747]**, n=1000,
out-of-fold and grouped by image - pooled over both conditions, so it sits
between § 14r's 0.7802 where `family` speaks and 0.6548 where it does not.

**Its weights corroborate § 14u from the other direction.** `freq` gets a
**negative** coefficient (-0.325): a commoner tag is *more* likely to be the
stolen one, which is precisely the mechanism that made wd-tagger's
frequency-correlated confidence score below chance. Two independent fits of the
same fact, and neither was looking for it.

| term | weight |
|---|---|
| `family` | +1.069 |
| `family?` (silent) | -0.715 |
| `cosine` | +0.397 |
| **`freq`** | **-0.325** |
| `agree:qwen3-vl` | +0.203 |

## 14z. The neighbour vote is worth +0.078, and the re-embed was worth nothing (2026-09-05)

Entry 26's scorer, and the re-run § 14x was owed on the single-encoder table,
are the same command: both are `-n 1000 --set tags --seed 0`, the identical
draw § 14x used, so every column below is directly comparable with it.
`PAD_DEVICE=cpu` on cores 8-19 with the pipeline holding the card - the whole
run is **3m40s**, of which 41s is the neighbour matmul.

`verify.neighbour` is the fraction of an image's k=16 nearest neighbours whose
*own* wd-tagger row carries the tag being checked. Model-free: the vectors are
stored, the neighbours' tags are stored, and `neighbors.topk` is one
(1000 x 845k) matmul.

| scorer | AUC | 95% CI | pairs | decided | acc | § 14x |
|---|---|---|---|---|---|---|
| `family` | 0.7695 | [0.737, 0.798] | 455 | 0.815 | 0.822 | 0.7695 |
| **`neighbour`** | **0.7526** | [0.732, 0.773] | **1000** | 0.843 | 0.777 | new |
| `cosine` | 0.6111 | [0.592, 0.631] | 1000 | 1.000 | 0.637 | 0.6120 |
| `agree:florence2` | 0.5620 | [0.542, 0.582] | 1000 | 0.410 | 0.651 | — |
| `freq` | 0.5176 | [0.492, 0.543] | 1000 | 1.000 | 0.507 | 0.5175 |

| ensemble | AUC | 95% CI |
|---|---|---|
| without `neighbour` (= § 14x's fit, re-run) | 0.7262 | [0.704, 0.747] |
| **with `neighbour`** | **0.8038** | [0.785, 0.822] |

**The re-embed moved this by nothing, and that is a result with a bound.**
`cosine` went 0.6120 -> 0.6111 and the ensemble 0.7266 -> 0.7262, against a CI
half-width of 0.021 on the same draw: the two-encoder contamination § 14l found
and entry 22 spent 3h52m of card fixing is **1/50th of the CI** on the tag
verifier, and 1/180th of what the neighbour feature is worth on the same scale.
Entry 22 was still right - a corpus embedding table that means two things is
not a defensible artefact, and `dupes`, `variants` and `align` all read it -
but the tag-verification cluster was never what it was costing. Every number
in § 14n, § 14p, § 14r and § 14x can be read as written.

**And the feature nobody had built beat every one that was.** `neighbour`
alone (0.7526) outranks the entire six-feature ensemble it was added to
(0.7262), and its coefficient (+1.379) is the largest in the refitted model by
3.6x. TODO entry 26 predicted "+0.010 is what the last feature was worth"; the
answer is **+0.0776 with non-overlapping CIs**, which is 3.7 CI half-widths.

Why it wins where `family` does not: `family` is the better scorer on the rows
it sees (0.7695) and sees **45.5%** of them - a recolour family is a rare thing
to have - while `neighbour` speaks on 84.3% and needs nothing but a vector.
`design()`'s silence column is what lets the fit use both, and `family?` keeps
a large negative weight in the refitted model, so the two are complements, not
substitutes.

It is also the first scorer here independent of *both* the tagger and the text
tower. `family` asks a near-identical image's tagger row, which measures the
tagger's consistency as much as the tag's truth (verify.py says so); a
neighbour at cosine 0.3-0.8 is a different artwork by a different artist, so a
tag two of them share is evidence about the subject rather than about wd's
priors.

**Repro** — `taskset -c 8-19 env -u PYTHONPATH PAD_DEVICE=cpu
OMP_NUM_THREADS=12 .venv/bin/python -m pad verify --ensemble --set tags -n 1000
--seed 0` is the **with** row (`neighbour` is in `verify.FEATURES` now, so this
is what `--ensemble` fits); the **without** row is the same command at § 14x's
commit, before it was. Swap `--ensemble` for
`cosine,family,neighbour,agree:florence2,freq` for the first table. `neighbors.matrix` used to be pinned to `"cuda"`,
which is why this could not be run beside a pipeline until today; it goes
through `dupes.vectors` now and honours `PAD_DEVICE` like everything else.

## 14dg. Entry 12: wd-tagger has no usable cut below 0.35, and 0.50 sits on the bar rather than over it (2026-09-15)

`probes/tag_confidence.py`, yardstick written into the script before a card was
answered. 3,000 hash-drawn images re-tagged with `caption.tagger(scores=True)`
at a 0.05 floor (38 img/s on the card, the pipeline's own forward pass); 70
cards of 6 chips dealt to fill seven probability bands, 414 of their 420 chips
answered, pooled with the 906 older `tag:` verdicts still valid against today's
tags on 74 images, re-scored for their probability. 1,320 judged tags on 143
images; intervals are a 95% bootstrap clustered by image (§ 5).

| band | n | precision |
|---|---|---|
| [0.05, 0.15) | 63 | 0.603 [0.431, 0.754] |
| [0.15, 0.25) | 65 | 0.662 [0.509, 0.803] |
| [0.25, 0.35) | 65 | 0.723 [0.576, 0.841] |
| [0.35, 0.50) | 264 | 0.739 [0.660, 0.810] |
| [0.50, 0.70) | 302 | 0.818 [0.759, 0.876] |
| [0.70, 0.90) | 311 | 0.859 [0.815, 0.896] |
| [0.90, 1.00] | 250 | 0.972 [0.947, 0.990] |

| cut | n kept | precision of everything kept |
|---|---|---|
| >= 0.05 | 1,320 | 0.818 [0.781, 0.852] |
| >= 0.25 | 1,192 | 0.838 [0.797, 0.873] |
| **>= 0.35 (today)** | 1,127 | **0.845 [0.805, 0.879]** |
| >= 0.50 | 863 | 0.877 [0.844, 0.908] |
| >= 0.70 | 561 | 0.909 [0.880, 0.934] |

The bar was 0.844, what today's cut earns on the old chips, and the deck
reproduces it to the third place (0.845). Read against it:

* **Lowering the cut is ruled out.** The three bands nobody had been shown are
  0.60-0.72, every band below 0.50 has its upper bound under 0.844, and each
  step down costs precision monotonically.
* **0.35 does not clear its own bar on this deck** (lower bound 0.805): 143
  images cannot certify a number it reproduces exactly, so by the rule written
  first the pre-registered answer is "keep 0.35" only in the sense that nothing
  below it is better.
* **0.50 is the lowest cut whose lower bound reaches 0.844, and it reaches it
  exactly**, dropping the [0.35, 0.50) band - 0.739, the weakest band that
  ships today. It is a +0.032 point gain on the deck's mix.

The pooled rows are **deck-weighted, not corpus-weighted**: the upper bands are
mostly the older chips and the lower ones were filled to ~60 on purpose, so
"precision of everything kept" is not the corpus's tag precision at that cut,
and the share of shipped tags a 0.50 cut would drop is not read here (the
3,000-image score distribution was not persisted). The per-band numbers are
what transfers. Nothing is wired: moving the cut to 0.50 means a corpus re-tag
(tags are stored as names only), which is the owner's call.

## 14dm. Entry 12: a 0.50 cut drops a quarter of the shipped tags, three in four of them right (2026-09-15)

`probes/tag_confidence.py --share`: 3,000 live images in the § 2c hash order
(no pixel-art filter, because a re-tag would not have one), re-tagged with
`caption.tagger(scores=True)` at the 0.05 floor; every tag at or above today's
0.35 is counted, with what 0.50 would drop bootstrapped by image. 39.8 img/s at
53% and 144W - `tag()` decodes on the thread feeding the card, so that is the
probe's rate, not the stage's 58.

The wiring check: fresh scores at >= 0.35 give 19.06 tags/image against 19.05
stored, equal on 98.3% of images, so the scores are what the corpus holds.

| cut | tags / image | share of today's tags dropped |
|---|---|---|
| 0.35 (today) | 19.06 | - |
| 0.50 | 14.20 | **0.255 [0.250, 0.259]** |

* No image loses its last tag at either cut (0.000 and 0.000).
* The dropped band, [0.35, 0.50), is right 0.739 [0.660, 0.810] of the time on
  § 14dg's deck (n 264). So a 0.50 cut removes **~3.6 right tags per image to
  remove ~1.3 wrong ones**; corpus-wide, ~3.3M tags dropped, ~2.5M of them right.
* What it buys is § 14dg's kept precision, 0.845 -> 0.877, deck-weighted.

Nothing is wired; a cut is a ~6h re-tag and the owner's call.
