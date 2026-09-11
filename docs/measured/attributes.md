# The SEEN attributes: the answer key, and the instruments scored against it

Part of the measurement log; [the index](README.md) maps every section to its file. Append new sections at the end of the file whose question they answer, under the next free id, and correct an old one with a new one rather than editing it.

## 14ab. The attribute key, blind-scored: what a model has to beat, and what it does not (2026-09-06)

Two questions at once, on the 99 images `/label?q=attrs` had collected by
2026-09-06. First, is the key any good - which is asked by having a *second*
answerer do the same task blind and comparing. Second, is any of the four
attributes reachable by something cheaper than a person.

### The blind trial

Twenty labelled images, rendered from `clean_path` and viewed with no access to
the human answers, four attributes committed in writing before the reveal.

| attribute | agree | |
|---|---|---|
| `edges` | 19/20 | |
| `dither` | 18/20 | |
| `outline` | 15/20 | |
| `viewpoint` | **9/20** | |
| **all cells** | **61/80 (76%)** | |
| all cells, excluding the six contact sheets | **48/56 (86%)** | |

**The whole gap is one behaviour: the model answerer used `unclear` zero times
and the human used it eight, seven of them on the six contact sheets.** A grid
of thirty different drawings has no viewpoint, and answering "the dominant
sprite's" is a wrong answer dressed as a confident one. This is the same
failure `attrs` had at 98% "not applicable" (§ 12d) with the sign flipped: a
forced answer is poisoned whether the escape hatch is missing or merely unused.

The two systematic errors, both worth writing into the question text: a clock
and a fishbowl drawn straight on were called `side view` and are `flat / no
projection`; and `122600`'s outline and `130368`'s stipple were read as shading
and as clean fill. Nothing here is a disagreement about what the picture shows.

### The key's own shape, and what a probe gets off it

| attribute | n (excl. `unclear`) | majority | SigLIP2 probe, k-fold CV |
|---|---|---|---|
| `viewpoint` (4 classes) | 63 | 0.651 | 0.651 [0.520, 0.767] |
| `outline` | 85 | 0.553 | **0.682** [0.572, 0.779] |
| `dither` | 85 | 0.894 | 0.894 [0.808, 0.950] |
| `edges` | 80 | 0.850 | 0.850 [0.753, 0.920] |

Logistic regression on the stored `emb_image` vectors, L2-normalised, stratified
folds, no held-out tuning. **Nothing is established.** `outline` is the only
attribute where the probe beats its baseline at all (+0.129) and its CI still
contains the baseline. `dither` and `edges` reproduce the majority class exactly
- with 9 and 12 minority examples the probe learns "always say no", which is the
correct thing for it to learn and tells us nothing about the vectors.

To resolve `outline` at the effect it is showing, 0.553 -> 0.682 at 95%/80%:
**~120 non-`unclear` labels**, so about 35 more than exist. `dither` does not
need more rows, it needs *positives*: 9 of them puts any recall CI at roughly
+-30pp regardless of instrument.

### `unclear` is a deck problem, not a labelling problem

Unclear rate by drawn-size band (`facets.SIZES`):

```
viewpoint  icon 1/7  tiny 2/20  small 1/8  medium 4/7  large 3/10  scene 18/42
edges      icon 0/7  tiny 0/19  small 1/8  medium 0/7  large 0/11  scene 12/41
outline    icon 0/7  tiny 0/18  small 0/8  medium 0/7  large 1/11  scene  6/41
dither     icon 0/7  tiny 0/18  small 1/8  medium 0/7  large 0/10  scene  4/40
```

Below 256 drawn pixels the questions have answers. Two separate causes above it,
and each has its own fix:

**Contact sheets, and `images.sheet` says they are not sheets.** `label_queue`'s
attrs branch already excluded `coalesce(i.sheet, 0) > 0`, and `sheet` is **0**
for every one of the 151 `pixelgpt-contactsheet` rows and for `hf:lpc-4view`'s
turnarounds. Between them they are **9 of the 29 `unclear` viewpoints**. The
splitter looked at a 5x6 grid of captioned sprites and called it a single
image - see entry 31. The deck excludes the two sources by name in the
meantime, which is exact and costs nothing.

**Photographs and 3D renders.** `stats.notpix < 0` (the bottom 90% of the score)
takes `edges` from **14% -> 5% unclear for 18% of the rows**, and is now in the
attrs queue. It does almost nothing for `viewpoint` (31% -> 25%), because
viewpoint's unclear is the sheets.

### "anti-aliased" is not "not pixel art"

The intuition is reasonable and the data says no. Of the 12 anti-aliased
answers, `2103029` is **16x16 with 13 colours** and deliberately anti-aliased on
the round silhouette; `112628` is 64x64 native at 20 colours. Of the 25 images
carrying both an `edges` answer and an `is_pixel_art` verdict, **all 25 are
`ok = 1` and 4 of them are anti-aliased**. Selective anti-aliasing inside real
pixel art is a technique, not a category error.

What was true is that the question was being *asked of photographs*: 5 of the 12
are above 20k true colours, where "anti-aliased" is trivially yes.
`stats.notpix` separates the two classes at **AUC 0.754 [0.587, 0.921]**, which
is the tell that the deck's population was wrong, not that the attribute is
redundant.

**All 93 `edges` answers were retired to `attr = 'edges@v1'`** - renamed, not
deleted, one `UPDATE` to reverse - because they were collected before the gate
and before the question said what it meant. The question now reads "hard, or
softened **with in-between tones**". For the re-ask to happen at all,
`label_queue`'s "answered" count had to be restricted to `facets.ask_sql()`:
a retired attribute's rows would otherwise hold 93 images out of the deck for
good.

### Dithering, deterministically: 2x2 wins and nothing else came close

Scored on the 85 non-`unclear` `dither` answers (9 positives), AUC by
Hanley-McNeil:

| feature | AUC |
|---|---|
| `checker` - 2x2 window, `a==d and b==c and a!=b`, two colours within \|dRGB\|_1 <= 120 | **0.785 +-0.183** |
| `checker` over lattice steps 1-4 (max) | 0.777 +-0.185 |
| `quarter` - 2x2 windows that are 3-of-one-colour and 1 near other (25%/75% Bayer ramp tones) | 0.746 +-0.192 |
| `specks` - pixel differing from all four neighbours and close to all four | 0.712 +-0.198 |
| autocorrelation of the 3x3 high-pass residual, lags 1-8, four directions | 0.573 +-0.205 |
| peak-to-median of the high-frequency power spectrum | **0.404 +-0.186** |

**The frequency-domain features are worse than chance and it is not a bug.**
Checked: only 10 of 85 images are under 32px and none of them are positives, and
rebuilding the spectrum on the whole image resized to 128x128 instead of a
central crop gives 0.390. The reason is structural - **pixel art is already
periodic**. Tiles, regular grids and repeated hard-edged shapes all put sharp
peaks in the spectrum, so peakiness does not separate. What makes the
pixel-domain test work is the constraint that the two alternating colours be
*close*, and a power spectrum has thrown colour away before it starts. "Try more
scales" was the wrong axis; the colour predicate is the detector.

**`clean_path` is already at the native grid.** Dividing by `pixel_scale` a
second time drops `checker` from 0.785 to **0.632** - `130375` is 1200x1200 with
`pixel_scale` 12 and its `clean_path` file is 100x100. Every pass that thinks in
drawn pixels has this trap in it.

**Dithering here is two footprints, not one.** `351173` is a sword shaded with
scattered isolated greys and scores exactly **0.0000** on the checkerboard test;
`specks` is what sees it, and `specks` is 0.86 on photographs, so it is only
usable behind the notpix gate.

**The bound is the result.** At 9 positives every CI half-width is +-0.19: 0.75
and 0.79 are indistinguishable on this key. Further feature work is
*unmeasurable*, not merely unpromising - the next move on dithering is more
dither labels.

**Rate: 116 img/s** over `clean_path` with `util.tmap`, on a 3,000-image random
draw - **2.02h for 845,414 rows, CPU only, no card.** Of the top 24 by
`checker`, six were cropped and zoomed: five are unambiguous dithering
(a grass checkerboard, a cloud, a pastel ramp, a face, a fish) and the sixth
crop landed on a black region. Against a 10% base rate that is the enrichment
the sampling problem needs - but a dither-ordered sub-deck is a **biased
stratum** and its labels measure recall, not prevalence, so they must pool
separately from the § 2c draw, exactly as `notpix` mode already does.

### Two answers that are not a disagreement

A fishbowl drawn straight on is flat *and* a side elevation and there is no fact
that decides between them, so scoring an instrument strictly against one of them
measures the coin flip. `facets.ALIKE` names the pairs - `flat / no projection`
~ `side view`, `three-quarter` ~ `isometric`, `outlined` ~ `partial` - and every
scorer reports strict and lenient. `unclear` is deliberately alike to nothing:
"I cannot tell" and "it is flat" is a real disagreement, and collapsing it would
hide the one behaviour the blind trial found.

**Repro** (needs the card; `probes/qwenattrs.py` scores the VLM arm):

```bash
systemctl --user stop pad-pipeline.scope
env PYTHONPATH=$PWD .venv/bin/python probes/qwenattrs.py /tmp/qwen.json
```

`facets.ASKED["viewpoint"]` gained **`perspective`** in the same edit - the value
photographs, 3D renders and vanishing-point scenes had nowhere to go, which is
most of the `unclear` that is not a sheet - and the question now carries
"(front-on with no depth is flat)", which is the boundary the blind trial
actually missed.

## 14ac. qwen3-vl cannot answer the attribute questions: three columns, none above baseline (2026-09-06)

Entry 30's whole hope was that the VLM already on the card could label the
corpus and make the answer key a formality. It cannot. All 96 labelled images,
one request each carrying all three live questions with `RULES` disambiguations
and a JSON-schema enum, temperature 0, thinking off:

| attr | n | majority | qwen lenient | 95% CI | n (human decided) | majority | qwen lenient | 95% CI |
|---|---|---|---|---|---|---|---|---|
| viewpoint | 94 | 0.436 | 0.532 | [0.426, 0.636] | 65 | 0.631 | **0.754** | [0.631, 0.852] |
| outline    | 92 | 0.511 | 0.554 | [0.447, 0.658] | 85 | 0.553 | 0.600 | [0.488, 0.705] |
| dither     | 90 | 0.844 | 0.844 | [0.753, 0.912] | 85 | 0.894 | 0.894 | [0.808, 0.950] |

Every confidence interval contains its own majority baseline - `viewpoint`'s
lower bound *is* the baseline, to three decimals. Scoring is lenient
(`facets.agree`, so flat/side-view and three-quarter/isometric do not count
against it); strict is lower everywhere.

**`dither` is the clean kill: the model answered "no dithering" 90 times out of
90.** Not "mostly" - the answer distribution has one entry. It scores exactly
the majority rate because it *is* the majority classifier, and it misses all 9
dithered images. The 2x2 checker of § 14ab is AUC 0.785 on the same 90 rows,
which is not much, but it is not zero, and a constant is.

The other two are the same failure wearing a distribution. `viewpoint` is
"flat / no projection" 74 times in 94 (the human says it 41 times); `outline`
is "no outline" 66 in 92 against the human's 38, on a column the human splits
almost evenly. The apparent 0.754 on decided viewpoints is what answering
"flat" into a 63%-flat subset buys.

**And it never declines: 1 `unclear` in 94, 0 in 92, 0 in 90, against the
human's 29 / 7 / 5.** That is the same behaviour the blind trial found in
Claude and worse - and it is not a prompt bug: the prompt names `unclear`, the
schema lists it, and there is a paragraph telling the model to use it for a
contact sheet or a too-small subject. A forced answer is what a model does when
it has nothing, which is `attrs`' original 98%-"not applicable" over again
(§ 14ab). The 29 images the human could not settle are exactly the ones a
labelling pass most needs to hear "unclear" about.

Throughput is moot at this accuracy but was measured anyway: **96 images in
30.3s = 190 img/min at `PARALLEL = 6`**, so a corpus pass is 74h. That is the
rate to beat if a later model version passes the accuracy gate - and it is a
gate cleared for 30 seconds of card, before any column, migration or pass was
booked.

**What this does not rule out.** One request carried all three questions; per
question would be 3x the cost and might separate them. Bigger images (`LLM_MAX_PX`
is 768, and pixel art is upscaled with NEAREST into it) and few-shot examples
from the key are both untried. None of them are worth doing before the key is
bigger: at n=90 an improvement has to be ~15 points to clear the CI, and
nothing here is close enough to make that plausible.

Repro:

```bash
env PYTHONPATH=$PWD .venv/bin/python probes/qwenattrs.py /tmp/qwen.json
```

## 14ad. The probe ladder on 110 labelled images: `outline` is real, the other three are not (2026-09-06)

§ 14ab ran the probe on 85 rows and could only say "`outline` is the one that
moves". 25 more images later it resolves, and two of the four columns are now
answered in the other direction as well.

Two things changed in how it is scored, and both matter more than the extra
rows:

* **Folds are grouped by `images.variant_id`.** A recolour of a training image
  landing in the test fold is a memorised answer, not a prediction, and this
  corpus is full of them (§ 13). `outline` came out *higher* under grouping
  (0.696 -> 0.717), so the earlier number was not inflated by leakage - but that
  was luck, not method, and nothing below is ungrouped.
* **Features are standardised.** `dith2.peak` is in the thousands and a
  normalised SigLIP2 vector is not, so one un-scaled column owned the whole L2
  penalty: the 4-feature dither probe scored AUC 0.390 before the scaler and
  0.683 after, on identical inputs.

| attribute | n (excl. `unclear`) | majority | SigLIP2 probe | McNemar vs majority | AUC |
|---|---|---|---|---|---|
| `outline` | 92 | 0.543 | **0.717** [0.614, 0.806] | 29/13, **p=0.020** | **0.789** |
| `viewpoint` (5 classes) | 69 | 0.638 | 0.710 [0.588, 0.813] | 6/1, p=0.125 | - |
| `edges` | 51 | 0.745 | 0.725 [0.583, 0.841] | 1/2, p=1.000 | 0.482 |
| `dither` | 92 | 0.902 | 0.902 [0.822, 0.954] | - | 0.455 |

**McNemar is the test, not the overlapping CIs.** The probe and the majority
classifier are scored on the same rows, so their unpaired intervals overlap by
construction - § 14ab read that overlap as "nothing is established" and for
`outline` that was the wrong reading. The paired count is 29 rows the probe gets
right and majority gets wrong against 13 the other way.

**The learning curve says `outline` is finished, not starving.** Same CV at
growing n, 20 subsamples each:

| n | `outline` | `viewpoint` | `edges` |
|---|---|---|---|
| 30 | 0.692 +-0.091 | 0.625 +-0.072 | 0.710 +-0.076 |
| 45 | 0.689 +-0.082 | 0.678 +-0.048 | 0.722 +-0.035 |
| 60 | 0.707 +-0.040 | 0.667 +-0.039 | - |
| 75 | 0.698 +-0.034 | - | - |
| all | 0.717 | 0.690 | 0.725 |

Flat from n=30. **§ 14ab's "~120 labels to resolve `outline`" was answered by 92
and the extra ones would not have bought accuracy** - they bought the *test*,
not the classifier. A linear probe on frozen SigLIP2 tops out near 0.72 here;
past that the representation is the limit, not the key, and the next lever is a
different feature (`emb_naflex`, the entry-1 fine-tune) rather than more cards.

**`edges` and `dither` are not weakly sighted, they are blind.** Both SigLIP2
AUCs are *below* 0.5 on their minority class (0.482, 0.455) - the semantic
embedding does not encode "did the artist anti-alias" or "is this dithered" at
all, which is unsurprising: it was trained to be invariant to exactly that. For
`dither` the deterministic features remain the only signal and § 14ab's ranking
holds on the larger key (`checker_ms` AUC 0.772, `quarter` 0.754, `specks`
0.701, `peak` 0.408 - `peak` is worse than a coin and its FFT idea is dead).

**wd-tagger tags are worth nothing here.** A one-hot over every tag on >=3 of
the labelled images (39 features for `outline`) scores 0.554 against a 0.543
baseline, McNemar 23/22. Ungrouped it looked like 0.652 - the entire apparent
signal was variant leakage, which is the cleanest demonstration of why the
grouping went in. Rung two of the ladder is retired.

**What `dither` needs is positives, not rows.** 9 of 92 at a ~10% base rate
means 300 more random cards buys ~30, and the recall CI stays +-20pp. The deck
is uniform-random by construction; ranking a sample by `checker_ms` and labelling
the top of that list is the same labour spent where the positives are. That is a
biased sample and cannot produce a base rate - it can produce a *threshold*,
which is what entry 32 actually wants.

Repro:

```bash
env PYTHONPATH=$PWD .venv/bin/python probes/probe.py
```

## 14ae. Four backbones, one ceiling: `outline` is 0.72-0.75 whatever the vectors are (2026-09-06)

§ 14ad left one question open - is 0.717 the key's limit or SigLIP2's? - and it
is answerable without a card and without a label. All four registered image
models scored on the same 92 rows, same grouped folds, same probe. **The
pipeline held the GPU at 92% throughout**; `PAD_DEVICE=cpu` on cores 8-19 did
110 images per model in 4-8 minutes.

`outline`, n=92, majority 0.543:

| features | acc | McNemar vs majority | AUC |
|---|---|---|---|
| `naflex` (stored) | **0.750** [0.649, 0.834] | 30/11, p=0.004 | 0.757 |
| `siglip2` (stored) | 0.717 [0.614, 0.806] | 29/13, p=0.020 | 0.789 |
| `pixel` (entry 1's merge) | 0.717 [0.614, 0.806] | 29/13, p=0.020 | 0.788 |
| `dinov3` | 0.707 [0.602, 0.797] | 28/13, p=0.028 | 0.766 |
| `dinov2` | 0.620 [0.512, 0.719] | 24/17, p=0.349 | 0.635 |

**Paired, none of the top four separates from another.** naflex vs siglip2
differ on 13 of 92 rows, McNemar 5/8 p=0.581; naflex vs dinov3, 22 rows, 9/13
p=0.523; siglip2 vs dinov3, 23 rows, 11/12 p=1.000. Only dinov2 is beaten, and
only by naflex (9/21, p=0.043). Three architectures, two pretraining objectives
and 384px-square against native-aspect all land in the same three points, so
**~0.75 is the ceiling of a linear probe on a frozen backbone here, not a
property of SigLIP2**. Take `naflex`: it is top of the table, it is already
stored for the whole corpus, and it costs nothing to switch to.

**`pixel` is identical to `siglip2` by construction and this was a wasted 7
minutes.** cos(siglip2, pixel) is **p50 0.9999, min 0.9995** over the 92
images, and the two probes agree on every single row. `pad finetune` ran with
`freeze_image`, for the reason the comment at `finetune.py:329` gives - the
image tower was the whole of the tag regression - so entry 1 adapted the *text*
tower and `emb_image` is deliberately untouched. **An image-side probe can never
see an entry-1 improvement.** The check is one cosine, and it should be run
before any future "does the fine-tune help X" question that reads image vectors.

**`dither` and `edges` are blind on all four.** dither AUC 0.420-0.462 and edges
0.330-0.589, every one of them straddling or below chance. That is no longer one
model failing: four backbones, including two self-supervised ones with no
language objective to be invariant *for*, cannot see anti-aliasing or dithering
in a pooled global vector. The deterministic `checker_ms` (AUC 0.772) beats all
of them on `dither` by a wide margin, and it is 4 numbers of numpy.

Repro:

```bash
taskset -c 8-19 env PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 \
  .venv/bin/python probes/probe.py naflex siglip2 dinov3 dinov2
env PYTHONPATH=$PWD .venv/bin/python probes/probe_cmp.py outline naflex siglip2 dinov3
```

## 14af. Accuracy was the wrong yardstick: the probes ship as abstaining columns (2026-09-06)

§ 14ad and § 14ae both scored a probe the way a benchmark does - one number, all
rows, forced answer - and concluded `outline` tops out at 0.72-0.75 and
`viewpoint` is undecided. **Both conclusions were an artefact of the yardstick.**
`facets.py`'s own docstring says the consumer is "generator conditioning first,
search second", and a conditioning token has an option a benchmark does not
score: **leave it off**. The alternative to a wrong `outline` token is no
`outline` token, not a coin flip, so what decides whether a column ships is
precision at a coverage - and neither is readable off an accuracy.

**First, the fits were unregularised in disguise.** Every number in § 14ad and
§ 14ae used sklearn's default `C=1.0` at d=1152 against n=92, and nobody checked
it. Sweeping C:

| C | `outline`/naflex acc | top-50% precision | mean confidence |
|---|---|---|---|
| 0.003 | 0.717 | 0.804 | 0.692 |
| 0.03 | **0.772** | 0.826 | 0.805 |
| 0.3 | 0.761 | 0.761 | 0.868 |
| 1.0 (what was reported) | 0.750 | 0.761 | 0.887 |

The accuracy moves 2 points, which is nothing. **The calibration moves the
result**: at `C=1.0` the probe's mean confidence is 0.887 and its top-50%
precision equals its accuracy - the confidence carries no information, so
abstention buys nothing, and a first pass at precision-vs-coverage came back
flat at ~0.75 from 100% coverage down to 20%. Regularised, confidence starts
ranking. **An over-confident probe looks exactly like a probe with no headroom.**

**Nested, so the C is not chosen on the folds it is reported on** (inner
GridSearchCV on the training folds only, outer grouped 5-fold, n=92/69):

| attribute / features | acc (cov 1.00) | prec @ cov 0.75 | prec @ cov 0.50 | rows at 0.50 |
|---|---|---|---|---|
| `outline` / siglip2 | 0.707 | 0.797 [0.683, 0.884] | **0.891 [0.764, 0.964]** | 422,662 |
| `outline` / naflex | 0.728 | 0.783 [0.667, 0.873] | 0.804 [0.661, 0.906] | 422,662 |
| `viewpoint` / naflex | 0.696 | **0.808 [0.675, 0.904]** | 0.824 [0.655, 0.932] | 416,536 |
| `viewpoint` / siglip2 | 0.696 | 0.769 [0.632, 0.875] | 0.853 [0.689, 0.950] | 416,536 |

**`viewpoint` is the reversal.** At full coverage it is 0.696 against a 0.638
majority, McNemar 5/1 **p=0.219** - the number that had it filed as "undecided,
needs double the labels". At three-quarter coverage it is **0.808 precise**, and
its 25% band is 0.941. It was never undecided; it was being asked to answer 30%
of rows it should decline, which is the same failure the human answerer avoids
by pressing `unclear` and qwen3-vl never did (§ 14ac).

**The bar is inter-annotator agreement, not 1.0.** § 14ab's blind trial is the
only measurement of what the key itself is worth: two answerers agreed on
**76% of cells pooled, 86% off the contact sheets**. A probe cannot be asked to
beat its own labels, so 0.86 is the ceiling and `outline`/siglip2 at 0.891 on
422k rows is *at* it, inside CI. The per-attribute blind splits (`outline`
15/20, `viewpoint` 9/20) are n=20 and +-0.19, so the pooled figure is the one to
quote.

**What this does not establish.** The coverage thresholds are read off 92 and 69
rows, so the 0.50-coverage precision CIs are 20 points wide and the operating
point is a shape, not a setting; and a threshold picked on the key is a threshold
fitted on 92 images, which has to be re-measured on the corpus's own confidence
distribution before a pass writes 422k rows. The finding is that the headroom
exists, not where exactly to cut.

Repro:

```bash
env PYTHONPATH=$PWD .venv/bin/python probes/probe_c.py outline naflex siglip2
env PYTHONPATH=$PWD .venv/bin/python probes/probe_nested.py outline viewpoint
```

## 14aj. Entry 30's outline question is settled; the dither deck was never running (2026-09-07)

263 more `outline`/`dither` answers arrived (177 `outline`, 273 `dither`,
against 89 and 101 at § 14ab). Two results, and one of them is a bug report
against the previous day's work.

**`outline` clears its baseline and the probe is SigLIP2, not tags.** n=158
non-`unclear`, majority 0.544, and the baseline CI needs > 0.624 to be beaten:

| features | d | accuracy | 95% CI | McNemar | AUC |
|---|---|---|---|---|---|
| SigLIP2 | 1152 | **0.791** | [0.719, 0.852] | 52/13 p<0.001 | 0.848 |
| wd-tagger tags | 65 | 0.627 | [0.546, 0.702] | 50/37 p=0.198 | 0.651 |
| both | 1217 | 0.766 | [0.692, 0.829] | 50/15 p<0.001 | 0.844 |

§ 14ab's estimate was right to the label: it said ~120 non-`unclear` answers
would resolve it, and 158 did. Tags stay inside the baseline CI and adding them
to SigLIP2 *costs* 2.5 points, so the answer is one instrument, not two. As a
conditioning token it is better than the accuracy suggests - precision at
coverage 0.50 is **0.899 [0.810, 0.955]** over 518,679 rows, and 0.937 at
coverage 0.40 (413,630 rows), because the alternative to a wrong token is no
token (`probe_cov.py`).

**`dither` did not move, because `/label?q=dither` was serving the plain § 2c
draw.** The score-ordered branch was added *after* `if mode == "attrs" or mode
in facets.ASKED:`, and `dither` is in `facets.ASKED` - so the first branch
swallowed it and the sub-deck code was unreachable. 171 cards went through the
uniform draw and returned 21 positives in 263 answers: **8.2%, the base rate**,
which is exactly the enrichment the sub-deck exists to avoid paying for. One
`and mode != "dither"` fixes it; the deck now opens on scores 1.000, 0.942,
0.939 where it was opening on 0.0195, 0.008, 0.007.

The silver lining is that all 266 existing `dither` answers are the unbiased
draw and pool with everything else. `stats.dither` on them scores **AUC 0.776
[0.642, 0.887]**, consistent with § 14ab's 0.785 on a third the positives.
Accuracy is the wrong ruler at 8% prevalence - the majority baseline is 0.918
and beating its CI needs 0.949 - and no learned probe comes close: SigLIP2 AUC
0.652, tags 0.545, the four hand features 0.703. **The pixel feature is still
the best dither instrument in the store.**

**What it would take.** The AUC half-width is 0.122 at n1=21, so +-0.05 needs
about **125 positives**. The corpus has 55 rows scoring >0.5, 220 >0.3 and
2,757 >0.1 (`clean_path`, non-sheet, `notpix < 0` - the deck's own population),
so the top of the fixed order is a few hundred cards deep and no more: the
detector is an enrichment tool with low recall, not a classifier. Those labels
are a biased stratum and do not pool with the 266 above.

**Still open on the same key:** `viewpoint` 0.721 [0.599, 0.823] against a
0.632 majority needing 0.746 - the closest unresolved one, ~30 answers from
being decided. `edges` is 0.725 against a 0.745 majority at n=51 after the
`edges@v1` retirement, with no signal yet.

## 14ak. `viewpoint` at 238 labels: the n=68 reading was optimism (2026-09-07)

300 `viewpoint` answers now (was 101 at § 14ab, 71 at § 14ad), 243
non-`unclear`. § 14ad said ~30 more would decide it. 170 more arrived and the
estimate went **down**:

| n | features | accuracy | 95% CI | baseline | needs |
|---|---|---|---|---|---|
| 68 | SigLIP2 | 0.721 | [0.599, 0.823] | 0.632 | 0.746 |
| 238 | SigLIP2 | 0.651 | [0.587, 0.712] | 0.592 | 0.655 |
| 238 | tags | 0.609 | [0.544, 0.672] | 0.592 | 0.655 |
| 238 | **both** | **0.676** | [0.613, 0.735] | 0.592 | 0.655 |

SigLIP2 alone now *fails* the threshold it looked close to at n=68 - the small
sample was flattering it by 7 points. Only the combined feature set clears, at
0.676 with McNemar 36/16 p=0.008, and it clears by 0.021. **This is the
opposite of `outline`** (§ 14ad), where tags were inside the baseline CI and
adding them cost 2.5 points; there is no general rule about the two feature
sets, only a per-attribute one.

**What it actually learned is flat-vs-not.** Per class, out of fold:

| class | n | precision | recall |
|---|---|---|---|
| flat / no projection | 141 | 0.77 | 0.90 |
| perspective | 32 | 0.50 | 0.44 |
| three-quarter | 16 | 0.64 | 0.44 |
| top-down | 10 | 0.67 | 0.20 |
| side view | 39 | **0.28** | **0.23** |

`side view` is the failure and it is not a labelling problem: `flat` and `side
view` are a `facets.ALIKE` pair precisely because the boundary is thin, and
scoring leniently confirms the probe is not being cheated of anything -
**0.782 lenient against a 0.756 lenient majority baseline**, a 2.6-point gap
where the strict gap is 8.4. Most of the strict win is `flat` recall.

As a conditioning token it is usable anyway, for `probe_cov.py`'s reason:
precision **0.832 [0.752, 0.894] at coverage 0.50** (518,677 rows), 0.915 at
0.30, 0.979 at 0.20. `unclear` is 57/300 = 19% of answers, the highest of the
four questions.

**Ranking of the four after 2026-09-07's labelling:** `outline` resolved and
strong (0.791, AUC 0.848); `viewpoint` resolved and weak (0.676, and only
combined); `dither` unresolved but with a working instrument that is not a
learned probe (`stats.dither` AUC 0.776); `edges` unresolved with no signal at
n=51.

## 14al. The fixed dither deck priced its own detector, and anti-aliasing has a deterministic footprint (2026-09-07)

The `?q=dither` sub-deck ran for the first time after § 14aj's branch-order fix
and 99 cards came back through it. That is enough to answer three things.

**The fix worked, and the enrichment is 3.7x.** The score-ordered rows are
73/97 dithered against 21/254 on the unbiased draw - **31% against 8.3%** - so
a card in the sub-deck buys a positive nearly four times as often. Split at
2026-09-07 13:50, which is when the fix landed; everything before it is the
plain §2c draw whatever its `?q=`.

**`stats.dither` is precise and nearly blind, and the deck measures that
directly.** The sub-deck walks the ranking from 1.000 downwards, so its answers
*are* precision at threshold, no model and no cross-validation:

| `stats.dither` >= | answered | precision | 95% CI | corpus rows |
|---|---|---|---|---|
| 0.80 | 6 | 1.000 | [1.000, 1.000] | 9 |
| 0.60 | 36 | 0.861 | [0.750, 0.972] | 44 |
| 0.50 | 51 | 0.863 | [0.765, 0.941] | 62 |
| 0.40 | 92 | 0.772 | [0.685, 0.848] | 106 |
| 0.30 | 97 | 0.753 | [0.660, 0.835] | 240 |

The column is computed on all 1,037,350 rows, so those corpus counts are the
whole store. At 8.3% prevalence the corpus holds roughly **86,000** dithered
images and the detector puts **240** of them above 0.30: recall about 0.3%.
That is not a finder, it is a purity instrument - which is exactly what the
sub-deck needs it for and exactly what a `dithered` conditioning token cannot
be built on.

**Training on the enriched rows and scoring on the unbiased ones does not
resolve it either.** Out-of-fold over all 351 non-`unclear` answers, AUC
reported on the 254 unbiased rows alone (21 positives, so every CI is ±0.14):

| features | AUC on the draw | 95% CI | (pooled, for scale) |
|---|---|---|---|
| `stats.dither` alone | 0.663 | [0.534, 0.792] | 0.886 |
| SigLIP2 | **0.702** | [0.560, 0.831] | 0.838 |
| wd-tagger tags | 0.613 | [0.495, 0.720] | 0.716 |
| SigLIP2 + tags | 0.673 | [0.511, 0.810] | 0.851 |
| SigLIP2 + `stats.dither` | 0.701 | [0.563, 0.831] | 0.857 |

The gap between the pooled and the honest column is the whole lesson: 0.886
pooled and 0.663 on the draw is the same classifier measured on a stratum it
was selected into. Quote the draw. `probes/probe_dither.py`.

**Anti-aliasing does have a deterministic footprint, and it is the complement
of dithering.** `edges` had no signal at all from the learned probes (0.725
against a 0.745 majority, § 14ab) and the free columns are weak - `n_colors`
AUC 0.681, `true_colors` 0.583, `edge_density` 0.657, `colorfulness` 0.466.
`probes/aa.py::blend` asks the one question the label asks: is this pixel a
*mixture*, i.e. does its colour sit on the segment between its two opposite
neighbours' colours without equalling either? Dithering fakes the same
intermediate tone out of two pure pixels, so the two footprints are opposites,
not variants.

**AUC 0.796** on the 76 non-`unclear` answers, at 104.5 img/s - 2.8h
corpus-wide, CPU only. Not a tuned number: over a 54-point grid of its four
constants it reads 0.763-0.807, and `off < 15` beats `off < 30` at every one of
the other settings, which is how that constant was picked rather than by the
AUC it produced.

The useful half is the *negative* tail, and asymmetrically so:

| | coverage | precision | 95% CI |
|---|---|---|---|
| `blend <= 0.0033` -> **hard pixels** | 0.30 | **0.957** | [0.781, 0.999] |
| `blend <= 0.0087` -> hard pixels | 0.50 | 0.895 | [0.752, 0.971] |
| `blend >= 0.0351` -> anti-aliased | 0.21 | 0.688 | [0.413, 0.890] |
| `blend >= 0.0715` -> anti-aliased | 0.11 | 0.625 | [0.245, 0.915] |

Zero blend pixels proves there is no anti-aliasing; many blend pixels are also
what a gradient, a soft shadow or a resaved JPEG look like. So it ships as a
`hard pixels` certifier and as the sub-deck order for collecting the
`anti-aliased` minority, the same job `stats.dither` does for `dither` - and on
this key the minority is 26/76 = 34%, so the deck is far less starved than
dither's was.

## 14am. The `aa` stage is ~137 rows/s in the lane, and the label deck got a loupe (2026-09-07)

**The scratch bench was a floor and the burst rate was a lie**, which is the
pair worth writing down. `probes/aa.py` measured 104.5 img/s in a single
process, so § 14al booked 2.8h corpus-wide. Through `util.imap` the stage did
103k rows in its first seven minutes - **~250/s**, which would have been a 70
minute pass - and then settled to **~137/s sustained**, 181k rows in 22
minutes, a **~2.1h** pass. Both readings are real: the head of the corpus by id
is small sprites and the tail is not, so an early rate on an id-ordered stage
measures the image size distribution and not the stage. The bench was the
honest number all along (1.3x, not 2.4x). Quote a single-process bench as a
floor for these stages; never quote the first five minutes of a pass at all.

**The pass finished at 15:50**: `stats.aa` holds **1,037,348** rows, 7 of them
`FAILED` (-1.0) for an undecodable file. The failures are written rather than
skipped, so they leave the pending set and cannot stall the stages below - the
pending count is 0, not 7.

Migration and pass ran with the GPU lane up throughout: `stats.aa` is one
`ALTER TABLE` with no index, so `pad migrate` was seconds of exclusive lock, and
`aa` is CPU work in the lane that is idle while `attrs` holds the card.

**The label deck can now be read on a phone.** Every deterministic instrument
in this file is calibrated against labels typed on a 6-inch screen, and until
today the only way to see a 24px sprite's actual pixels was to open the file in
a new tab and lose the card. The pane already spends the horizontal gesture on
yes/no and the vertical one on the page, so the free gesture is the **long
press**: hold anywhere on the image and a 5x loupe rides above the finger and
tracks it, release and it is gone. No zoom state to undo before the next card,
which is why this rather than pinch-and-pan - the deck's whole cost model is
that a card is one reflex.

It is a CSS `background-image` at `image-rendering: pixelated` on the file the
page has already decoded, so there is no canvas, no second fetch and no
library; the alpha checker is the second background layer. The touch point is
mapped through the image's natural size before it becomes a background offset -
`contain` means the element's box is not the image's box, and skipping that
step puts the loupe on the wrong pixel for every sprite that is not exactly the
pane's aspect. `touch-action` is now `pan-y pinch-zoom`, so the browser's own
pinch stays available as the fallback it costs nothing to keep.

**The browser's own long-press had to go, and only one of three fixes worked
everywhere.** A long press on an image opens the save/share menu, which covers
the loupe the instant it appears. `-webkit-touch-callout: none` handles iOS;
`preventDefault()` on `contextmenu` handles Android Chrome; **Android Firefox
honours neither**, because Gecko's long-tap menu is attached to the image
element itself and fires outside the cancellable event. So `#shot` is a `div`
with a `background-image` rather than an `<img>` - a background carries no such
affordance on any browser - and an off-screen `Image()` keeps the prefetch and
reports the natural size the mapping needs. The other two fixes stay: they cost
nothing and they are the ones that document why the div is a div.

## 14an. The dither deck is exhausted, and the extra labels moved the estimate down (2026-09-07)

**215 deck answers, 187 dithered, and 202 of the 239 corpus rows above 0.30 are
now answered.** The sub-deck walks `stats.dither` downwards, so its answers
*are* precision at threshold, and the interval that read 0.753 on 240 rows
reads:

| `stats.dither` >= | answered | precision | 95% | corpus rows |
|---|---|---|---|---|
| 0.60 | 36 | 0.861 | [0.722, 0.945] | 44 |
| 0.50 | 51 | 0.863 | [0.749, 0.936] | 62 |
| 0.40 | 92 | 0.772 | [0.678, 0.848] | 106 |
| 0.30 | 202 | **0.861** | [0.809, 0.904] | 239 |

The 0.40 row is not a dip in the detector - it is 92 answers against 106 rows
where the two bands above it are near-complete, so the same 41 wrong calls are
divided by a smaller denominator. **Read the >= 0.30 line**: 0.861 [0.809,
0.904] over 239 images. The deck reached down to 0.20 and stopped; below that it
has answered nothing, which is why >= 0.20 and >= 0.10 print the same 187/215.

**More labels made the learned probe *worse*, and that is the honest reading.**
The unbiased § 2c draw is unchanged at 254 rows with 21 positives - every one of
the 118 new answers is in the score-first stratum - so training grew and the
denominator did not:

| feature set | AUC on the unbiased draw | pooled |
|---|---|---|
| `stats.dither` | 0.588 [0.450, 0.724] | 0.883 |
| SigLIP2 | 0.594 [0.435, 0.753] | 0.858 |
| tags | 0.617 [0.488, 0.737] | 0.737 |
| SigLIP2 + tags + `stats.dither` | 0.571 [0.406, 0.722] | 0.898 |

SigLIP2 alone read 0.702 [0.560, 0.831] at 351 answers and reads 0.594 at 469.
Every interval crosses 0.5. The enriched positives pulled the boundary towards
the deck's own stratum, which is what a training set drawn score-first does to
an evaluation that is not - and the pooled 0.86-0.90 column is the artifact,
unchanged, sitting beside it as the control.

**So `dither` is finished as a question and more dither labelling buys nothing.**
The instrument that ships is the deterministic one at its own threshold: 0.861
precision over 239 images. The learned probe is bounded by 21 positives in the
unbiased draw, and only an unbiased deck could move that - 12 answers per
positive at the 8.3% base rate, which is 250 cards for ten more.

## 14ao. `/label?q=tags` exists (2026-09-07)

Entry 29's queue, and it is four small edits rather than a new view: the chips,
the `tag:<t>` verdict rows and the undo path all predate it. The queue is the
same § 2c hash draw as every other deck here, with the subject ruler's
three-caption requirement dropped - that requirement is about captions and the
tags question is not - so its verdicts pool with the 450 that arrived as a side
effect of entry 14's labelling.

**"Has a tag left to judge" is a scalar per row, not a split-and-compare.**
There is no table of tags; the chips have always split wd-tagger's one comma
list. `length(x) - length(replace(x, ',', '')) + 1` over `trim(text, ' ,')`
against the count of `tag:%` verdicts is the whole predicate. The `trim` is
load-bearing: a trailing comma counts one tag more than the client renders
chips for, and such a row is served forever, shows no card, and never leaves -
the immortal-row shape the scheduler rules are about, arriving in a queue.

`label_save` gets the same predicate asked of one row, because the caption-based
`done` is false for every card this deck writes and the 400-id cache would
otherwise never see the list run short.

## 14ap. The `edges` deck ran, and it bought the positive tail and a definition problem (2026-09-07)

**94 new answers, 90 of them positive, and the positive tail is now measured.**
Before this batch every `edges` answer sat below `aa` 0.013 - the corpus median -
so the whole upper half of the instrument was unlabelled. The score-ordered deck
fixed that in one session:

| band | answered | anti-aliased | 95% | corpus rows |
|---|---|---|---|---|
| `aa` >= 0.50 | 19 | 0.947 | [0.779, 0.994] | 39 |
| `aa` >= 0.30 | 94 | **0.957** | [0.902, 0.985] | 538 |
| `aa` <= 0.0033 | 24 | 0.958 *hard* | [0.821, 0.995] | 758,181 above it |
| `aa` <= 0.01 | 40 | 0.850 *hard* | [0.717, 0.935] | |

AUC over all 170 scored answers reads **0.913 [0.855, 0.958]** against 0.796 on
the 76 that existed before. **That is not a corpus AUC and must not be quoted as
one**: 90 of the 94 new rows came from `ORDER BY st.aa DESC`, so the number is
computed on a stratum chosen for the score being tested - the same trap § 14an
documents for `dither`, arriving one deck later.

**The labelled set is bimodal and the corpus is not.** Its deciles run 0.000,
0.001, 0.008, 0.020, 0.072, **0.372**, 0.397, 0.417, 0.443, 0.509: only **24 of
170** answers land between 0.02 and 0.30. The corpus puts **40.6%** of itself
above 0.02 and **0.2%** above 0.20. So both tails are now well measured and the
band that decides what the column means for four hundred thousand images has
two dozen labels. The next cards are worth nothing at the top of the ranking and
a great deal in the middle, and no deck serves the middle - `SCORED` is
`ORDER BY DESC`, full stop.

**The blind test found a definition disagreement, not noise** (16 images, model
labels committed in chat before the key was read). Agreement **11/16 = 0.688
[0.444, 0.869]**, and *all five* disagreements go the same way: the model said
`hard pixels`, the human said `anti-aliased`. Four of the five are the same
picture - **a smooth background gradient or interior shading behind shape
boundaries that step cleanly** (a sunset sky at `aa` 0.369, a curtain at 0.416, a
shaded sphere at 0.545, a gradient backdrop behind a hard-outlined `?` at 0.453).

That is exactly what `aa` measures, so the column and the human label agree *by
construction* on gradient images, and the 0.913 above is partly that agreement.
The two readings of the question are different downstream: "are the shape
boundaries blended" is what a `hard pixels` conditioning token has to mean, and
"does this image contain smooth colour transitions" is what the labels currently
say. The fifth disagreement is a genuine miss in the other direction - `1892177`
at `aa` 0.0050, called `anti-aliased` by the human and `hard` by both the model
and the detector.

**What to do about it is a wording change, not a retune.** The card asks about
`edges`; it does not say that a gradient sky behind a hard-edged cloud is not an
anti-aliased edge. Until it does, the instrument is measured against a label
whose meaning nobody wrote down - the § 14 rule about checking what the label
means before quoting an AUC on it, in its non-circular form.

**Run length splits the blend, and it says the labels are about shading**
(2026-09-07, `probes/aa_split.py`). A boundary between two flat regions puts
one or two blend pixels between them; a gradient puts a long unbroken run of
them. Same predicate as `aa.score`, counted by run instead of by pixel, so it is
the same forward pass. Over the 170 scored `edges` answers:

| feature | AUC |
|---|---|
| `aa` (all blend pixels) | 0.913 [0.857, 0.960] |
| `ramp` (runs >= 3 - gradients, blur) | **0.921** [0.877, 0.960] |
| `iso` (runs <= 2 - classic edge AA) | 0.830 [0.754, 0.897] |
| `iso` as a share of `aa` | **0.311** [0.204, 0.428] |

The last row is the finding: **below chance**, and it is not a broken feature.
It says that the more of an image's blend is *isolated edge* rather than *long
ramp*, the more likely the answer was `hard pixels`. The labels track softness
of rendering, not blending of boundaries - which is what the blind test's five
disagreements said qualitatively, now with a number on it.

It also kills the tempting fix. "Just score the isolated runs and you have the
edge detector" does not hold: heavily anti-aliased and blurred images produce
multi-pixel ramps too (`188775`, a soft grey UFO both raters called
anti-aliased, is `ramp` 0.323 against `iso` 0.059), and a striped texture
produces isolated ones (`253721`, a curtain, is `iso` 0.323). Run length
separates *gradient from step*, which is a real facet, and it is not the same
axis as *edge blended or not*.

## 14aq. A score-ordered deck labels the wrong end, and log bins say by how much (2026-09-07)

`dither` and `edges` were both drawn `ORDER BY score DESC`, which fills the
minority class fast and then labels the same handful of rows forever. Binning
the two columns by log score - both are power laws, so equal-width bins put 92%
of `aa` in one bin and 19 of 20 *equal-mass* quantiles of `dither` below 0.0153
- shows what that bought:

| bin | `edges` corpus | labels | `dither` corpus | labels |
|---|---|---|---|---|
| 0.010-0.018 | 125,159 | 7 | 22,361 | 15 |
| 0.018-0.032 | 231,722 | 11 | 13,512 | 5 |
| 0.032-0.056 | 172,257 | 8 | 8,631 | 6 |
| 0.056-0.10 | 35,361 | 6 | 4,988 | 3 |
| 0.10-0.18 | 16,167 | 4 | 2,210 | **0** |
| 0.18-0.32 | 3,572 | **0** | 716 | 44 |
| 0.32-0.56 | **402** | **87** | **160** | **132** |
| 0.56-1.00 | **16** | **7** | **48** | **40** |

94 of `edges`' 170 labels sit in two bins holding 418 corpus rows between them,
and the 3,572-row bin below them has none. **This corrects § 14an's "more dither
labelling buys nothing"**: that was true of the top-first deck, which has
answered 202 of the 239 rows above 0.30 and has nothing left to serve. It is not
true of the column - the 0.10-0.18 bin is 2,210 unlabelled rows with zero
answers, and it is nearer the threshold than anything already labelled.

`browse.label_queue()` now orders the `SCORED` decks by
`(labels already in this row's bin) + row_number() over (partition by bin)`,
which fills from the sparsest bin and keeps the bins level within one deck. The
`row_number()` half is load-bearing: on the label count alone every empty bin
ties, and the § 2c hash then serves them in proportion to bin size, which is the
unbiased draw again with extra steps. Both decks now return 400 ids spread over
14 bins (`edges` 22-33 per bin, `dither` leaning 40-45 into the sparse
0.018-0.18 band) instead of 400 from the top two. Cost is 2.09s -> 3.03s per
deck build, once per 400 cards.

The labels stay a stratum and still do not pool with the § 2c draw - more so,
not less. They are reconstructible exactly because the score is stored:
precision at a coverage is the per-bin positive rate reweighted by the corpus
histogram above, which is a tighter estimate than the top-first deck could give,
but it is never the raw count.

## 14ar. `edges` is three values now, and 189 answers went back in the deck (2026-09-07)

§ 14ap's finding - `iso` as a share of the blend scores **0.311 [0.204, 0.428]**,
below chance, against the `edges` labels - says the two-value question was
answered as two different questions. The v3 card asks about the boundary and
gives the interior its own answer:

| answer | at a colour boundary | inside a region |
|---|---|---|
| `anti-aliased` | 1-2 in-between tones on the boundary | anything |
| `soft shading only` | a clean 1-pixel step | a long run of tones - gradient, blur |
| `hard pixels` | clean step | flat, or banded in deliberate steps |

Checking the boundary first and only falling through to the interior is what
makes the three exclusive, and the 5x long-press loupe already on the card is
the instrument: count how far the in-between tones run. That count is exactly
what `iso` and `ramp` measure, so the eye and the detector are on the same
quantity.

**The 116 `anti-aliased` answers cannot be re-derived and were parked**, with
the 73 `unclear`, in `edges@v2` (189 rows; nothing is deleted). The reason is a
count, not a preference:

| the 116 `anti-aliased` | rows |
|---|---|
| ramp-only (shading, no edge blend) | 19 |
| iso-only (edge blend, no shading) | 10 |
| **both present** | **71** |
| faint, neither | 16 |

61% contain both phenomena, so no rule recovers which one the labeller meant.
The 54 `hard pixels` are **kept**: v2-hard implies v3-hard, and 47 of the 54
have neither phenomenon at all. 3 carry a ramp above 0.05 and are the known
impurity in that class.

`SCORED` still bins `edges` by `stats.aa`, which is now the *union* of the two
things the card separates. That is right for a draw and wrong for a detector:
scoring v3 means `iso` against `anti-aliased` and `ramp` against
`soft shading only`, and neither is a stored column yet. Ask that question after
the labels exist, not before - `ramp` already reads 0.921 against the mixture.

## 14as. The reweighting cannot be validated yet, because the two strata do not overlap (2026-09-07)

The plan in § 14aq was to check the bin-reweighted stratum estimate against the
254 unbiased § 2c answers before trusting it. Over the 414 `dither` labels with
`dither > 0` (199 unbiased, 19 positive; 215 stratum, 187 positive):

| estimate | corpus prevalence | bins covering |
|---|---|---|
| direct, unbiased 199 | 0.0955 [0.0553, 0.1357] | - |
| reweighted, stratum only | 0.9633 [0.9503, 0.9751] | **0.001 of corpus** |
| reweighted, all labels | 0.0784 [0.0460, 0.1149] | 0.997 |

The last two rows are not a validation, they are the finding. **The top-first
stratum lives entirely in bins 13-15 and those bins are 0.1% of the corpus**:
215 cards bought information about 924 rows. Its reweighted "prevalence" of 0.96
is the correct answer to a question about a thousandth of the store, and the
"all labels" row agrees with the unbiased draw only because the stratum
contributes 0.001 of the weight - it is the unbiased estimate with a rounding
error added, and proves nothing.

The within-bin bias check therefore **cannot be run**: there is no bin holding a
usable sample from both decks. Only bin 13 has any overlap at all, 1 unbiased
row against 43 stratum rows.

What the unbiased 199 do give, on their own, is a calibration curve over 99.6%
of corpus weight - which is more than the pooled AUC ever said:

| bin | 0.0001-.0018 | .0018-.0032 | .0032-.0056 | .0056-.010 | .010-.018 | .018-.032 | .032-.056 | .056-.10 |
|---|---|---|---|---|---|---|---|---|
| positive rate | 0.00-0.07 (n=68) | 0.06 (31) | 0.05 (20) | 0.11 (28) | 0.05 (22) | 0.20 (15) | 0.60 (5) | 0.33 (6) |

Monotone from bin 8 up and flat below it, on 3-31 rows a bin. That is the shape
a threshold is chosen from, and the reason it is not yet usable is n, not bias.

**So the order changes: label before adding the column.** The balanced deck
serves bins 0-13, which is exactly where the unbiased rows are, so ~400 cards
gives every bin from 4 to 12 both a balanced and an unbiased sample and the
overlap check becomes answerable. Nothing else unblocks it.

The provenance column is still needed, and § 14aq sharpened why: the top-first
stratum was identifiable *by score alone*, because bins 13-15 had no other deck
that could reach them. From now `q=attrs` (the § 2c draw) and `q=dither` (the
balanced draw) both produce `dither` answers in every bin, so `a.at < CUT` can
no longer separate them and no constant can. One `TEXT` column on `attributes`,
written by `browse.label_save()` from the card's mode.

## 14at. Balanced cards moved `dither`'s usable threshold by 34x in coverage (2026-09-07)

§ 14as could not run the within-bin check because the two strata were disjoint.
Two sessions on the balanced deck (261 non-`unclear` answers, bins 0-12) fixed
that. Per-bin positive rate, by deck:

| bin (`dither`) | corpus w | unbiased | balanced | top-first |
|---|---|---|---|---|
| .0001-.0018 | 0.086 | 0.00 (n=19) | 0.00 (n=17) | - |
| .0018-.0032 | 0.086 | 0.00 (13) | 0.04 (23) | - |
| .0032-.0056 | 0.084 | 0.07 (14) | 0.05 (21) | - |
| .0056-.010 | 0.084 | 0.00 (22) | 0.00 (12) | - |
| .010-.018 | 0.148 | 0.06 (31) | 0.00 (7) | - |
| .018-.032 | 0.159 | 0.05 (20) | 0.12 (17) | - |
| .032-.056 | 0.185 | 0.11 (28) | 0.11 (9) | - |
| .056-.10 | 0.092 | 0.05 (22) | 0.06 (16) | - |
| .10-.18 | 0.032 | 0.20 (15) | 0.25 (20) | - |
| .18-.32 | 0.019 | 0.60 (5) | 0.52 (29) | - |
| .32-.56 | 0.012 | 0.33 (6) | **0.74 (27)** | - |
| .56-1.0 | 0.007 | 1.00 (3) | 0.80 (30) | - |
| 1.0-1.8 | 0.003 | - | 0.88 (33) | - |
| 1.8-3.2 | 0.001 | 0.00 (1) | - | 1.00 (43) |

(bin labels are the log-spaced edges x10^-2 from bin 4 down; the first four rows
are x10^-4.)

**The check runs and it passes, with a real bound now.** Over the 11 bins with
n>=5 in both - **98.8% of corpus weight** - balanced minus unbiased is
**+0.0122 [-0.0370, +0.0639]** at 564 stratum labels (it read +0.0104 [-0.0454,
+0.0758] at 261, so the point estimate held and the bound kept narrowing). That
is an eighth of the prevalence it estimates (0.0955), and the interval now rules
out any bias above 0.7x that prevalence. It was +0.0452 [-0.0637, +0.1692] over
23.4% of weight two sessions earlier. The two decks are
interchangeable within a bin; the reweighting is sound.

Efficiency: 261 balanced cards cover **0.997** of corpus weight where 215
top-first cards covered **0.001**.

**Precision at coverage** (unbiased + balanced, top-first excluded):

| >= `dither` | corpus rows | precision |
|---|---|---|
| 0.0100 | 52,625 | 0.479 [0.405, 0.555] |
| 0.0178 | 30,264 | 0.654 [0.568, 0.734] |
| 0.0316 | 16,752 | 0.729 [0.643, 0.810] |
| **0.0562** | **8,122** | **0.761 [0.678, 0.838]** |

Against the shipped § 14an number - **0.861 [0.809, 0.904] at >= 0.30, over 239
rows**. This is a **trade, not a free lunch**, and the first reading of it here
was too kind: with 96 balanced cards the estimate was 0.817 [0.710, 0.896] and
the intervals overlapped comfortably; with 261 it is 0.761 and they barely
touch. `>= 0.056` is about **0.10 of precision cheaper for 34x the rows**. Which
one ships depends on what the token is for - a purity filter for a training
subset wants 0.30, a `dithered` facet on 8,122 images wants 0.056 - and the
point is that the choice now exists, where the top-first deck could only ever
offer one end of it.

Not to be over-read: the curve is a plateau from 0.032 up (per-bin 0.74, 0.80,
0.88), so the exact cut inside it is arbitrary. And **nothing at or above 0.10
is estimated here** - bins 13-15 hold exactly one non-top-first label. Bins 14
and 15 are 82.5%/83% enumerated by the old deck, so their rates are near-census
and fine; bin 13 is the top 43 of 716 and is not. The balanced deck reaches bin
13 only *after* the sparser ones, because the draw counts all 44 labels already
there regardless of which deck wrote them - it is 20 of the next 400 cards, and
672 unlabelled rows remain in it. Three sessions on, bin 13 still has **one**
non-top-first label, and it is what makes the `>= 0.10` row of the curve read
0.661 [0.585, 0.736]: bin 13 carries 24% of the weight above that cut on the
strength of that single answer. The number is an artifact of one card, not a
fall in precision above 0.056.

## 14au. A group's labels certify almost nothing; its instrument certifies a lot (2026-09-07)

"Every LPC sprite I have looked at is non-dithered, and probably all of them are
outlined" is a rule with an error rate, and the store can express hundreds of
candidate groups: `source`, reddit `sub`, opengameart `author` and `collection`,
dataset `category` / `family` / `gt_class`, `license`, `format`, `pixel_scale`,
`has_alpha`, palette size, pixel area, aspect, sheet parentage, variant family,
the `attrs` facets (`style`, `medium`, `perspective`, `setting`), the source's
own tags, `image_tags`' object tags, and all 9,544 wd-tagger tags.
`probes/groupprop.py` scores every one of them against the human answer key;
`groupdither.py` and `groupauto.py` are the two follow-ups it forced.

**Three findings, and the first two are corrections.**

**A clean sweep is worth much less than it reads.** One-sided 95% Clopper-Pearson
on k of k:

| 5/5 | 10/10 | 13/13 | 20/20 | 29/29 | 40/40 | 59/59 | 120/120 |
|---|---|---|---|---|---|---|---|
| 0.55 | 0.74 | 0.79 | 0.86 | 0.90 | 0.93 | 0.95 | 0.98 |

`hf:lpc-4view` is 13 of 13 `no dithering` over 199,015 images - certified purity
**0.79**, against a corpus rate of 0.94. The rule is true and it is *worse than
saying "no dithering" everywhere*. Nothing in the store has enough labels in one
group to clear its own base rate except by going the other way: a group is
informative when it is unusually *impure*, and 19 of the 20 sources are not.

**The § 2c attrs deck is round-robin over `source`, so a pooled label rate is
not a corpus rate - it is the unweighted mean over sources.** The three sources
holding 87% of the corpus carry 22 of the 159 `outline` answers, and r/blender's
110 images carry 9. Reweighting each source's own rate by its corpus share:

| attribute | pooled | source-weighted |
|---|---|---|
| `dither` = dithered | 0.083 | **0.059 [0.005, 0.117]** |
| `outline` = outlined | 0.541 | **0.844 [0.760, 0.917]** |
| `viewpoint` = flat | 0.583 | **0.680 [0.594, 0.761]** |

`outline` is the one that matters: the answer key reads as a 54/45 split and the
corpus is more like **6 outlined to 1**. Every prevalence quoted off this deck -
including the 0.08 `dither` base rate used throughout § 14a* - is the source-mean
unless it says otherwise. The draw itself stays round-robin (it is what makes
per-group rates unbiased, and a proportional draw would be a survey of
opengameart); what changes is that a corpus-level number off it must be
reweighted, and that the three big sources are where the next labels are worth
most - 4, 10 and 8 answers is not a stratum.

**The instrument beats the labels by two orders of magnitude.** Every image has
`stats.dither`, and § 14at fitted P(dithered | log-score bin). A group's rate is
then its own bin histogram against those numbers - an estimate over *all* of it,
with the human labels spent on the calibration instead of on the group:

| group | images | est. dithered |
|---|---|---|
| `hf:opengameart` | 390,091 | 0.042 |
| `hf:lpc-4view` | 199,015 | 0.075 |
| `reddit:PixelArt` | 252,000 | 0.107 |
| `reddit:gamedevscreens` | 22,322 | 0.160 |
| palette <= 8 colours | 217,728 | 0.047 |
| palette <= 256 colours | 49,035 | 0.177 |
| author `reddit:PixelArt/v78` | 469 | 0.425 |
| meta tag `liquid` / `goo` | 357 | 0.241 |

The check that licenses this is the last block of `groupdither.py`: predicted
against observed on each source's own unbiased labels. 19 sources, and the two
move together (lpc 0.065 vs 0.000, r/PixelArt 0.072 vs 0.214, pixilart 0.236 vs
0.500, r/AnimatedPixelArt 0.146 vs 0.143) - noisy at n=12-17 apiece, no source
where the calibration is obviously not the corpus one. `outline` has the same
shape through a different instrument, the stored SigLIP2 probe over 622,421
images: at conf >= 0.75 it agrees with the human answer **40 of 42** where it
says `outlined` and **29 of 29** where it says `no outline`.

**What the groups are actually good for is drawing the deck, not filling it in.**
wd-tagger's tags have 100% coverage, and the ones that separate cover most of the
corpus: for `viewpoint`, 32 tags separate at p<0.01 over 977,310 images -
`outdoors` 3/39 flat, `no lineart` 29/30, `looking at viewer` 38/42, `blending`
29/31. For `dither`, `night` is 4/8 and `star (sky)` 2/8 against a 0.94 base -
a 6x enrichment available for the asking, from a column that is already there.
`palette <= 8` versus `palette <= 256` is a 3.8x spread on the same attribute.

## 14av. Five decks became one, and the draw is a deficit over five axes (2026-09-07)

§ 14aq balanced `dither`'s deck across log score bins; § 14au showed the *other*
deck was round-robin over `source` and had spent 87% of the corpus's entitlement
on 13% of it. Those are the same problem twice, and `label_queue` was carrying
five answers to it: the § 2c hash draw, the same draw narrowed to one attribute
(`?q=viewpoint`, `?q=outline`), and two score-first sub-decks. All four facets
now come off one query.

**The rule.** A row sits in one cell per axis. The cell's *entitlement* is its
quota share of the deck; its *spend* is the answers already in it plus this
deck's own running count in it (`+ row_number()`, for the reason § 14aq gives -
on the stored count alone every empty cell ties and the hash then serves them in
proportion to cell size, which is the unbiased draw with extra steps). Need is
`sum over axes of spend / entitlement`, smallest first.

**Two quota rules, because the axes answer different questions.** Provenance
axes - `source`, palette size - get **sqrt of the candidate count**: opengameart
stays ahead of r/blender without taking 40% of every deck, which is what a
corpus prevalence needs and what round-robin got wrong by a factor of six on
`outline`. Score and probe axes - `stats.dither`, `stats.aa`, the stored
`outline` probe's confidence - get a **flat** quota: those cells exist to resolve
P(answer | score), and a bin holding a million rows is no more informative there
than one holding four hundred.

**Three things had to be right or the draw silently degenerates.**

* **A NULL cell is not a free ride.** With `CASE WHEN score > 0 THEN bin END`,
  a row the detector scored zero contributes no term at all and is therefore
  cheapest: 214 of the first 400 cards came back scoreless. Every expression
  names a cell for every row (`ditherz`, `p?`).
* **`MATERIALIZED` is load-bearing.** `cand` is referenced sixteen times and
  sqlite re-ran the whole candidate scan per reference: **3.8s against minutes**.
* **The hash prefilter is free.** The draw serves 400 rows and orders by that
  hash inside a cell anyway, so restricting to a fifth of the corpus costs
  nothing and takes five window sorts from 19s to 3.8s. It is also the one thing
  a three-row test store trips over, which is what `tests/test_label.py`'s ids
  are chosen around.

400 cards, current corpus: `source` r/PixelArt 170 / lpc 130 / opengameart 65 /
r/IndieDev 14 (sqrt over *candidates*, which is not the corpus - lpc's members
inherit and most of opengameart is already answered); palette 7 buckets over 10;
`dither` bins 36/26/23/31/58/56/47/37 across bins 0-7 with 47 in the zero cell;
`aa` bins peaking 73/67 where the corpus is; probe confidence 123/123/26/6 plus
122 with no probe row.

**Every label this deck writes is a stratum row, and there is no unstratified
deck left to pool with.** That is the deliberate trade: all five axes are stored
columns, so the stratum is exactly reconstructible and any corpus number is the
per-cell rate reweighted by the corpus histogram - which § 14at showed is
*tighter* than the unstratified draw, not looser. What it costs is that a pooled
count off `attributes` is now always wrong, where before it was only wrong for
the two score-first decks.

Retired with it: `?q=viewpoint`, `?q=outline`, `?q=dither`, `?q=edges` and the
`SCORED` map. `mode_of()` folds an unrecognised `?q=` onto the subject deck -
`?q=dither` stayed a live url after its branch went and served a differently
drawn queue under the old name.

## 14aw. A second labeller is worth having and it is not qwen3-vl - but on the two questions it can answer, the stored instrument already beats it (2026-09-07)

§ 14ac ruled qwen3-vl out as *the* labeller on 96 rows. This asks the narrower
question the deck actually raises: is a second answerer - Claude or qwen -
worth running over the human's cards, as a key-expander or as a check? Both
arms saw the same 60 images, blind, and committed all four `facets.ASKED`
answers to a file before the key was opened
(`probes/blind.py`, `blind_qwen.py`, `blind_score.py`).

The draw is two strata, because a uniform sample of the key is 92% "no
dithering" and cannot see a constant classifier: 30 images carrying three or
four answers (the only rows that score `viewpoint`, `outline` and `edges` at
all) and 30 dither-only rows balanced 15/15 on the human's answer. Every rate
below is also given per human class, so the stratification cannot flatter one.

Lenient scoring (`facets.agree`); strict differs only on `viewpoint`.

| attr | n | majority | claude | 95% CI | qwen | 95% CI |
|---|---|---|---|---|---|---|
| `dither` | 60 | 0.700 | **0.950** | [0.861, 0.990] | 0.733 | [0.603, 0.839] |
| `outline` | 30 | 0.633 | **0.767** | [0.577, 0.901] | 0.500 | [0.313, 0.687] |
| `viewpoint` | 30 | 0.400 | 0.567 | [0.374, 0.745] | 0.567 | [0.374, 0.745] |
| `edges` | 17 | 0.824 | 0.824 | [0.566, 0.962] | 0.824 | [0.566, 0.962] |

**§ 14ac's constant reproduces exactly, one day and 30 positives later.** qwen
called `dither` "no dithering" 58 times in 60: 42/42 of the negatives and
**2/17 of the positives**, on a stratum built to be half positive. Claude got
17/17 and 40/42. McNemar over the pair is 15/2, p=0.002 - the one comparison
here that resolves. `outline` is the same shape wearing a distribution: qwen
answers "no outline" into a 19/30-outlined sample and scores 6/19 on the
outlined class, *below* the majority baseline; McNemar 11/3, p=0.057.

**Neither arm declines.** The human used `unclear` 8 times on `viewpoint` (five
of them sheets or turnarounds), once on `dither`, once on `edges`. Claude used
it twice in 137 answered cells, qwen zero times - the same behaviour § 14ab
found in Claude and § 14ac found in qwen, unchanged by a prompt that names the
escape hatch and a schema that lists it. **Claude's whole `viewpoint` deficit is
there: 1/8 on the human's `unclear` and 0/3 on `three-quarter`, against 11/12
on `flat / no projection`.** A second answerer that never says "I cannot tell"
cannot expand the key on the rows the key is hardest on.

**And the instrument already on the corpus beats both arms where they are
good.** Same 60 cards:

| instrument | on these cards | claude | qwen |
|---|---|---|---|
| `stats.dither >= 0.02` | 0.966 (recall 0.941, 1 false positive in 42) | 0.966 | 0.729 |
| `outline` probe (§ 14af, cov 0.60) | 19/21 = 0.905 [0.696, 0.988] on the 21 it answers | 23/30 | 15/30 |

AUC of the free `dither` score on the same rows is **0.938**. Read the
comparison as paired and not as a corpus rate - these cards come from a deck
that is itself stratified on the score - but paired is what the decision needs:
on `dither` a 0.145s/image arithmetic column matches a VLM read of the picture,
and on `outline` a logistic regression over stored vectors beats one.

**Claude's two `dither` misses are both false positives on texture**, and both
have a measured score of ~0.001: an opengameart nugget whose cluster shading was
read as stipple, and an lpc sprite whose speckled hair was read as a checker.
That is the § 14ab error with the sign flipped - the same boundary, missed in
the other direction - and it is exactly what `RULES` warns about ("ordinary
texture and noise are not dithering"). The human and the score agree against
the model on both.

**What this buys.** Not a labelling pass: at 0.950 on `dither` Claude is at
inter-annotator agreement (0.86, § 14ab) but has no throughput story, and the
column it would fill is already filled better and for free. The use that
survives is the **check**: 60 cards is one bulk read, it disagreed with the key
on 3 cells, and all three were the model's error rather than the key's -
which is itself the result, because a key that survives a blind second
annotator at 137/137 minus the model's own known failure mode is a key
worth building probes on. qwen is not that check on any attribute: at 2/17 on
the class it is being asked about, a disagreement carries no information.

Throughput, for the record: qwen ran 60 images in 17.8s = **202 img/min** at
`PARALLEL = 6`, so a corpus pass is 85.6h - unchanged from § 14ac and still
moot at this accuracy.

Repro (the qwen arm needs the card):

```bash
env PYTHONPATH=$PWD .venv/bin/python probes/blind.py
systemctl --user stop pad-pipeline.scope
env PYTHONPATH=$PWD .venv/bin/python probes/blind_qwen.py && ./run-all.sh
env PYTHONPATH=$PWD .venv/bin/python probes/blind_score.py
```

## 14az. The v3 `edges` key made the vectors work and killed the split that motivated it (2026-09-08)

The worklist served the 182 `edges@v2` re-asks and 176 came back, so the key is
**287 answers, 251 usable**: 105 `soft shading only`, 74 `hard pixels`, 72
`anti-aliased`, 36 `unclear`. Two things it settles run opposite ways.

**§ 14ar's split does not exist.** The v3 card was written so `iso` (blend runs
of 1-2 px, a boundary) would own `anti-aliased` and `ramp` (long runs, an
interior) would own `soft shading only`. Neither does, one-vs-rest over 251:

| class | `iso` | `ramp` | `stats.aa` (their union) |
|---|---|---|---|
| `anti-aliased` | 0.732 [0.664, 0.791] | 0.750 [0.685, 0.808] | **0.797 [0.737, 0.856]** |
| `soft shading only` | 0.514 [0.437, 0.587] | 0.615 [0.547, 0.683] | 0.562 [0.489, 0.633] |
| `hard pixels` | 0.256 [0.190, 0.325] | 0.120 [0.079, 0.165] | 0.135 [0.084, 0.190] |

`ramp` scores `anti-aliased` at least as well as `iso` does, and the union beats
both. Nothing scores the class the split was invented for: `soft shading only`
is 0.615 at best and `iso` is exactly chance on it. **The eye and the detector
are not on the same quantity after all** — a person calls a long tonal run
"shading" and a short one "anti-aliasing", and `iso`/`ramp` measure run length
and agree with neither. No `iso` or `ramp` column should be added
(`probes/edges_v3.py`).

**And the negative tail shipped under a name it no longer owns.** § 14ap's
`aa <= 0.0033 -> hard pixels` was 0.957 [0.781, 0.999] on the two-value key.
On the v3 key, same cut, same corpus:

| statement at `aa <= 0.0033` (n=42, cov 0.17) | precision |
|---|---|
| `hard pixels` | 0.786 [0.645, 0.888] |
| **not `anti-aliased`** | **0.976 [0.894, 0.997]** |

Eight of the nine misses are `soft shading only`. The tail was never evidence
about the interior — zero blend pixels proves no edge blend and says nothing
about a gradient — and under a two-value question those were the same sentence.
A threshold that ships as a class name inherits every later change to what the
name means; this one has to ship as `edges != anti-aliased` or be re-fitted.

**The vectors are not below chance any more; the old question was.** Entry 30
recorded `edges` as below chance on all four backbones. Three-class,
out-of-fold, grouped by variant family, over the same 251 rows:

| features | accuracy | McNemar vs majority |
|---|---|---|
| majority (`soft shading only`) | 0.418 | — |
| `iso`+`ramp`+`aa` | 0.586 [0.522, 0.647] | 97/55 p=0.001 |
| siglip2 | 0.657 [0.595, 0.716] | 95/35 p<0.001 |
| **siglip2, C picked on inner folds** (`facets._fit`) | **0.681 [0.620, 0.738]** | — |
| siglip2 + `image_tags` (90) | 0.713 [0.653, 0.768] | 104/30 p<0.001 |
| siglip2 + `iso`/`ramp`/`aa` | 0.665 [0.603, 0.723] | 97/35 p<0.001 |

Adding `iso`/`ramp`/`aa` to siglip2 is *below* siglip2 alone. The embedding was
never invariant to this: the v2 class was 61% a mixture of two phenomena
(§ 14ar), and a probe cannot fit a label that means two things. **Rewriting the
question was worth more than any model or feature tried on it** - the same
vectors, the same images, a different card.

**It still does not ship, and the tags are not the way in.** Precision at a
coverage on the corpus (`facets.probe edges --dry`, siglip2, 1,037,304 rows):

| cov | 0.20 | 0.25 | 0.30 | 0.40 | 0.50 | 0.60 | 1.00 |
|---|---|---|---|---|---|---|---|
| precision | 0.860 | 0.825 | 0.827 | **0.830** [0.742, 0.898] | 0.810 | 0.801 | 0.681 |

Flat from 0.20 to 0.60 - a plateau, not a peak, so no coverage is being missed -
and it sits *at* the 0.86 bar (§ 14ab) with the CI straddling it, where
`outline` shipped at 0.830 [0.702, 0.919]. What it answers is healthy, which is
the check `viewpoint` failed (§ 14ai): at cov 0.40 the corpus comes back
`soft shading only` 0.604, `hard pixels` 0.303, `anti-aliased` 0.094, three
live values rather than a constant.

The +0.03 from `image_tags` does not close that gap and could not be shipped if
it did. Split by whether the feature exists corpus-wide:

| features | accuracy | on how many images |
|---|---|---|
| `source` tags only (47) | 0.673 [0.611, 0.731] | 306,699 |
| attrs-derived only (43: `style`, `perspective`, `objects`…) | 0.510 [0.446, 0.573] | **5,062** |
| siglip2 + `source` only | 0.677 [0.616, 0.735] | — |

**Half the lift's features exist on 0.5% of the corpus**, because `image_tags`
is `source` plus qwen3-vl's `attrs` read of the same image, and every labelled
row has attrs by construction - the deck draws from families that have been
through it. Every accuracy in both tables overlaps every other; on the number
that decides shipping there is one candidate, siglip2, and it is 0.03 short.

**So the limit is the key again, exactly as § 14ae said for `outline`.** n=251
with a 12-point CI, and **77% of it is the re-asks**, drawn aa-high: the probe
scores 0.742 on those (majority 0.392) and 0.614 on the 57 § 14av rows
(majority 0.509). Neither half is unbiased - every row this deck writes is a
stratum row - but only one of them is enriched *on the axis being measured*,
and n=57 is not a number to ship on either way. What buys this column is fresh
§ 14av cards - not a model, a feature, or a second labeller (§ 14aw).
**Yardstick: precision at cov 0.40 with a CI whose lower bound clears 0.86.**
`probes/edges_v3.py` is the whole measurement and re-runs in three minutes.

**The next 400 are in `worklist.tsv`** (2026-09-08), taken from
`label_queue("attrs", "edges")` rather than from `stats.aa`, and the difference
is the point:

| | n | median `aa` | p75 | share `aa` > 0.1 | sources |
|---|---|---|---|---|---|
| the key so far | 287 | 0.3543 | 0.4051 | 0.54 | — |
| **the new deck** | 400 | 0.0163 | 0.0304 | **0.02** | 8 |
| corpus (3,072 hash sample) | 3,072 | 0.0141 | 0.0295 | 0.02 | — |

The old list was built aa-high to find the missing `anti-aliased` class and it
worked - 6 answers to 72. This one is drawn on the AXES deficit instead, so it
tracks the corpus on `aa` and spreads over `hf:opengameart` and `hf:lpc-4view`,
the two § 14au named as under-labelled. Expect a *slower* `anti-aliased` fill
rate than the last 182: that is the cost of a key whose precision at a coverage
means something about the corpus, and it is the number the column is short of.

## 14bm. The first group that clears § 14au's bar: LPC's `edges` answer is settled (2026-09-08)

§ 14au asked whether a group's few labels can stand in for the group and
answered "almost never": a clean sweep certifies far less than it reads, and 19
of the 20 sources cannot beat the corpus rate they would be replacing. The one
worked example there - `hf:lpc-4view` is 13 of 13 `no dithering` - was *worse*
than saying "no dithering" everywhere (lb 0.79 against a 0.94 base).

The same group on `edges` is the opposite case, and it is the first one in the
store. `probes/groupprop.py`, unchanged:

```
######## edges: 323 unbiased labels {hard pixels: 104, anti-aliased: 77,
                                     soft shading only: 142}  corpus rate 0.440
-- source: 14 groups with >= 5 labels, 1 differs at p < 0.01
   hf:lpc-4view    44/44 = 1.00 'soft shading o'  lb 0.93  p 0.0000  corpus 248798
```

**0.93 against 0.440** is the whole argument: the bar is not "the rule is true",
it is "the rule beats the majority answer on the same rows", and this clears it
by more than 2x. `dataset` names the same group and reads the same; the only
other sweeps that clear it are one opengameart author and the sheet that
contains them (`andi` / `sheet208404` / `g124415`, 39/39, lb 0.93) - which is
221 corpus images, so the certificate is real and the payoff is not.

**The sample is not the deck's aa-high tail.** The `edges` worklist was refilled
aa-high (§ 14az), so the 44 could have been the group's most anti-aliased rows -
which would make the sweep evidence *against* itself. They are not: the 44
labelled LPC rows sit at mean `stats.aa` **0.0321** against **0.0312** over all
248,798. A representative draw, and 44/44 on a tail-weighted one would have been
stronger still.

**What it buys.** 132 of the 410 cards in the `edges` deck were LPC, plus 145 of
the 587 worklist overrides - so a third of that labelling was re-confirming a
number already paid for. `facets.SETTLED` now removes the question: the deck's
answered-count threshold drops by the group's settled attributes (under a focus
that is `0 < 1 - 1`, which excludes the group outright), the card filters them
out of its shuffle, and `label_save` subtracts them from what "done" means -
without that last one a settled row can never enter `JUDGED` and the cached 400
hand back the same twelve images, which is that bug's fourth door.

**Nothing is written to `attributes`.** The propagated answer is a rule about a
group, not a human's look at an image, and the answer key is what every probe on
`edges` is scored against - 248,798 synthetic `soft shading only` rows would
make the next AUC a measurement of this paragraph. The rule lives in one dict
and the labels stay 323.

`hf:lpc-4view` keeps its place in the joint draw: it is settled on `edges` and
on nothing else, and dropping the source would spend three attributes to buy
one.

**Read against the corrected base rate.** The 0.440 above is the pooled rate on
the 323 answers this was measured on, and the next session moved it: at 528 the
pooled rate for `soft shading only` is 0.390 and the *source-weighted* corpus
rate is **0.549** (§ 14bn). The certificate is unaffected - lb 0.93 clears both -
but the honest comparison for any future group is the source-weighted number,
which is a much higher bar than the deck's own majority.

## 14bn. 241 more `edges` answers: the probe is reading provenance, and the corpus is soft (2026-09-08)

One labelling session took the key from 330 to **571 answers (528 decided)** -
the first sitting with `hf:lpc-4view` out of the deck (§ 14bm), so the draw
spent itself on r/PixelArt and opengameart instead. Four things fell out, and
the first one changes what entry 4 is for.

**The probe is a source lookup with extra steps.** `probes/edges_v3.py`, new
block at the bottom:

| | acc |
|---|---|
| majority class (`hard pixels`) | 0.392 |
| `images.source` alone, leave-one-out majority | **0.574** |
| siglip2 + tags, 5-fold grouped | 0.634 [0.592, 0.676] |

Six points over a column we already have. Split by source, the six points are
in the wrong place:

| source | corpus | n | probe | within-source majority |
|---|---|---|---|---|
| `reddit:PixelArt` | 253,139 | 241 | **0.440** | **0.568** |
| `hf:opengameart` | 412,710 | 140 | 0.907 | 0.564 |
| `hf:lpc-4view` | 248,798 | 44 | 1.000 | 1.000 |
| `freepixel` | 14,703 | 20 | 0.400 | 0.500 |

**Inside the one big source whose answer is not nearly a constant, the probe is
worse than saying `hard pixels`.** It wins on opengameart, and it is free on
LPC, which § 14bm settles with a lookup. The precision-at-coverage row entry 4
is scored on says the same thing once the slice is broken out: at cov 0.20 the
confident 105 are 54 opengameart and 21 r/PixelArt, against a key that is 27%
and 46% of those. **The yardstick was measuring deck composition**, which is
§ 14au's lesson for the third time and the first time it has hit a shipping
decision.

**So the bar moves.** Entry 4 asked for precision 0.86 (lower bound) at cov
0.40; the pooled read is now 0.844 [0.790, 0.888], and no number of labels
fixes a *point estimate* below the bar. The replacement is the within-source
one: beat 0.568 inside r/PixelArt, where 253,139 images and all of the real
variance are.

**The corpus is soft-shaded and the deck says it is not.** Pooled, the key
reads 0.392 `hard pixels` / 0.218 `anti-aliased` / 0.390 `soft shading only`.
Reweighting each source's own rate by its corpus share (99.8% of the corpus has
>= 5 labels now, so this is the § 14au correction with real coverage):

| | pooled | source-weighted |
|---|---|---|
| `hard pixels` | 0.392 | **0.228** |
| `anti-aliased` | 0.218 | **0.223** |
| `soft shading only` | 0.390 | **0.549** |

Any baseline quoted for `edges` corpus-wide is 0.549, not 0.392. A probe that
answers `soft shading only` everywhere beats the one we have (0.634) on the
corpus, and loses to it on the deck.

**"All of opengameart is soft shading only" is false, and the true version is
worth less.** 140 decided answers: 79 `soft shading only`, 53 `anti-aliased`,
8 `hard pixels`.

* as `soft shading only`: 0.564, lb 0.49 against a 0.390 corpus rate - does not
  settle anything.
* as **not `hard pixels`**: 132/140 = **0.943, lb 0.90** against 0.608. That one
  clears, and it is the claim the group actually supports.

The 53 `anti-aliased` are not a wandering boundary between sittings, which was
the first suspicion: they are a different population. The 09-08 early cards are
`andi`, `Amon` and `Carlos Alface` (median `stats.aa` 0.37-0.41, `ramp` 0.34)
and split 52/52 soft/anti-aliased; the evening cards are LPC-derived sheets by
other authors (median `aa` **0.0121**, `ramp` 0.0010) and went 27 of 34 soft. A
30x gap in the instrument between two batches of one source is a mixture, not
drift - and `groupprop` finds the seams: `andi` 39/39, `Amon` 28/28 and
`Carlos Alface` 19/19 never `hard pixels`, over 730 images between them.

**The next settled group is `pixelgpt`**: 9 of 9 `hard pixels`, lb 0.72 against
0.392, over 19,964 images. It clears already; ~20 more cards would take it to
29/29 and lb 0.90, which is what `hf:lpc-4view` has. `pixel_scale = x5` is
11/11 (13,135 images) and is probably the same fact - a nearest-neighbour
upscale cannot have in-between tones.
