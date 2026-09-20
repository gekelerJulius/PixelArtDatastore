# § 14ab. The attribute key, blind-scored: what a model has to beat, and what it does not (2026-09-06)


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
