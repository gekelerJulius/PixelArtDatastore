# § 14au. A group's labels certify almost nothing; its instrument certifies a lot (2026-09-07)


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
