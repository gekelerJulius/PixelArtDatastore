# § 14ap. The `edges` deck ran, and it bought the positive tail and a definition problem (2026-09-07)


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
