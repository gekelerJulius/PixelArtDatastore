# § 14cn. The drawing, not the canvas: one derived feature is worth 2.15x the fire set at equal precision (2026-09-12)


The person, after eight rounds: "image size as well as contrast or anti
aliasing or blur might be features... i often see myself rejecting small and/or
blurred not clearly distinguishable objects."

Two thirds of that was already in the fit. **`area` was v8's strongest
non-cosine feature at -1.526**, so "I reject small things" was not a suggestion
but a description of what the model had already learned; **`contrast` was an
axis too, at +0.015** - marginally dead, and plausibly absorbed by `entropy`
(-0.768), `colorfulness` (-0.722) and `luma_range` (-0.491), which are not.

But `area` is the size of the **canvas**, and what the person means by a small
object is usually a small sprite on a big transparent sheet. That is
`alpha_ratio`, which sat at +0.086 - and a near-dead coefficient is what a
*wrong transform* looks like as much as absent information. `area` is
log-scaled and `alpha_ratio` is linear, so a linear model over the two cannot
represent their product: 0.99 -> 0.999 alpha is ten times less sprite and 0.009
of what the fit sees. `opaque_area = log10(max(width*height*(1-alpha_ratio), 1))`
is outside the span of the other twenty-one features.

Measured on the 1,485 answered cards, 20x 5-fold, paired on the fold seed
(`probes/suspects_features.py`; no pixel pass - the cards already snapshot
`area`, `alpha_ratio` and `n_colors` as raw values):

| features | held-out AUC | dAUC vs v8 | fires on unanswered, at the cut where held-out precision holds 0.99 |
|---|---|---|---|
| v8 (21) | 0.9414 +-0.0028 | - | 17,979 |
| + `opaque_area` | 0.9553 +-0.0033 | **+0.0139 [+0.0102, +0.0174]** | **38,642** |
| + `opaque_area` + `colors_per_px` | 0.9565 +-0.0032 | +0.0152 [+0.0114, +0.0187] | 40,392 |

**AUC is the wrong yardstick here and nearly hid the result.** The cards are 85%
reject and drawn from the top of the model's own fire set, so they saturate: the
recall-at-fixed-precision *on the cards* moved +0.001, which reads as nothing. The
number that matters is corpus reach - at the same held-out cut, the feature
more than doubles the images the rule fires on, 17,979 -> 38,642.

`colors_per_px = log(n_colors) - opaque_area`, the anti-aliasing proxy (many
colours for the size of the subject), buys 1,750 more images but costs 0.030
recall and muddies the reason, so it was not taken. One feature, not two.

Refitted on all 1,485 cards, **`opaque_area` lands at -3.028** - twice the
weight of anything else, displacing `area` entirely - and `alpha_ratio` moves to
-1.077, which is the pair spanning what neither could express alone. Held-out
AUC 0.9414 -> 0.9579.

**Two caveats that the number does not carry.** The 0.99 cut is calibrated on
cards drawn from the top of v8's own fire set, so it is *not* a corpus
precision: it is a fair comparison between two models under identical bias, and
the enlarged set's true precision is unmeasured until a cohort certifies it. And
**a 22-feature model is a different rule, which starts certification over** -
v6's two passes (149/150 then 126/127 fresh, lb 0.957) do not transfer to it.

Blur and anti-aliasing proper remain unmeasured, and are now behind a harder
gate: they would cost a 1.2M-image pass, and must beat `n_colors` (+0.723),
`edge_density` and `pixel_scale` *incrementally*, since all three already proxy
them.
