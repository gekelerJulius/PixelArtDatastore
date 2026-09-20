# § 14al. The fixed dither deck priced its own detector, and anti-aliasing has a deterministic footprint (2026-09-07)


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
