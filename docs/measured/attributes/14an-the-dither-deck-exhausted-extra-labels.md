# § 14an. The dither deck is exhausted, and the extra labels moved the estimate down (2026-09-07)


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
