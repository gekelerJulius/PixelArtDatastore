## 14fu. A taste model reaches MAE 0.576, and the curve is flat by 400 cards

*Was issued as § 14ei, an id the tag-verification log had already used; renumbered 2026-10-02.*

The owner's bar for a model that predicts their 1-5 preference score is "mean
error at most ±1". **A constant already clears it**: the scores are
1:416 2:289 3:213 4:98 5:17, so predicting the median 2 is MAE **0.846** and
predicting the mean 2.06 is 0.867. The bar to quote is therefore the margin
over 0.846, not 1.0.

Ridge (`RidgeCV`, 12 alphas) over SigLIP2 vectors plus medium v4's frozen
prompt cosines, 1,280 features, five folds grouped by variant family so a
recolour never sits across the split (`probes/pref_curve.py`, 2026-09-22,
1,109 scored cards):

| train n | MAE |
|---|---|
| 100 | 0.638 ± 0.050 |
| 200 | 0.609 ± 0.038 |
| 400 | 0.599 ± 0.024 |
| 600 | 0.587 ± 0.025 |
| 825 | **0.576 ± 0.021** |

**The curve is flat.** Fitting `a + b/√n` to its ends gives an asymptote of
**0.54**: everything from here to infinite cards is worth 0.04 MAE, and
doubling to ~2,000 cards buys about **0.01**. Seven times the labels buys
0.062, and the first hundred already buys 0.21 of the 0.27 available. LightGBM
on the same 825 is 0.579 ± 0.030 - no better than the linear probe, which is
what 1,033 rows against 1,280 features predicts.

**A person's reject is not a useful extra score-1 row.** One direction of the
equivalence is already structural: `browse_label.pref_save('1')` retires
through `reject_image`, so a 1 lands in `rejects` under `manual_review` exactly
as a grid reject does, and any head fit on retired rows already sees it. Read
the other way - `manual_review` rejects folded in as 1.0, scored on the
hand-scored cards only so the easy 1s inform the fit and cannot flatter the
test fold - it changes nothing: **0.573 ± 0.021 with 968 of them and 0.580 ±
0.030 with 3,832**, against 0.576 without. The difference is inside ±0.02,
which is a third of what the whole 100→825 curve is worth, so this is bounded
as "no effect worth labelling for", not merely unmeasured.

What that means for the deck: more 1-5 cards are close to worthless for the
regressor, and the one thing the curve *cannot* speak to is the top of the
scale - there are **17 fives and 98 fours** in 1,033 cards, so every number
here is dominated by the 1-2-3 mass the corpus is made of. A cohort drawn
where the current model predicts ≥4 is the measurement that would move it.
