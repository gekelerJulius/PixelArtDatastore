## 14ek. The taste head never predicts a 5, and is still 3.8x on the top decile

`probes/pref_curve.py`, refit on the deck as it stands (**1,618** scored cards,
1:560 2:463 3:378 4:174 5:43), 5-fold `GroupKFold` by variant family, ridge
over SigLIP2 + medium v4 prompt cosines (1,280 features) and LightGBM beside
it. § 14fu measured the same thing on 1,033 cards and MAE only.

**MAE barely moved and the baseline moved with it.** 0.614 at n=825 and
**0.604 ± 0.017** on all 1,618, against **0.875** for the constant median and
0.923 for the mean. LightGBM 0.599 ± 0.020 - still no better than ridge. The
numbers are all slightly worse than § 14fu's 0.576/0.846 because the deck is
harder now, not because the model is: the 4s went 98 -> 174 and the constant's
own error rose 0.846 -> 0.875, so the margin over it is 0.27 in both
measurements. Folding rejects in as a 1 is still nothing: 0.602 with 968 extra,
0.604 with 3,831, against 0.604 - the ±0.02 bound of § 14fu, now at 4x the
rejects.

**Per class is where the head fails, exactly as entry 67 predicted.** Rounded
prediction, macro F1 **0.348** for ridge and 0.362 for LightGBM against 0.200
for a stratified guess - above chance, but every point of it comes from the
bottom of the scale:

| class | n | predicted | F1 | chance |
|---|---|---|---|---|
| 1 | 560 | 343 | 0.653 | 0.346 |
| 2 | 463 | 683 | 0.469 | 0.286 |
| 3 | 378 | 543 | 0.473 | 0.234 |
| 4 | 174 | 49 | **0.143** | 0.108 |
| 5 | 43 | **0** | **0.000** | 0.027 |

It never predicts a 5, for any of the 1,618 cards, and it spends 49 of its 174
fours. 128 of the 174 true 4s and 23 of the 43 true 5s are called a 3. That is
the failure MAE cannot see and why the entry asked for these: a head that
refuses the top of the scale loses ~0.04 MAE and would pick an anneal set of
nothing.

**The ranking survives what the rounding kills.** The top decile of the raw
prediction is **50.3%** 4-or-5 (LightGBM 49.7%) against a **13.4%** base rate -
**3.8x**, 81 of 161 cards. So the head is usable as an ordering and not as a
classifier, and anything reading it should take a quantile, never `round(p) >= 4`.

Rounding is what discards it: squared loss on a 43-card class puts the
prediction in the mean's neighbourhood, and no cutoff on a conditional mean can
mint a class that is 2.7% of the deck. If the classes themselves are wanted, the
fit has to be one - ordinal or class-weighted - not a regressor with `rint` on
the end. More cards at the top would help the same way they helped the 4s, but
the curve's shape says it is cards in the 4/5 cohort specifically, not cards.

`probes/pref_curve.py` (`classes()`), 2026-09-22, CPU, ~6 minutes.
