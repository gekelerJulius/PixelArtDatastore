## 14el. Inverse-frequency weighting buys the 5s back, at ridge's expense elsewhere

`probes/pref_curve.py` (`classes(..., weighted=True)`), same 5-fold
`GroupKFold` by variant family as § 14ek, now on 1,632 scored cards (the deck
grew by 14 since). `sample_weight = 1 / class_count` fits each of the five
classes as if it had the same number of rows - a plain answer to § 14ek's
close: *"If the classes themselves are wanted, the fit has to be one -
ordinal or class-weighted."*

**Ridge moves exactly where it was asked to.** Rounded-prediction F1:

| class | n | unweighted F1 | weighted F1 | chance |
|---|---|---|---|---|
| 1 | 565 | 0.653 | 0.529 | 0.346 |
| 2 | 467 | 0.469 | 0.381 | 0.286 |
| 3 | 381 | 0.473 | 0.462 | 0.233 |
| 4 | 175 | 0.143 | **0.321** | 0.107 |
| 5 | 44 | **0.000** | **0.305** | 0.027 |

Macro F1 0.348 -> **0.400**. The head goes from never calling a 5 to calling
9 of 44 correctly, and 56 of 175 fours - at the cost of class 1's F1 dropping
0.653 -> 0.529 (213 of 565 ones now called a 2) and MAE rising 0.604 -> **0.700**.
That MAE number is not a regression in the sense § 14ek warned about - it is
the same loss spent on a different place, which is the whole point of
weighting it. The top decile holds: **51.5%** 4-or-5 against the 13.4% base,
essentially unchanged from § 14ek's 50.3%.

**LightGBM does not respond the same way.** Weighted macro F1 0.370 (barely
above § 14ek's 0.362 unweighted), class 5 F1 **0.043** (1 of 44 correct) and
MAE 0.616. `min_child_samples=10` likely still starves a 44-row class even
reweighted - a leaf needs 10 rows to split on, and inverse-frequency weight
raises their *loss contribution* per row, not their count, so a split that
needs ten physical 5s to justify itself never gets there. Not chased further;
ridge already answers the question this probe asked.

**Reading**: weighted ridge is the model to deploy if the consumer's job is
"don't miss the 4s and 5s" (an anneal-set picker), unweighted ridge if it is
"MAE against the true score" (nothing needs that here). Both still rank the
same either way, so the top-decile quantile reading from § 14ek stands
regardless of which one is deployed.

`probes/pref_curve.py` (`classes(..., weighted=True)`), 2026-09-22, CPU, ~6 minutes.
