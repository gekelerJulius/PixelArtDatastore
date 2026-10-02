## 67. Refit the taste model on the larger deck, and score it per class

* **Status quo** - `/label?q=pref` writes one discrete score per image to
  `attributes` (`attr='pref'`, value `1`-`5` or `notpix`); a `1` retires the
  image through `retire_family` and the label survives, because nothing
  cascades out of `attributes` (ingest.retire). § 14fu fitted the first head on
  **1,033** cards: MAE **0.576 ± 0.021** held out by family against 0.846 for
  the constant 2, flat by 400 cards, with an `a + b/√n` asymptote of 0.54. The
  deck is now **1,619** scored (1:560 2:463 3:379 4:174 5:43), +57%, and
  **217** of them are a 4 or a 5 against 115 - which is the one thing § 14fu
  said its numbers could not speak to. Nothing reads the column yet: no
  training set is filtered by it and no model predicts it in the pipeline.
* **Improvement** - refit `probes/pref_curve.py`'s ridge on the full deck and
  score it three ways, because MAE alone cannot see the top of the scale: a
  regressor that never predicts above 3 loses ~0.04 MAE and is useless for the
  anneal set.
  - **MAE**, held out by variant family, against the 0.846 constant and § 14fu's
    0.576 at n=825 - the margin over the constant is the number, not the MAE.
  - **per-class F1** on the rounded prediction, 1 through 5. The 4 and 5 rows
    are the ones that decide whether the head can pick an anneal set at all.
  - **macro F1**, so the 43 fives weigh the same as the 560 ones.
  Yardstick: macro F1 above the stratified-random baseline by its own fold
  spread, and per-class F1 on 4∪5 high enough that the top decile beats the
  corpus 4/5 base rate (13.4% of scored cards) by its lower bound. If macro F1
  is at chance while MAE looks fine, the head is a constant with noise and the
  scale collapses to three levels (entry 68's test, from the other side).
* **Code ready** - partial. `probes/pref_curve.py` loads the labels, builds
  the features (SigLIP2 + medium v4 prompt cosines) and does the family folds;
  what it does not do is round, confuse or report F1, and it caps `n` at 825.
  `suspects.fit` is the template if a tree is wanted for the classes.
* **Time** - ~2h, no card: the vectors are stored and ridge fits in a second.
* **Done** 2026-09-22, `docs/measured/bookkeeping.md § 14ek`. MAE **0.604 ±
  0.017** on 1,618 cards against 0.875 for the constant - the same 0.27 margin
  as § 14fu. Macro F1 **0.348** against 0.200 for chance, but per class the
  yardstick **fails where it was aimed**: F1 0.143 on the 4s, **0.000** on the
  5s, because the regressor never predicts a 5 for any card. The top-decile
  clause passes instead - 50.3% 4-or-5 against a 13.4% base rate, 3.8x - so the
  head is an ordering, not a classifier, and a reader takes a quantile.
