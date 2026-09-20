# § 14cv. The model search on 11,444 cards: tuned LightGBM goes into the round loop, and a LoRA fine-tune of the tower loses (2026-09-13)


Every answered suspects card at the time (11,444 with a vector, 970 of them
uniform, 44.1% reject), after a 600-card session. Requirements agreed with the
owner beforehand: the train tier's number (good kept with the kept set <= 2%
bad), a fine-tune allowed, the winner must replay in `pad suspects --round`, and
a fresh 600-card test deck (`suspects.HOLDOUT`, `/label?q=holdout`) that no
candidate sees and that only the frozen winner is scored on, once.

**Protocol changes over 14cu** (`probes/suspects_search.py`). Three fold seeds,
because one 5-fold split moves kept@2% by tens of points on its own. And every
biased card at cosine >= 0.97 to a test card leaves that fold's training side -
289-430 a fold, mostly pack siblings - so these numbers are conservative against
14cu's (hgb 0.958 there, 0.955 here, same head). LightGBM tuned by Optuna, 60
trials on log loss over a *separate* fold seed, including the uniform cards'
weight in the fit.

| head | AUC | log loss | good kept at 2% bad | at 5% | AUC vs hgb, paired 95% |
|---|---|---|---|---|---|
| logistic (v1..v23) | 0.936 | 0.460 | 58.4% | 84.1% | |
| HistGradientBoosting (14cu) | 0.955 | 0.309 | 70.6% | 86.3% | |
| LightGBM, defaults | 0.960 | 0.363 | 72.7% | 88.6% | +0.004 [+0.001, +0.008] |
| **LightGBM, tuned** (233 trees, 8 leaves, uniform x3) | 0.958 | **0.279** | 70.4% | 88.3% | +0.003 [-0.001, +0.007] |
| MLP | 0.945 | 0.501 | 66.5% | 85.4% | -0.011 [-0.018, -0.004] |
| rank blend, tuned + MLP | 0.955 | | 65.1% | 86.2% | |

The boosted heads tie on ranking - the default's +0.004 is a thirtieth of the
distance from the logistic - and tuned wins calibration by 0.08 log loss, which
the round loop reads directly (`:uncertain` is |s - 0.5|, `:rejectable` s >= 0.5).
It is the head from v24 on: `suspects.LGBM`, frozen as LightGBM's text model in
the round JSON, v1..v23 still on the linear path (`tests/test_suspects_lgbm.py`).
Its corpus pass is 14,169 rows/s against v23's 14,189 on the same 100,000 rows
(`probes/suspects_lgbm_rate.py`, cores 8-19) - the vector fetch is the cost, not
the head - so 1.6 min over 1,331,300 rows; fit 24s; no ties among the top 375.

**The fine-tune is ruled out on its kill-gate** (`probes/suspects_finetune.py`,
`probes/suspects_finetune_gate.py`). LoRA r=16 on SigLIP2 so400m's vision
q/k/v/out/fc1/fc2 over the cleaned card files, linear head, bf16, batch 32,
4 epochs picked on a 10% slice of the training cards: 8.8 img/s at 100% / 195W /
7.3 GB, 77 min for one fold, so 6.5h booked for five. Fold 0 of seed 0 (194
uniform test cards) first:

| fold 0 | AUC | log loss |
|---|---|---|
| tuned LightGBM, stored SigLIP2 vector | 0.953 | 0.295 |
| tuned LightGBM, fine-tuned vector | 0.941 | 0.362 |
| the fine-tuned tower's own head | 0.947 | 0.309 |

Paired, fine-tuned against stored: AUC -0.012 [-0.027, +0.002]. The upper bound
is a fifth of the +0.011 entry 49 required to be visible at all, so the other
four folds were cancelled. The likely mechanism is in the log: training loss
reached 0.01 while inner-validation loss stopped improving after epoch 1
(0.1670, 0.1498, 0.1594, 0.1524) - 10k cards memorised by a 400M-parameter tower
- and the boosted head is then refit on vectors of the very cards the tower
memorised, which read cleaner than any test card's. A fine-tune that would
answer this properly needs vectors for the head's training side produced
out-of-fold as well, which is five fine-tunes per fold; not booked at this label
count.
