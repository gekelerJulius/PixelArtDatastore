# § 14cl. No single signal reaches the reject bar; a logistic ranks better than any one axis, held out (2026-09-11)


TODO entry 43's pilot: 138 `reject_suspect` cards, every one answered, 65
rejected. Figures are reject share [exact 95%] per pilot stratum, so they are
depth-band reads of the deck and not a rule's precision:

| stratum | rejected | [exact 95%] |
|---|---|---|
| cos to nearest frozen reject, top 30,000 | 21/23 | [0.720, 0.989] |
| `dom_share` high | 10/12 | [0.516, 0.979] |
| `luma_range` low | 7/9 | |
| `brightness` low / high | 4/6, 3/9 | |
| `emb_iso`, `cast_rg` high, `aspect` high | 1/6 each | |
| `n_colors` high | 0/6 | [0.000, 0.459] |
| random over the corpus | 3/20 | [0.032, 0.379] |

**Cosine alone is dead, and the pilot would not have said so.** The
`/label?q=rejectlike` answers (entry 35's deck, 523 answered, never overlapping
this one) sit where the pilot's cos band is thinnest, and read by the cosine
that deck was ranked on:

| cos >= | answered | reject share | [exact 95%] |
|---|---|---|---|
| 0.99 | 481 | 0.715 | [0.673, 0.755] |
| 0.995 | 250 | 0.836 | [0.784, 0.880] |
| 0.998 | 168 | 0.905 | [0.850, 0.945] |
| 0.9995 | 143 | 0.937 | [0.884, 0.971] |

The ranking's cosine is the frozen references' within 0.0001 at p10/p50/p90 on
its 127 surviving keeps, so the bands transfer. Even the near-identical top
misses the bar: 0.937's upper end is 0.971, and a certify cohort needs its
lower end at 0.95.

**Single colour is not junk by itself.** Raw `dom_share` = 1.0 is 14/17
[0.566, 0.962]; all three keeps are 832x1344 OpenGameArt butterfly sheets drawn
in one colour on transparency (`foremansfairywings`), and 1,423 of the 1,676
such images in `stats` are OpenGameArt.

**Held out, a logistic over 21 z-scores plus cosine beats the best single
axis**, both fitted inside each training fold, 50 x 5-fold out-of-fold
(`probes/suspects_fit.py`): AUC 0.870 [p5 0.847, p95 0.888] against 0.828, a
gain of +0.042 [+0.019, +0.060]; precision over the top 30 of the deck 0.924
[0.867, 0.967] against 0.900. The best axis was cosine in all 250 folds. The
largest standardised coefficients are cos +1.89, `area` -1.58, `dom_share`
+1.19, `n_colors` +1.18, `entropy` -0.92, `emb_iso` +0.83. A logistic cannot
be trained on the rejectlike deck as well: its rejects were retired with their
`stats` rows and its keeps were not, so "has features" would predict "kept".

**Fire sets, before any certify cohort is spent** (`--corpus`, 1,413,957 images
in the rule population). The logistic is refitted on all 138 cards; "rl keeps"
counts the rejectlike deck's 127 surviving keeps it fires on, which is a floor
on false positives and not a precision; the deck column uses the out-of-fold
mean score, so no card is scored by a fit that saw it:

| rule | fires | rl keeps | deck cards above, rejected |
|---|---|---|---|
| logistic >= 0.5 | 565,489 | 73 | 71, 55 |
| logistic >= 0.8 | 112,052 | 26 | 34, 32 |
| logistic >= 0.9 | 38,135 | 9 | 18, 18 |
| logistic >= 0.95 | 14,536 | 8 | 14, 14 |
| logistic >= 0.99 | 312 | 2 | 2, 2 |

18/18 is [0.815, 1.000] and lives on tail strata, so it says the threshold is
worth a certify cohort, not that it passes one. Raw `dom_share` = 1 fires on
1,673 in the same population, one of them a known keep.
