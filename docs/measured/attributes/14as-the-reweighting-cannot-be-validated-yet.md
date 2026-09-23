# § 14as. The reweighting cannot be validated yet, because the two strata do not overlap (2026-09-07)


The plan in § 14aq was to check the bin-reweighted stratum estimate against the
254 unbiased § 2c answers before trusting it. Over the 414 `dither` labels with
`dither > 0` (199 unbiased, 19 positive; 215 stratum, 187 positive):

| estimate | corpus prevalence | bins covering |
|---|---|---|
| direct, unbiased 199 | 0.0955 [0.0553, 0.1357] | - |
| reweighted, stratum only | 0.9633 [0.9503, 0.9751] | **0.001 of corpus** |
| reweighted, all labels | 0.0784 [0.0460, 0.1149] | 0.997 |

The last two rows are not a validation, they are the finding. **The top-first
stratum lives entirely in bins 13-15 and those bins are 0.1% of the corpus**:
215 cards bought information about 924 rows. Its reweighted "prevalence" of 0.96
is the correct answer to a question about a thousandth of the store, and the
"all labels" row agrees with the unbiased draw only because the stratum
contributes 0.001 of the weight - it is the unbiased estimate with a rounding
error added, and proves nothing.

The within-bin bias check therefore **cannot be run**: there is no bin holding a
usable sample from both decks. Only bin 13 has any overlap at all, 1 unbiased
row against 43 stratum rows.

What the unbiased 199 do give, on their own, is a calibration curve over 99.6%
of corpus weight - which is more than the pooled AUC ever said:

| bin | 0.0001-.0018 | .0018-.0032 | .0032-.0056 | .0056-.010 | .010-.018 | .018-.032 | .032-.056 | .056-.10 |
|---|---|---|---|---|---|---|---|---|
| positive rate | 0.00-0.07 (n=68) | 0.06 (31) | 0.05 (20) | 0.11 (28) | 0.05 (22) | 0.20 (15) | 0.60 (5) | 0.33 (6) |

Monotone from bin 8 up and flat below it, on 3-31 rows a bin. That is the shape
a threshold is chosen from, and the reason it is not yet usable is n, not bias.

**So the order changes: label before adding the column.** The balanced deck
serves bins 0-13, which is exactly where the unbiased rows are, so ~400 cards
gives every bin from 4 to 12 both a balanced and an unbiased sample and the
overlap check becomes answerable. Nothing else unblocks it.

The provenance column is still needed, and § 14aq sharpened why: the top-first
stratum was identifiable *by score alone*, because bins 13-15 had no other deck
that could reach them. From now `q=attrs` (the § 2c draw) and `q=dither` (the
balanced draw) both produce `dither` answers in every bin, so `a.at < CUT` can
no longer separate them and no constant can. One `TEXT` column on `attributes`,
written by `browse.label_save()` from the card's mode.
