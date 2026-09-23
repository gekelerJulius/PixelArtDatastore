# § 14cz. v27 answered: the big tier holds its first look, v26 certifies, and the fresh row had a leak (2026-09-13)


v27's 460 cards and 40 re-asks, read by `suspects.tally` / `again_tally`
(exact two-sided 95% intervals):

| stratum | rejected | interval |
|---|---|---|
| `v27:top` (s >= 0.9966, 62,170 fires) | 110/110 | [0.967, 1.00] |
| `v27:rejectedge` | 90/90 | [0.960, 1.00] |
| `v27:random` | 26/60 | [0.31, 0.57] |
| `v27:trainedge` (nearest s = 0.098) | 8/90 | [0.04, 0.17] |
| `v27:train` (s <= 0.098) | 2/110 | [0.002, 0.064] |
| `v26:train` + `v27:train` pooled | 4/220 | [0.005, 0.046] |
| `again:keep`, this deck's 40 | 12/40 | [0.17, 0.47]; 0 of 80 went reject -> keep |

Twelve times the tier held its first look as cleanly as v26's 4,999. The train
tier is 1.8% bad for the second round running; pooled, its upper bound is 4.6%.
A tier that truly reads 1.8% cannot be bounded under 2% at deck scale - 5,000
cards still give 2.2% - so the yardstick that `:train` can actually reach is
"under 3%" (about 1,000 cards, 2.8%), or a cut moved lower.

**The fresh row counted answers that trained the rule.** `_training` reads
every answered `certify:` card, but `tally` only excluded a cohort card from
`fresh` when it also held a deck card. An answer from an older cohort, given
before the round froze, trained the round and then counted as its independent
second look: 6 of `certify:v26 fresh`'s 86, all rejects, and 4 of the first 5
of `certify:v27 fresh`. `tally` now also leaves out any answer older than the
round's `at` (`tests/test_label.py::test_a_round_cohorts_fresh_row_leaves_out_answers_given_before_it_froze`).
Corrected, `certify:v26 fresh` is 80/80, lb 0.955 against 0.958, and earlier
rounds' rows shrink too (v14 110 -> 96, v17 121 -> 97) without any falling
under 0.95 that was not under it already.

**v26 is certified** on both looks (110/110 lb 0.967, 80/80 lb 0.955).
`pad suspects --retire v26` would retire 2,768 images (516 excluded as judged,
0 ingested after the freeze), and waits on the owner's `--apply`.

**The loop ran unattended this time.** After the deck emptied the label page
started the round itself: `certify:v27` drew 110 of 64,652 fires, 18 answered
cards had no vector and dropped, and **v28** fitted on 12,437 cards (9,940
rejected), AUC 0.983, train cut s <= 0.077 - but no reject cut: too few uniform
cards sit above a 99% line, so it fell back to the top 5,000 (s >= 0.9993,
4,833 fires). The cut is re-placed every fit from the same few uniform cards,
so the reject tier swings between 5k and 62k round to round; `v27:top` and
`certify:v27 fresh` are what decide whether the wide one is kept.
