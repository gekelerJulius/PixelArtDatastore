# § 14hj. The taste ordering is not decomposable, and the single number is not ambiguous (2026-10-09)

TODO entry 69. Two questions: what the deployed taste head learned, and
whether the single 1-5 score is ambiguous enough to be worth splitting into two
or three sub-scores, which triples the cost of a card.

**The premise is broken at corpus scale.** `attrs` has written facts on
**1,991** images (19,910 `image_facts` rows, source `attrs`), and **1 of the
7,255 labelled pref cards carries any facet [0.00000, 0.00077]**. The
decomposition therefore runs on the 1,990 faceted images that are *not*
labelled, so every score below is out-of-sample.

Share of the head's score variance a facet explains, raw and with drawn size
regressed out (the head rises 0.256 points per log-px of drawn size; median
24px):

| facet | raw R2 | size-adjusted R2 | spread |
|---|---|---|---|
| `characters` (subject present) | 0.109 [0.109, 0.171] | **0.058 [0.058, 0.110]** | 0.469 [0.413, 0.525] |
| `perspective` | 0.061 [0.061, 0.104] | **0.038 [0.038, 0.082]** | 0.924 [0.780, 1.070] |
| `style` | 0.056 [0.056, 0.116] | **0.024 [0.024, 0.072]** | 0.663 [0.551, 0.863] |
| `items` | 0.044 [0.044, 0.091] | 0.013 [0.013, 0.046] | 0.350 [0.285, 0.414] |
| `mood` | 0.030 [0.030, 0.129] | 0.014 [0.014, 0.107] | 0.300 [0.210, 0.441] |

The ordering's direction is readable in the means: three-quarter view 2.684
[2.548, 2.827] against flat/no perspective 1.760 [1.722, 1.800]; an 8-bit RPG
sprite 2.547 [2.403, 2.694] against a pixel art icon 1.884 [1.784, 1.989]; a
non-empty `characters` 2.355 [2.308, 2.404] against an empty one 1.887
[1.860, 1.913].

**At least 89% of the ordering is not attributable to any `attrs` facet** — the
best facet explains 5.8% [5.8%, 11.0%] of the size-adjusted variance. Two
facets are size proxies, not content: `scenery`'s raw 0.059 [0.059, 0.128]
collapses to 0.000 [0.000, 0.009] once size is removed (its non-empty rows
median 640px against 24px for empty), and `time_of_day`'s raw upper 0.080
collapses to 0.014. `medium`, `setting` and `objects` are constants on this
population: 1,967 of 1,990 rows are `digital painting` (the § 12d failure),
1,892 are "no setting - isolated subject", and `objects` is non-empty on every
row.

**The self-agreement test** (entry 68's, against its 0.5 yardstick): 236 pref
keys answered twice, **130 pairs of real judgements** — 106 pairs across a bulk
verdict excluded, because `bulk:sdgundam` wrote 112,735 scores unseen. Mean
|second − first| **0.131 [0.069, 0.200]**, which is 26.2% of the yardstick and
3.3% of the 1-5 range. Exact agreement **116/130 [0.826, 0.940]**; moves ≥1
14/130 [0.060, 0.174], ≥2 3/130 [0.005, 0.066]; 12 lower, 2 higher. The upper
bound is 40% of the yardstick, so **the single number is not measurably
ambiguous** and the sub-score deck is not booked. On the labelled cards the
head's residual against the human score is |head − human| 0.472 [0.463, 0.481]
= 11.8% of the range (human sd 1.436, head sd 1.277).

**The caveat that keeps this open.** All 130 pairs are `readgate` cards (v4
gate retirements scored 1-5); **0 of the 2,441 uniform pref cards has been
answered twice.** `browse_label.MIX` already arms the 5% mixer for pref, so the
uniform re-asks are an unanswered deck, not a missing mechanism.

Script: `probes/pref_decompose.py` (~82s CPU, read-only, prints progress by
phase).
