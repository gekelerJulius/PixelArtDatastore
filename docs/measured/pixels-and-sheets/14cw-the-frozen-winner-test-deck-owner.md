# § 14cw. The frozen winner on the test deck, and the owner against their own earlier answers (2026-09-13)


Both decks answered in one sitting: the 200 `again` cards in 3.1 min, then the
600 test cards in 8.5 min. The winner of § 14cv was frozen
(`probes/suspects_holdout.py --freeze`, 11,444 cards) before any test card had
an answer, and scored once (`--score`):

| test deck, 600 uniform cards, 57.3% reject | |
|---|---|
| AUC | 0.994 |
| log loss | 0.149 |
| good kept with the kept set <= 2% bad | 90.2% of 256 [80.2%, 95.3%] |
| at <= 5% bad | 94.5% [90.3%, 97.7%] |
| kept set at the model's own p < 0.5 | 285 cards, 11.2% bad [7.8%, 15.5%] |

**This is above what the search predicted**: its 70.4% at 2% sits under this
interval, and AUC 0.994 against 0.958. Training cards seen twice are not the
cause - the deck was dealt minus answered images but not minus their
near-copies, and without the 171 cards at cos >= 0.97 to a training card it is
still AUC 0.993 on 429 (42.9% reject).

**The self-agreement deck (entry 47, `suspects.again_tally`) says the labels
moved, one way:**

| again | agreed | 95% exact | kept, then rejected | rejected, then kept |
|---|---|---|---|---|
| uniform | 87 / 100 | [78.8%, 92.9%] | 11 | 2 |
| uncertain (out-of-fold 0.4-0.6) | 79 / 100 | [69.7%, 86.5%] | 19 | 2 |
| all | 166 / 200 | [77.1%, 87.9%] | 30 | 4 |

On the same 100 uniform cards the reject share went 50% -> 59%; the flips are
30 to 4 towards reject (sign test p = 6e-6; uniform alone 11 to 2, p = 0.022).
So the disagreement is mostly a stricter standard, not noise. That is the
likeliest reading of the gap above: the search's 970 uniform test cards carry
answers from every session, including the more lenient ones, while the test
deck was answered entirely under today's standard. It is an inference, not a
measurement - nothing here separates it from the deck simply being easier.

Two consequences. The model agrees with today's answers at p < 0.5 on 565 of
600 (94.2%) - more than the owner does with their own earlier answers on
uniform cards - and 32 of its 35 misses are *kept* rejects, the direction the
older lenient labels pull it. And the train tier cannot use 0.5 as its cut: that
kept set is 11.2% bad against a 2% cap, so the cutoff has to be read off a
`:keep` deck, not off this one, which is now spent.
