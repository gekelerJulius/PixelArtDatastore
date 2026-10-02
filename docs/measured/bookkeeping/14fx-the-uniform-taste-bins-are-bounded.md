## 14fx. The uniform taste bins are already bounded to +-2%

`probes/pref_bins.py`, entry 68 part (1). Only the uniform `pref` deck is a
corpus sample, so the count is over its cards alone: every answer with
`deck = 'pref'`, plus the answers from before the deck was logged that
predate `prefhi`. The clock separates those cleanly - on 2026-09-22 the cards
are 112 of 916 4-or-5 before noon and 645 of 660 from noon on. Re-asks are
left out. That is **2,441 cards**.

| bin | k | share | 95% exact | half-width | n for +-0.02 |
|---|---|---|---|---|---|
| 1 | 624 | 0.256 | [0.238, 0.273] | 0.018 | 1,875 |
| 2 | 571 | 0.234 | [0.217, 0.251] | 0.017 | 1,770 |
| 3 | 502 | 0.206 | [0.190, 0.222] | 0.016 | 1,618 |
| 4 | 218 | 0.089 | [0.078, 0.101] | 0.012 | 830 |
| 5 | 50 | 0.020 | [0.015, 0.027] | 0.006 | 248 |
| notpix | 476 | 0.195 | [0.179, 0.211] | 0.016 | 1,555 |

**The widest bin needs 1,875 cards and the deck has 2,441, so no more uniform
cards are owed to the histogram.** The ceiling for any six-way split is 2,449
(a bin at 0.5), which the deck is also at.

What +-2% does not buy is the top bin in relative terms: the 5s are 2.0% of
the corpus with an interval of [1.5%, 2.7%], which is -25% / +35% of the
share itself. Halving that needs four times the cards, and `prefhi` exists
because a uniform draw is the expensive way to find a 5 (§ 14em).

The intervals are for the deck as dealt: a uniform draw over live images with
a cleaned file, at the corpus of 2026-09-17 to 09-22 and since. The corpus
has grown since, so they bound that population and not today's.
