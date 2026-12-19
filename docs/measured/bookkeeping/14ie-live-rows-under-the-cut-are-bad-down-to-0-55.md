# § 14ie Live rows under the cut are 86% 1-2 down to p 0.55, in every band

2026-10-11. § 14id had no uniform read of the live rows a lower cut would
retire. `gate_deck.under` dealt 600 (50 per band of v5's p x three sources,
uniform in the band, no answer or card on them before); the owner scored 563
blind on `/label?q=readgate`. `probes/gate_under.py`.

Pooled: **1-2 or not-pixel-art 484/563 = 0.860**, 3 71/563 = 0.126, 4-5
**9/563 = 0.016 [0.007, 0.030]**. There is no gradient: the 0.55-0.60 band is
0.88 bad and the band under each cut 0.80-0.92, so the deck did not reach the
p where good rows begin.

| source | band | n | 1-2/notpix | 3 | 4-5 |
|---|---|---|---|---|---|
| pixilart | 0.55-0.60 | 46 | 0.83 | 0.15 | 1 |
| | 0.60-0.65 | 49 | 0.73 | 0.18 | 4 |
| | 0.65-0.70 | 47 | 0.83 | 0.15 | 1 |
| | 0.70-0.773 | 46 | 0.80 | 0.20 | 0 |
| spriters | 0.55-0.60 | 47 | 0.91 | 0.09 | 0 |
| | 0.60-0.65 | 48 | 0.92 | 0.08 | 0 |
| | 0.65-0.70 | 47 | 0.94 | 0.06 | 0 |
| | 0.70-0.824 | 46 | 0.87 | 0.13 | 0 |
| reddit-authors | 0.55-0.60 | 45 | 0.91 | 0.09 | 0 |
| | 0.60-0.65 | 46 | 0.87 | 0.11 | 1 |
| | 0.65-0.70 | 48 | 0.77 | 0.21 | 1 |
| | 0.70-0.913 | 48 | 0.92 | 0.06 | 1 |

A cut at c retires the bands above it; rates are the bands weighted by live
rows in each (bootstrap 95%), the 4-5 interval where the count is 0 or 1 is
`util.ci` on the raw count.

| source | cut | live rows retired | 1-2/notpix | 3 | 4-5 |
|---|---|---|---|---|---|
| pixilart (7.40M live) | 0.70 | 1.19M (16%) | 0.80 [0.70, 0.91] | 0.20 | 0/46, ub 0.077 |
| | 0.65 | 1.96M (27%) | 0.81 [0.73, 0.89] | 0.18 | 1/93, ub 0.058 |
| | 0.60 | 2.69M (36%) | 0.79 [0.72, 0.86] | 0.18 | 0.028 [0.006, 0.055] |
| | 0.55 | 3.36M (45%) | 0.80 [0.74, 0.85] | 0.17 | 0.027 [0.009, 0.050] |
| spriters (1.56M) | 0.70 | 50k (3%) | 0.87 [0.78, 0.96] | 0.13 | 0/46, ub 0.077 |
| | 0.55 | 301k (19%) | 0.91 [0.87, 0.95] | 0.09 | 0/188, ub 0.019 |
| reddit-authors (87k) | 0.70 | 13.9k (16%) | 0.92 [0.83, 0.98] | 0.06 | 1/48, ub 0.111 |
| | 0.55 | 25.2k (29%) | 0.89 [0.83, 0.93] | 0.10 | 0.018 [0.000, 0.046] |

## Limits

* Row counts are bands of the *stored* `reject_p`, v4's on rows scored before
  2026-09-29; the cards were banded on v5's own p.
* 4-5 here is a share of the retired rows, not § 14id's share of all 4-5s
  lost: nothing uniform has been scored above the cut, so the two do not
  convert.
* 37 cards unanswered; no card under 0.55; other sources not dealt.
