# § 14if Good rows begin under p 0.55 on pixilart, and nowhere dealt on the other two

2026-10-12. § 14ie's deck stopped at 0.55 with no gradient. `gate_deck.under`
dealt 0.40-0.55 (and 50 more per pixilart band); the owner has scored 961 of
1,400, 398 of them new. `probes/gate_under.py`.

| source | band | n | 1-2/notpix | 3 | 4-5 |
|---|---|---|---|---|---|
| pixilart | 0.40-0.45 | 57 | 0.54 | 0.33 | **0.12 [0.05, 0.24]** |
| | 0.45-0.50 | 58 | 0.57 | 0.38 | 0.05 [0.01, 0.14] |
| | 0.50-0.55 | 65 | 0.63 | 0.32 | 0.05 [0.01, 0.13] |
| | 0.55-0.60 | 78 | 0.76 | 0.23 | 0.01 [0.00, 0.07] |
| | 0.60-0.65 | 82 | 0.72 | 0.23 | 0.05 [0.01, 0.12] |
| | 0.65-0.70 | 81 | 0.80 | 0.19 | 0.01 [0.00, 0.07] |
| | 0.70-0.773 | 80 | 0.78 | 0.23 | 0/80, ub 0.05 |
| spriters | 0.40-0.55 | 37 | 0.86 | 0.14 | 0/37, ub 0.095 |
| | 0.55-0.824 | 188 | 0.91 | 0.09 | 0/188, ub 0.019 |
| reddit-authors | 0.40-0.55 | 48 | 0.79 | 0.19 | 1/48, ub 0.111 |
| | 0.55-0.913 | 187 | 0.87 | 0.12 | 3/187, ub 0.046 |

Pixilart's 1-2 share falls from 0.76 to 0.63 across 0.55 and its 3s rise to a
third: that is the knee § 14ie could not see. Spriters and reddit-authors show
none down to 0.40, on 37 and 48 cards.

Cuts, bands weighted by live rows in each (bootstrap 95% over the cards). The
row counts are v5's own p on every k-th live id, ~30k a source, scaled to the
source's live count; the stored `reject_p` is v4's on rows scored before
2026-09-29 and overcounted every pixilart band by 20-25% (0.40-0.773: 67% of
live by the stored p, 54% by v5).

| source | cut | live rows retired | 1-2/notpix | 3 | 4-5 |
|---|---|---|---|---|---|
| pixilart (7.78M live) | 0.65 | 1.70M (22%) | 0.79 [0.72, 0.85] | 0.21 | 0.005 [0.000, 0.015] |
| | 0.55 | 2.85M (37%) | 0.77 [0.72, 0.81] | 0.22 | 0.016 [0.005, 0.029] |
| | 0.50 | 3.36M (43%) | 0.75 [0.70, 0.79] | 0.23 | 0.020 [0.009, 0.035] |
| | 0.40 | 4.24M (54%) | 0.71 [0.67, 0.75] | 0.26 | 0.034 [0.020, 0.049] |
| spriters (1.56M) | 0.55 | 338k (22%) | 0.90 [0.86, 0.95] | 0.10 | 0/188 |
| | 0.40 | 580k (37%) | 0.89 [0.83, 0.94] | 0.11 | 0/225, ub 0.016 |
| reddit-authors (134k) | 0.55 | 56.9k (43%) | 0.90 [0.84, 0.95] | 0.08 | 0.019 [0.000, 0.051] |
| | 0.40 | 70.4k (53%) | 0.88 [0.82, 0.93] | 0.10 | 0.018 [0.002, 0.047] |

**The same sample finds rows already over today's cuts.** By v5's p, 10.0% of
live pixilart (2,980 of 29,858, ~777k rows) is at or over 0.773 and 2.5% of
live spriters (~39k) at or over 0.824, against 0.02% and 5.7% by the stored p;
reddit-authors is 0.1%. They are live because v4 scored them under and v5 was
set to judge arrivals only (`reject.py`'s docstring). No card in this deck is
from that set, so its make-up is unread here.

## The whole deck, 2026-10-13

All 1,400 cards are scored. Under 0.55, where 402 were open:

| source | band | n | 1-2/notpix | 3 | 4-5 |
|---|---|---|---|---|---|
| pixilart | 0.40-0.45 | 100 | 0.56 | 0.35 | 0.09 [0.04, 0.16] |
| | 0.45-0.50 | 100 | 0.63 | 0.34 | 0.03 [0.01, 0.09] |
| | 0.50-0.55 | 100 | 0.67 | 0.30 | 0.03 [0.01, 0.09] |
| spriters | 0.40-0.55 | 150 | 0.87 | 0.13 | 0/150, ub 0.024 |
| reddit-authors | 0.40-0.55 | 150 | 0.73 | 0.23 | 6/150, 0.04 [0.015, 0.085] |

Over 0.55 the full deck reads pixilart 9/400 4-5 (0.022 [0.010, 0.042]),
spriters 0/200, reddit-authors 2/200.

Reddit-authors has a knee at 0.55 after all: 1-2 falls 0.87 -> 0.73 and the 3s
double, which 48 cards could not show. Spriters has none: 0/350 4-5 over the
whole deck (ub 0.010) and 1-2 flat at 0.84-0.94 in every band.

A cut of 0.40 from today's 0.55, bands weighted by the live rows now in each:

| source | live rows retired | 1-2/notpix | 3 | 4-5 |
|---|---|---|---|---|
| pixilart (4.11M live) | 1.37M (33%) | 0.62 [0.57, 0.68] | 0.33 | 0.048 [0.026, 0.073], ~66k |
| spriters (1.28M) | 303k (24%) | 0.88 [0.83, 0.92] | 0.12 | 0/150 |
| reddit-authors (94k) | 13.6k (15%) | 0.74 [0.66, 0.80] | 0.22 | 0.040 [0.013, 0.073], ~540 |

The probe's cut lines at 0.55 and over now weight by the few rows still live
there (answered ones, which the gate leaves), so the table above this section
is the record for those.

## Limits

* § 14ie's other two still hold: 4-5 as a share of the retired rows, other
  sources not dealt. The row counts carry the sample's error (30k: under
  +-0.006 of live on any cut) and no bootstrap over it.
* Nothing is dealt under 0.40.

## Taken

The owner took 0.55 on all three sources on 2026-10-12 (`reject.CUT`), and the
live corpus is re-scored by v5 for it (`pad reject-gate --rescore`). The other
sources stay at DEFAULT 0.718: by v5 on a sample, 0.55-0.718 holds ~7.0k live
reddit rows (1.9%), ~4.3k pixeljoint (3.0%), ~220 itch, ~100 hf and ~10
freepixel, 11.6k in all against 3.2M on the three above.

On 2026-10-13, with the whole deck scored, the owner took 0.40 for spriters
alone: 242,877 rows retired with their families (live spriters 1,275,611 to
1,041,359) and 267,776 files purged for 76.2 GB, one unlabelled row in 500
kept. pixilart and reddit-authors stay at 0.55.
