## 14iv. A starved-kind card buys what any kind label does, and less than one of its own kind from elsewhere

`probes/kind_strata.py`, 2026-10-14, CPU (`taskset -c 8-19`, 383 s, pipeline
up). § 14ez's flat kind curve was uniform subsampling and said so: the medium
deck's `:kind:<k>` strata (entry 13) send cards to where the head rates a rare
kind likeliest, and nothing had priced those. This does, by ablation.

**The labels.** 1,839 images carry one of the seven kinds and a vector; 157
of them came from a `:kind:` card. Six kinds are past `KIND_TARGET` = 100
(screenshot 136, photograph 146, digital painting 161, line art 388, UI/text
426, 3d render 508); vector or flat illustration is at 74.

**What a card yields** (`util.ci`):

| stratum | answered | name a kind | share |
|---|---|---|---|
| kind | 189 | 157 | 0.831 [0.769, 0.881] |
| margin | 166 | 104 | 0.627 [0.548, 0.700] |
| pixel | 291 | 145 | 0.498 [0.439, 0.557] |
| random | 115 | 16 | 0.139 [0.082, 0.216] |
| gate | 3,342 | 240 | 0.072 [0.063, 0.081] |

A `:kind:` card is six uniform cards' worth of kind labels, and 88 of the 189
are the kind the stratum was dealt for.

**What those labels buy.** The shipped head (`medium._kind_head` on the
frozen v4 prompt columns), `medium.evaluate`'s family folds, three seeds, with
one thing taken out of each fold's training side: the 157 stratum rows, 157
other kind rows at random, or 157 other kind rows with the stratum rows' kinds.
Scored on the 1,682 rows no `:kind:` card produced - a stratum row was picked
by the head, so it is not a population. Paired bootstrap over test rows, 2,000
draws, balanced accuracy over the seven kinds (0.673 [0.647, 0.698] with
everything in):

| the 157 rows | bought | 95% |
|---|---|---|
| the stratum's | -0.004 | [-0.017, +0.010] |
| any other kind rows | -0.004 | [-0.013, +0.005] |
| other rows of the same kinds | +0.020 | [+0.007, +0.032] |
| stratum - any other | -0.000 | [-0.016, +0.015] |
| stratum - same kinds | -0.024 | [-0.039, -0.008] |

**The stratum's labels are not distinguishable from zero, and their upper
bound, +0.010 for 189 cards, is half of what the same number of labels of the
same kinds bought when they came from anywhere else.** The strata get the
class mix right and the rows wrong: `deal` takes the top of `(1 - p) * q[k]`,
which is where the head already answers that kind, so the label confirms it.
Per kind only screenshot leans the stratum's way (+0.033 [-0.000, +0.067]),
and vector - the one kind still under target - is -0.045 [-0.124, +0.042]
from its stratum against +0.071 [+0.000, +0.137] from matched rows.

The equivalence bound is loose and is quoted as that: ±0.016 on stratum
against uniform is four fifths of the +0.020 the matched rows buy, so this
does not show the two are the same - it shows the stratum is **worse than
matched rows by at least 0.008**, which is the claim that decides the deck.

**Reading.** The `medium` sub-deck stays at 0 in `browse_label.QUEUE`: its
kind strata are the part § 14ez could not price and they price at nothing.
"Every kind to 100" is met for six of seven. What the weak kinds (digital
painting 0.574, screenshot 0.470, vector 0.417 recall) need is not more cards
from the head's own top, and uniform cards are flat too (§ 14ez), so no
labelling budget is asked for here. If one ever is, the matched arm says where
to deal: a kind's rows the head does *not* already rank first - `margin`'s
recipe per kind, not `kind`'s.

**A bug the probe's sixth arm found.** `medium.fit` excluded `not pixel art`
and `unclear` from the kind head's classes and not `borderline`, which became
an answer after v4 was frozen. The next round would have fitted its 777 rows
as an eighth class: **-0.112 [-0.130, -0.094]** balanced accuracy on the seven
real kinds (line art -0.315, digital painting -0.236), the same failure as
2026-09-21's 0.674 -> 0.467, and `caption` opens its prompt with this head's
word. Excluded now, with five borderline rows in `tests/test_medium.py`'s
round, which fails without the fix.
