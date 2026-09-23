# § 14db. The curve's train size is a ceiling, and the pooled cards set the tier (2026-09-13)


After v29 and v30 were answered, the reject cut is bracketed. Its edge bands
were 38-40/40 bad at every size from 344k to 480k, and 27/40 at 538k. The
estimate went 430k, then 455k, then 476k, so v31 dealt `:top`.

The train cut was not bracketed. The curve put it at 532-533k, 46% of the
population, and nothing in the loop checked it against the pooled bound, which
was printed and never used. Every answered card that carries a rank, grouped by
share from the bottom:

| share from the bottom | cards | bad |
|---|---|---|
| 0-20% | 105 | 0% |
| 20-35% | 125 | 1.6% |
| 35-40% | 46 | 2.2% |
| 40-45% | 144 | 11.1% |
| 45-50% | 53 | 15.1% |

`:train` over the whole 46% was 7/220 bad, ub 0.064. That fails the 2% point,
not only the bound. A 2% mean over a decreasing curve lets the tier run into
bands a person rejects one card in eight of.

**The fix.** `_train_share` sorts the pooled `:train` cards by their own
round's bottom share and takes the widest share whose cumulative rate is ≤2%
with a Clopper-Pearson upper bound ≤3%. The curve's size caps it. Until some
share confirms, it takes the widest ≤2%, marked unconfirmed. `:train` is dealt
up to the ceiling, not the set size, so the cards can widen the tier as well as
shrink it.

On the answered cards the widest confirmed share is **28.4%: 331,015 of
1,166,927, 0/133 bad, ub 0.027**. The widest share at ≤2% sits higher, at 40%
with 3/193, but its bound of 0.045 does not confirm it. The tier grows as cards
accumulate: at the 1.1% the bottom 35% reads, the bound falls under 3% at
about 300 cards there (3/300 is 0.029), against 175 today. Since a pool dealt
up to 46% puts about three in four cards below 35%, that is about 165 more
`:train` cards, a round and a half.

The pooling is unweighted, which is fair only while each round's `:train` pool
covers about the same share. So far those were 44.8-45.7%
(`tests/test_suspects_tiers.py`).
