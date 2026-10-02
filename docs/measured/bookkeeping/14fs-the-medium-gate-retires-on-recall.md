# § 14fs. The medium gate retires on recall, not precision, and the cut is a budget on pixel art (2026-09-21)

*Was issued as § 14eb, an id the embedder log had already used; renumbered 2026-10-02.*

Entry 76 asked for a bound at `suspects.BAR` on *what the gate retires* - the
precision reading § 14dp certified at 0.05. This replaces it. The owner's
criterion is **recall**: borderline counts as retirable alongside not-pixel-art,
so the only cost that matters is strict pixel art, and the question is how high
the cut can go while keeping **> 95% of the corpus's pixel art**.

## The precision bound was not what was binding

The vocabulary changed first - "pixel art" / "not pixel art" / borderline, one
1-D discriminator with every adjacent medium in the boundary class - and the
hypothesis was that 0.05's weak bound (lb 0.881) was old, inconsistent
labelling of the anime/digital edge. **It was not.** 400 fresh cards under the
new vocabulary:

| cohort | not pixel art / answered | 95% lower bound |
|---|---|---|
| pre-vocabulary (394 of 470) | 358/380 = 0.9421 | 0.9137 |
| post-vocabulary (386 of 400) | 201/213 = 0.9437 | 0.9037 |
| pooled (780 of 870) | 559/593 = 0.9427 | 0.9208 |

The point estimates agree to four decimals. What moved is where the answers
went: **173 of 386 new answers (45%) are borderline**, against 14 in the whole
old deck, so the precision bound was being read off barely half its pool. That
is the measurement that retires the precision criterion - not an argument about
it.

## Recall is nowhere near binding at 0.05

Base rate from the uniform `:random` stratum, 96/115 = 83.5% pixel art over
7,618,023 live, is **6.36M strict pixel art**. Retiring everything under 0.05 -
347,793 images - costs at most **0.33%** of that on the 95% upper bound. About
4.7 points of the 5% budget were unspent, and **no label existed above p=0.05
to locate the cut with**, so `deal_gate` gained a `floor` and deals a band
rather than a prefix. 400 cards over 0.05-0.50 said:

| band | cards | pixel art | rate (95% ub) | live pool | cumulative loss (ub) | % of all pixel art |
|---|---|---|---|---|---|---|
| 0-0.01 | 194 | 1 | 0.005 (0.028) | 27,172 | 771 | 0.01% |
| 0.01-0.02 | 158 | 6 | 0.038 (0.081) | 83,274 | 7,979 | 0.13% |
| 0.02-0.03 | 160 | 9 | 0.056 (0.104) | 90,358 | 17,821 | 0.28% |
| 0.03-0.05 | 268 | 18 | 0.067 (0.104) | 146,987 | 33,813 | 0.53% |
| 0.05-0.10 | 97 | 7 | 0.072 (0.143) | 259,485 | 71,350 | 1.12% |
| 0.10-0.20 | 97 | 19 | 0.196 (0.289) | 377,269 | 180,329 | 2.84% |
| 0.20-0.35 | 97 | 36 | 0.371 (0.475) | 461,947 | 399,837 | 6.29% |
| 0.35-0.50 | 97 | 31 | 0.320 (0.422) | 375,667 | 558,373 | 8.78% |

0.35 is out on the bound and its point estimate (4.46%) leaves no headroom.
**`medium.RETIRE = 0.15`**, which reads 2.01% against `LOSS = 0.05` and stands
804,296 live images up for retirement - 2.3x what 0.05 reaches.

## What the code does now

`gate_loss` bands the answered `:gate` cards by the score they were dealt at
and scales each band's 95% *upper* bound by that band's live population.
Stratified, not pooled: we dealt 194 cards in 0-0.01 and 54 in 0.10-0.15, and
pixel art is ten times commoner in the latter, so a pooled rate would
understate the loss by weighting the deck instead of the corpus. `retire_gate`
fires when `lost_hi / pixpop <= LOSS`.

Three things fell out of the rewrite:

* **`RETIRE` is its own constant, not a new value for `GATE`.** `GATE = 0.05`
  is what the captioners may cheaply *skip* and was measured for that question
  (§ 14dp); `RETIRE` is what we are willing to lose forever. Retiring under
  0.15 makes the skip moot for those rows without invalidating its evidence.
* **`before=dealt` is gone.** § 14dp restricted the retirement to the
  population the cards were drawn from, which was right for a bound about one
  dealt pool. A rate per band against that band's live population covers an
  image the scrapers added later at the same rate.
* **`_gated` never filtered `state`** although its docstring said "live", so
  both the deal pool and the retire loop walked already-retired rows.

## The caveat that is still open

`_pixpop`'s 83.5% comes from `:random` cards that predate the borderline
value, so some of what they call pixel art is now boundary. That **over-counts
the denominator and understates every loss share above.** At a 15% haircut
0.15 reads 2.4% - still under half the budget, which is why the cut is safe
before the caveat is resolved - but 0.35 would read ~7.4%. A fresh `:random`
deal under the current vocabulary is what closes it.

A second look is also still owed before the gate stands per round (entry 43).
**10,800 cards are dealt** in nine 0.05-wide bands over 0.05-0.50, 1,200
apiece: at that size the upper bound sits ~1.3 points above the point estimate
against ~10 on the 97-card bands, and today 0.10-0.15's gap alone is 58,272 of
the 127,595 charged against the budget.

Probe: `pad medium --retire-gate` prints the table above and retires nothing
without `--apply`. Retirement is `ingest.retire`, so every row, its `meta` url
and its `emb_retired` vector survive it.
