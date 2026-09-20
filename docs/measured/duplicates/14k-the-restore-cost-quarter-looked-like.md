# § 14k. The restore cost a quarter of what it looked like (2026-09-05)


Entry 16 left one claim to check when the backlog drained: `variants.attach()`
should put each of the 88,665 restored recolours into the family whose
representative already answers for it, so bringing them back costs the cheap
lane and not `attrs`. Counted over `added_at` now that `sign` is at 0 pending:

| added | rows | inheriting members | reps / singletons | unsigned |
|---|---|---|---|---|
| 2026-09-03 (the restore) | 88,665 | **66,052 (74.5%)** | 22,613 | 0 |
| 2026-09-04 (a scrape pass) | 62,092 | 56,558 (91.1%) | 5,534 | 0 |

So the restore added **22,613** rows to `attrs`, not 88,665: at § 14g's 62.25
calls/min that is 6.1 hours of card rather than 23.7, and `attrs` pending is
**511,752** against the 484,593 entry 16 measured before it - the arithmetic
closes to within a thousand rows on the two days' reps alone. Nothing is
unsigned, which is the incremental half working: `sign` is a stage, so a
restored or scraped row joins its family on the way in rather than waiting for
the next corpus-wide `pad variants`.

The scrape day is the more interesting row. 91% of what the scraper brought in
is a recolour of something already here - higher than the corpus's 26.6%,
because a fresh scrape of the same subreddits re-finds sprite sheets and their
palette swaps - and every one of those is a row `attrs` never has to answer.
