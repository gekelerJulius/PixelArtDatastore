# § 14bt. `/pairs` can now draw uniformly, which is the only draw entry 16's rate can be read off (2026-09-09)


The 12% of automatic retirements that were not duplicates at all (§ 14bk) was
measured on a deck that draws *at* the veto by construction: the strongest
surviving pairs interleaved with one retirement per keeper. That is the rate
where the threshold is weakest, and quoting it as the pass's rate is the
mistake. `/pairs?draw=uniform` draws every retirement in a fixed permutation -
one row per retired *image*, not one per keeper - and the page reports "not a
copy" and "not a duplicate at all" over that draw with exact intervals, beside
the boundary numbers to compare against.

A fixed permutation of `rejects.rowid` rather than `ORDER BY random()`: an
audit accumulates over days and restarts, and a fresh random draw each time
makes the sample the process's rather than the corpus's. The two decks share
`pair_items`, `agreement()` and the verdict table, so the audit costs the
population and nothing else; it starts at n=0 because none of the 166 stored
verdicts was drawn this way.
