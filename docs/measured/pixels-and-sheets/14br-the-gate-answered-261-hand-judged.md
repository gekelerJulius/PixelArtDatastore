# § 14br. The gate is answered: 261 hand-judged cuts, zero artworks, and the weak lattices are 62/62 (2026-09-09)


Entry 38's yardstick, asked in `/cuts` (§ 14bq) and read off `attributes.sheet_cut`:

| flips from | judged | this is the cut | wrong lattice | an artwork | precision | 95% lower | rows wrong | artworks cut |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `suspected` | 54 | 53 | 1 | 0 | 0.981 | 0.901 | <= 237 of 2,401 | **<= 159** |
| `not a sheet` | 207 | 207 | 0 | 0 | 1.000 | 0.982 | <= 166 of 9,426 | **<= 166** |
| pooled | 261 | 260 | 1 | 0 | 0.996 | 0.986 | | **<= 166 of 11,827** |

**Not one of the 261 was a drawing.** The single miss is #2122786 - really a
sheet, proposed 6x13, cells holding more than one sprite - which the fourth
answer exists to separate, because junk cells are a re-cut and a drawing cut
into 78 pieces is not.

The stratification is the part worth quoting. Entry 38 named the risk as the
`_weak` lattices - 1xN strips and 2x2s that pass on a 0.02 `sheetness` margin
rather than on geometry, 34.2% of the negatives group - and the hash-ordered
queue drew 62 of them (60 negatives, 2 suspects) at a rate matching the
population's. **All 62 were sheets.** The embedding veto is doing the job the
detector's design assigns it, and the weak share is not a reason to hold the
negatives back.

So the trade the module is built on - a missed sheet is recoverable, an artwork
cut into 30 strips is garbage forever - is priced at **at most 166 artworks in
11,827 rows, and the point estimate is zero**. What remains against booking is
not precision: it is that 267,915 cells re-pend `embed-image`, both captioners,
the merge and `attrs`, on a backlog already 41h deep on `attrs` alone.

The 261 answers do not expire with the entry. They are the first human answer
key for sheet detection itself, on rows the detector's own uncertainty
selected, and any change to `_grid`, `_weak` or `SHEETNESS_MIN` can be scored
against them for free.

**Booked the same day.** `pad split --redo` over the 11,827 ids: **11,826 cut
into 150,664 sprites**, 0 left suspect, one row the recomputed verdict no
longer calls a sheet. The census' 267,915 was the raw lattice count and
`split()` drops the blank and repeated cells, so **the real yield is 56% of
it** - the number to use for the next estimate. Corpus 1,029,566 -> 1,180,230
(+14.6%, not the +26% the entry priced), cells 523,585 -> 674,249. Six minutes
of one core with the pipeline stopped; reversible by `pad restore`.
