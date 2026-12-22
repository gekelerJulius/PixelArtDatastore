# § 14gj. The audit wrote one relation per retired image, not per edge: 107,442 edges re-decided, 40,035 from `sha256`, 67,399 past repair (2026-10-02)


`variants.audit` computed a relation for each `(a_id, b_id)` edge and
`_flush_relations` wrote it `WHERE a_id = ?`. An image retired against two
keepers - a `dedupe` edge to one, an `apply` edge to another - therefore got
the last answer of the batch on both edges. Each stored value was right for at
most one of them and nothing says which.

| | images | edges |
|---|---|---|
| `dedupe`/`apply` edges to more than one keeper | 53,721 | **107,442** |
| ... stored as `copy` | | 53,769 |
| ... stored as `different canvas` | | 1,523 |
| ... the rest, mostly `moved 0.00x` | | 52,150 |

The update is keyed on both ids now, and those 107,442 relations were set back
to NULL to be audited again. The old values are in
`logs/dupe_edges-relation-before-2026-10-02.csv` and are not a fallback: they
are the smeared ones.

**The re-audit could read eight of them.** `pad purge` (docs/measured/bookkeeping.md § 14ds) took the
retired files. Of 2,000 sampled edges the retired image's file was missing on
2,000 and the keeper's on 1,308, so 107,434 edges came back `''`, "unreadable
now".

**What the rows still prove.** A byte copy needs no file:

| `sha256` | retired -> retired | retired -> live | edges |
|---|---|---|---|
| equal | 39,463 | 572 | **40,035** |
| differs | 66,651 | 748 | **67,399** |

`pix_sha` is missing on one side of every pair, so equal bytes is the only proof left.
`audit` now stamps equal non-empty `sha256` as `copy` in one statement before
it opens anything. No audited edge has an equal hash shorter than 64
characters, so the guard against `''` is for the test fixtures.

After the run, over all `dedupe`/`apply` edges:

| relation | edges | |
|---|---|---|
| copy | 1,400,617 | 86.9% |
| no exact answer | 132,873 | 8.2% |
| unreadable now | 67,399 | 4.2% |
| different canvas | 11,037 | 0.7% |
| not audited yet | 0 | |

**The 67,399 stay unreadable.** `pad restore --relation-not copy` keeps `''`
exactly as it keeps NULL, so they sit on the not-proved-a-copy side, which is
the side a wrong answer is recoverable from. Deciding them means re-fetching
the url in `meta`, and 66,651 of them point at a keeper that is itself retired.

**Not bounded:** how many edges of single-keeper images are wrong. The bug
cannot reach them - one edge, one write - so none were touched.
