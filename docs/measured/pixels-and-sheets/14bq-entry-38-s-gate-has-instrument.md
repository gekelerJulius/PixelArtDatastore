# § 14bq. Entry 38's gate has an instrument: `/cuts` asks the precision question one image at a time (2026-09-09)


§ 14bp left the entry gated on a number nothing could produce: the *precision*
of the 11,827 flips to `sheet`. `/cuts` is that instrument. It is a queue over
the census csv (`probes/sheet_dry.py` now writes it into the store beside
`prerepair.db`, because a judging queue that lives in `scratchpad/` is one `rm
-rf` from an empty page), one image per card, with the proposed cut drawn where
the detector found it by `groups.overlay` - a strip of frames and a banner are
the same picture until the gutters are drawn on them.

**No new DDL.** The answers go into `attributes` under `sheet_cut`, which is
already the human answer key and is counted everywhere `WHERE attr IN
(facets.ASKED)`, so a foreign attr changes no other deck. A migration here
would have been minutes of exclusive lock over 1.03M rows to store 100 answers.

The page reports, per group, precision with its **exact binomial lower bound**
and then the number the decision is actually made on: **(1 - bound) x the group
size**, how many artworks a booked pass would cut into cells if the true rate is
as bad as the sample still allows. `unclear` is recorded and excluded from the
denominator - it is the reviewer saying the question was not answerable, and
counting it either way answers for them.

What the queue already says without a single answer in it, from the census:

| flips from | rows | raw cells | weak lattices |
|---|---:|---:|---:|
| `suspected` | 2,401 | 78,878 | 31 (1.3%) |
| `not a sheet` | 9,426 | 189,037 | 3,222 (34.2%) |

267,915 cells against the ~264,000 estimated from the sample, and the weak
share confirms the sampled 5/448 and 53/147 on the full set. The two groups are
different questions and the cheap one is visibly the suspects.
