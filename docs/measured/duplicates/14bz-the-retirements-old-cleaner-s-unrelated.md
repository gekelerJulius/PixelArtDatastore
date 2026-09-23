# § 14bz. The retirements were the old cleaner's: unrelated drawings at cosine 1.0000, 0.8673 once cleaned properly (2026-09-10)


`different canvas` retirements do not look like near-misses when you open
them - they are two unrelated pictures. 80 sampled pairs sit a **median 26
phash bits** apart, against 0 for the `copy` class and 2 for `moved`; 71% are
12 bits or more, which is two images drawn at random.

The cause is not the veto. `pad dupes --apply` ran once, on **2026-08-31**, and
every one of its 417,268 retirements was decided by a cosine over `derived/`
PNGs written by the `detect_scale` of § 14bd - the flat-block quantile that
wiped the artwork out of a fifth of the corpus. Two unrelated drawings whose
cleaned files are both blank are one vector. `probes/dupes_reclean.py` cleans
both originals of a sampled pair with each cleaner in turn (the old one loaded
out of git at `3872431^`, not paraphrased) and embeds on the CPU:

| `relation` | n | cleaner of 2026-08-31 | today's cleaner |
|---|---|---|---|
| `different canvas` | 60 | median **1.0000**, 98.3% ≥ VETO | median **0.8673**, **13.3%** ≥ VETO |
| `moved …` | 80 | median 0.9951, 95.0% ≥ VETO | median 0.9919, **60.0%** ≥ VETO |
| `copy` (control) | 60 | — | median 1.0000, 100% ≥ VETO |

Median 1.0000 between pictures 26 phash bits apart is the whole finding: the
old cleaner did not merely blur them, it rendered both sides to the *same*
image. The `copy` control is what makes the probe readable - 60 of 60 still at
1.0000 says the instrument separates the classes rather than disliking
everything it is shown.

**What that prices.** Of the 329,554 audited retirements, today's pixels would
spare 0.867 [0.753, 0.941] of the `different canvas` rows and 0.400 [0.293,
0.515] of the `moved` ones: **~87,000 images, 26% of the audited pass**, on top
of which the 87,714 NULL rows cannot be measured at all because their keeper
has since been retired too.

**The live table still holds those cosines.** `clean.run` drops the vector,
`stats`, `align` and the variant signatures when it rewrites an image's
pixels - but `dupes.cos` is a dot product of that dropped vector, and
`veto`'s pending set is `cos IS NULL`, so nothing ever recomputed it. A
`pad dupes --apply` run today would repeat 2026-08-31 out of the stale column.
Fixed in `clean.run` (one `UPDATE dupes SET cos=NULL WHERE a=? OR b=?`, two
index seeks per rewritten row, `tests/test_clean.py::test_pool_run`), which
covers every future re-clean; the rows re-cleaned *before* the fix still carry
their stale cosine and want one `--veto` pass before anything reads the column
again.
