# § 14ci. The restore over-reached: 141,457 of its rows were proved copies, and `--apply` now retires exactly those (2026-09-11)


**Corrects § 14ce's corpus and suspect counts.** Its restore filtered on
`--relation-not copy`, which trusts `rejects.relation` to name every copy - and
that column names only what `variants.audit` reached. The 87,714 rows it never
reached came back, and **87,691 of them are `sprites-5class` files whose
byte-identical twin was still in the corpus**.

The fix is in the mechanism, not a query: `dupes.dedupe` no longer reads cosine
pairs at all. A proved copy is an image whose `sha256`, or non-empty `pix_sha`,
equals a lower id's - two index seeks a row, over `images` itself, so it sees
rows that have no vector and no pair. Dry runs, pipeline up:

| scope | proved copies | time |
|---|---|---|
| rows restored by § 14ce | **141,457** (85,969 `sprites-5class`, 54,615 `hf:opengameart`, 263 `reddit:IndieDev`, 179 `reddit:PixelArt`, 109 `reddit:gamedevscreens`, ...) | 5.0s |
| the whole corpus | 256,315 | 15.1s |

Applied to the restored rows only (`pad dupes --dedupe --apply --where "path IN
(SELECT path FROM dupe_edges WHERE origin = 'dedupe')"`), with the pipeline up:
**141,457 retired in under a minute**, each with `rejects.relation = 'copy'` so
a later `--relation-not copy` leaves it alone, and an `apply` edge naming a live
keeper (141,303 new; the rest already held that pair).

| after | |
|---|---|
| corpus | **1,350,192** (not § 14ce's 1,491,649) |
| suspects `dupes.last()` sorts last | **149,651** (not 290,379) |
| `rejects` | 511,296, of which 268,287 copies |

Two things this leaves. The other **~114,858 proved copies** in the corpus
predate today and were never retired by anything; `--apply` over them is one
command and is a policy decision, not a repair. And the lesson is the one
§ 14bh taught about bounds, from the other side: **a filter on a column an
audit wrote is as complete as the audit.** Where a proof is cheap - equal bytes
is - filter on the proof.
