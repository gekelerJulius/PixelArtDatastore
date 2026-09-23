# § 14cb. The offline suite grabbed the card again, one line below where that was fixed (2026-09-10)


`test_ingest_and_dupes` died of `CUDA error: out of memory` during the entry 16
work, with the card at 11.6 GB of 12.3 — the same failure `dupes.vectors` and
`chunk_sim` were written for, and the same rule broken: the offline suite must
run while a caption job is up, because that is when the dev loop is needed.

The guard was around the matmul only. Both callers then ran a `topk` over the
3.4GB fp16 result *one line outside the try* - and `outliers.knn_mean` a
`.float()` before it, doubling the matrix - so the allocation that actually
failed was never guarded. `chunk_sim` now takes what to do with the matrix and
runs it inside the retry; both callers pass their post-step. 200 tests pass
with the card at 11.6 GB.

The lesson is the one § 14bd's fix also carries: a guard belongs around the
*peak*, and the peak of a similarity pass is not the matmul that produces the
matrix but the reduction that reads it.
