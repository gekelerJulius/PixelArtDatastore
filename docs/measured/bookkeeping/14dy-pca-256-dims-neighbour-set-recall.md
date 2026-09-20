# § 14dy. PCA to 256 dims is not a neighbour set: recall@16 0.734 against a 0.98 gate (2026-09-18)


`docs/redesign.md` § 6 offered pgvector two shapes: `halfvec(1152)` indexed
directly, or a 256-dim projection indexed instead, with the full vectors kept
as a column for re-ranking. The second halves the HNSW build and quarters the
index, so it was worth asking - but only ahead of the build, which is the
kill-gate rule, so the yardstick was written into `probes/pca_gate.py` before
the run: **recall@16 >= 0.98** against the exact fp32 neighbours over 500
queries, and **|cos_pca - cos_full| <= 0.01** on each query's nearest pair,
the number `dupes` and `variants` actually cut on.

On 200,000 vectors sampled across the whole insertion history:

| | measured | gate |
|---|---|---|
| explained variance (256 of 1152) | 0.8805 | — |
| recall@16 | **0.7339** | >= 0.98 |
| \|dcos\|, nearest pair, p50 / p99 / max | **0.0942** / 0.3046 / 0.3715 | <= 0.01 |

Not close on either, and the second is the one that decides it: a p50 error of
0.0942 is nine times the tolerance, on a threshold (`dupes.VETO = 0.99`) whose
entire working range is 0.001 either side of 0.99. A projection that moves the
median pair by 0.09 has no cut left to make.

So `halfvec(1152)` alone, which is what `pad/pg.py` already builds, and § 6's
alternative is closed rather than pending. The cost of being wrong here was an
HNSW build over 5.6M vectors and a re-index afterwards; the cost of asking was
three minutes on a sample.

**What this does not show.** PCA centres before it projects, and cosine is not
invariant under a translation of the origin - so some of that 0.0942 is the
mean subtraction rather than the 896 discarded dimensions. An uncentred
projection (a truncated SVD of the raw matrix) is the honest retry and was not
run: it gates nothing right now, because 1152-dim `halfvec` is the design
either way. It becomes worth an hour only if the HNSW index turns out to be
the thing that does not fit.

**And the probe's first run was 40 minutes of the wrong work.** It called
`dupes.vectors(d)`, which loads the corpus - 5,625,803 blobs, 26 GB of fp32 -
and then sampled 200,000 of them in memory. `dupes.vectors` now takes a
`where=` predicate over `image_id` and the probe passes a stride, so the sample
is drawn in SQL. Same rule as § 14dw, one level down: the corpus is a budget
now, and a probe that reads all of it to use 3.6% of it is a probe nobody will
run twice.
