# 6. Vectors


One table per model, `halfvec(1152)`, HNSW on the image vectors only:

    CREATE TABLE emb_image (image_id BIGINT PRIMARY KEY REFERENCES images(id),
                            v halfvec(1152) NOT NULL, at TIMESTAMPTZ NOT NULL);
    CREATE INDEX ON emb_image USING hnsw (v halfvec_cosine_ops);

fp16 halves 31 GB to ~15.5 GB. `emb_retired` is gone — a retired image keeps
its row and its vector, and `WHERE state='live'` is what excludes it from
`/similar`, which is a predicate rather than a second table plus the careful
dance in `ingest.retire` that a comment has to explain.

`dupes.vectors` reads `halfvec` out in bulk as it does today. `/similar`
becomes an HNSW query: milliseconds instead of 14s.

**The PCA gate.** Before the window, on a few hundred pairs, per CLAUDE.md's
kill-gate rule: does a PCA to 256 dims preserve the neighbour sets that
`dupes`, `notpix` and `/similar` act on? Yardstick: recall@16 against the
exact full-precision neighbours **>= 0.98**, measured on 500 sampled query
images, and the reduced space's cosine within +-0.01 of the full one on the
pairs `variants.relation` calls `copy` and `recolour`. If it passes, HNSW
indexes the reduced vectors and the full ones stay stored — a bad projection
is then one `REINDEX`, and nothing is lost. If it fails, `halfvec` alone.

**It failed, 2026-09-18, and the question is closed** (`probes/pca_gate.py`,
docs/measured/bookkeeping.md § 14dy). On 200,000 vectors: recall@16 **0.7339**
against the 0.98 gate, and |dcos| on each query's nearest pair **p50 0.0942**
against the 0.01 tolerance - nine times over, on a threshold whose entire
working range is 0.001 either side of `dupes.VETO`. 256 components carry 0.8805
of the variance and none of the cut. So `halfvec(1152)` indexed directly, which
is what `pad/pg.py` builds; there is no reduced table and no re-rank step.
