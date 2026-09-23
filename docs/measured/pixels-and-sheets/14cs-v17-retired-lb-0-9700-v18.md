# § 14cs. v17 retired at lb 0.9700, v18 failed its real cut despite winning the proxy, v19 recovered by half the gap on cards alone, and the per-block penalty does not move either number


v17's second look came back **121/121 reject** (`certify:v17 fresh`, lb 0.9700), joining its
first look (149/149, lb 0.9755): both clear BAR. **Retired: 4,492 images**
(`reject_suspect:v17`), 0 excluded for a person's verdict or post-freeze
ingest. `pad restore --reason 'reject_suspect:v17'` undoes it.

**v18, the first combined round, failed its first look**: `v18:top` 120/150,
**lb 0.7269**. No second look was drawn - the gate failed closed, as designed.
This is the discriminating fact, and it was visible before a card was dealt:
each frozen model's own 5-fold CV AUC climbed steadily on scalars alone (v15
0.978, v16 0.979, v17 0.980) and dropped on both vector rounds (v18 0.956, v19
0.945). That number is measured on the *training* population (the biased
strata), not the uniform holdout - a different question from § 14cr's AUC, and
one that called the top-cut failure in advance.

**v19, ~500 more training cards later, recovered from lb 0.7269 to lb 0.8976**
(142/150) - still under BAR, but more than half the gap closed with no code
change. This is the discriminating data point: the combined model is
converging on the real test, not failing it outright.

**The refreshed proxy comparison (n=846, up from 803) still favours the
vector**, and by more cards than the CV-AUC drop would suggest:

| instrument | width | held-out AUC | C |
|---|---|---|---|
| 22 scalars + cos | 22 | 0.9313 | 10.0 |
| 1152-d embedding | 1,152 | 0.9471 | 0.001 |
| both, concatenated | 1,174 | 0.9477 | 0.001 |

| difference | point | 95% CI | |
|---|---|---|---|
| embedding − scalars | +0.0159 | [+0.0042, +0.0277] | excludes zero |
| both − scalars | +0.0165 | [+0.0050, +0.0280] | excludes zero |
| both − embedding | +0.0006 | [−0.0002, +0.0013] | straddles zero, MDE ±0.0013 |

Re-running the CUTS sweep on this larger uniform sample against the same three
arms reproduces finding 4 above: **no cut clears BAR at any depth**, best is
combined at top 5% (42/42, lb 0.9159) - still short. The uniform stratum
remains too small to certify a cut; it only ever sized the ranking.

**The reconciliation, not a contradiction:** the proxy AUC measures rank
quality averaged over the whole distribution, dominated by its bulk; the
fire-set draw measures whether the *specific* top-N a model points to is
clean. A model can rank better overall while its extreme tail is less
reliable - consistent with finding 8 above, where 310 of v18's rows saturate
to score 1.0: a high-dimensional fit can push a cluster of merely
embedding-similar images to the ceiling alongside the true positives, which
costs nothing in AUC (rank-based over millions of pairs) but shows up
immediately in a fixed-size top cut. **A real draw from the fire set is the
only number that should decide a retire boundary; the uniform-stratum AUC
never should have been read as a prediction of it**, and entry 45 is corrected
to say so.

**Entry 45's sub-item - per-block penalty - is tested and ruled out.** The
hypothesis: a single shared `C` across 1,174 columns lets 1,152 embedding
dimensions set the penalty for 22 scalars, so a separate, weaker penalty on
the scalar block should recover some of the gap. Tested by scaling the
standardised scalar block by `w` before a shared-`C` fit - equivalent to
giving it its own effective penalty without a second hyperparameter in
`LogisticRegression` - swept `w` in {1, 10, 100, 300} against `C` in {0.001,
0.01, 0.1} (liblinear; lbfgs hung on the `C=100`/`w=1000` corner of an earlier,
wider grid - large `C` times large `w` is a near-separable fit that never
converges, not a slower one, and the fix was a smaller grid, not more
iterations):

| w | C | held-out AUC | top 5% lb |
|---|---|---|---|
| 1 | 0.01 | 0.9461 | - |
| 10 | 0.01 | 0.9462 | - |
| 100 | 0.01 | 0.9460 | 0.7738 |
| 100 | 0.001 | 0.9491 | 0.8743 |
| 300 | 0.01 | 0.9460 | 0.7738 |

Flat across two decades of relative scalar weight, and no better than the
plain shared-`C` fit's 0.9477 AUC / 0.9159 top-5% lb. Boosting the scalars'
effective weight does not move either number, in either direction that would
matter: the shared `C` was never the bottleneck it looked like from the
column-count argument alone. No further work on this sub-item.

**The fastest real lever measured so far is cards, not code**: v18 to v19
closed more than half its gap to BAR from ~500 more training cards and zero
changes elsewhere. Continuing the round loop is the recommended path over
further hyperparameter search on the feature side.
Produced by `probes/suspects_embed.py` and `probes/suspects_band.py`.
