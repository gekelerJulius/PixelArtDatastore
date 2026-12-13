# 200. A SigLIP2 cluster code: condition on a centroid, measure and push variety

Context: [coarse-to-fine.md](../docs/generation/palette-index/coarse-to-fine.md), step back, point 5. e-means:
arXiv 2611.09501, faiss `contrib/e_means` (not in our pip faiss 1.15.0). Owner, 2026-11-14: condition on a centroid,
measure spread against the real cluster, track it first and push variety only if needed.

* **Status quo** - the caption explains 1.4-1.9% of L4's held-out CE, and nothing measured variety. Since
  2026-11-14 the suite reports `sig_var`, `sig_spread`, `sig_clusters` and `sig_hit` over 64 k-means centres of the
  training scenes' SigLIP2 vectors (draws over reals, target 1).
* **Improvement** - k = 4-16k clusters of the stored SigLIP2 table (2M-8M x 1152, e-means' regime). The scene's
  cluster id is a token L4 reads, and a caption-to-cluster classifier is the prior. Then:
  - draw per cluster and compare each cluster's SigLIP spread with its reals' spread;
  - only if draws are narrower, add a spread term as pressure.

  Yardstick: `sig_hit` and cap_r1 against REPA's run, then per-cluster spread against the real one.
* **Gate first** - is REPA's SigLIP head (cos ~0.86) already carrying the content? If REPA's 6 h moves cap_r1 and
  the caption share, the code is a smaller step than it looks.
* **Code ready** - partial: the 64-centre metrics. Clustering needs faiss `contrib/e_means` installed from the
  faiss repo, or faiss.Kmeans for k <= 4k (6 s at k 64 on 146k).
* **Time** - ~2 h of code. Warm-starts L4 with a zero-initialised cluster embedding.
