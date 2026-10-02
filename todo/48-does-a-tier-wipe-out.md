## 48. Which styles did the gates wipe out? Clusters that empty out

* **Status quo** — nothing measures *which* images a gate drops, only how many.
  Since this entry was written the question moved: the medium gate retired
  1,786,603 and the v4 reject gate 3,251,999 (2026-09-25), against the
  84,972 v36's tier left out. Every one of those vectors is in
  `emb_image` (rejected rows keep their vector), so the clustering can run over live and retired together.
  `image_facets.style` is filled on ~5k images, so it cannot answer.
* **Improvement** — the owner's neighbourhood idea (2026-09-13): good images
  dropped at random are noise; good images dropped together, with their whole
  neighbourhood, are a style lost. `MiniBatchKMeans` with ~1,000 clusters over
  the SigLIP2 vectors; per cluster, the share of members reaching the train
  tier; cards dealt from the clusters that empty out. Yardstick: of the emptied
  clusters, the share a person would keep - a photo cluster *should* empty, a
  kept one is the loss. Its bar is set when the first numbers exist. SigLIP2
  groups by content more than rendering, the known weakness of the proxy.
* **Code ready** — no. Read it on the two gates' retirements first, then on
  v36's tier. `dupes.vectors` loads both tables.
* **Time** — ~half a day. The clustering pass over ~10M x 1152 (live plus the
  two gates' retirements) is unmeasured: time it on 100k first.
