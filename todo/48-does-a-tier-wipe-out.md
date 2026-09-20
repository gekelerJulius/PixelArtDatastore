## 48. Does a tier wipe out a style? Clusters that empty out

* **Status quo** — nothing measures *which* images a tier drops, only how many.
  v36's train tier leaves out 84,972 of the 663,428 it scored (§ 14dc).
  `image_facets.style` is filled on ~5k images, so it cannot answer.
* **Improvement** — the owner's neighbourhood idea (2026-09-13): good images
  dropped at random are noise; good images dropped together, with their whole
  neighbourhood, are a style lost. `MiniBatchKMeans` with ~1,000 clusters over
  the SigLIP2 vectors; per cluster, the share of members reaching the train
  tier; cards dealt from the clusters that empty out. Yardstick: of the emptied
  clusters, the share a person would keep - a photo cluster *should* empty, a
  kept one is the loss. Its bar is set when the first numbers exist. SigLIP2
  groups by content more than rendering, the known weakness of the proxy.
* **Code ready** — no. Read it on v36's frozen scores, the tier entry 50
  lists.
* **Time** — ~half a day. The clustering pass over 1.39M x 1152 is unmeasured:
  time it on 100k first.
