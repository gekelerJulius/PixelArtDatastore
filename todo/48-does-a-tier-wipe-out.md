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

**2026-10-03 - read (§ 14gr).** k=1000 over a 1-in-20 sample of live rows and
the three gates' retirements (805k vectors, 37 min of CPU beside the pipeline;
the 10M pass was never needed). The gates empty 274 clusters (<= 10% live,
4.2M images), but the 31,907 images people already scored say they emptied
them rightly: **1.1% [0.6, 1.7]** of the retired ones there were kept, against
1.3% [0.6, 2.4] in clusters the gates only thinned - difference -0.002
[-0.014, +0.007], under the 2% 4-5 rule. The bar the entry left open is that
rule, and the emptied clusters clear it. One exception: cluster 552 (~13,820
spriters rips, 3.3% live) was kept 5 of 9 [0.21, 0.86]. `probes/gate_styles.npz`
holds the clusters.

Left: the owner's call on a few dozen cards from cluster 552's retirements;
restore it through `pad restore` if they keep. v36's tier is no longer a gate,
so its half of the plan is moot.

**2026-10-17 (§ 14je)** - a model on 40 blind reject cards: 24/40 [0.433, 0.751], chance. The owner's line is not a model's to draw.

**2026-10-17 (§ 14jf)** - read one card at a time: 28/40 [0.53, 0.83]. Better than chance, still not the owner's line.
