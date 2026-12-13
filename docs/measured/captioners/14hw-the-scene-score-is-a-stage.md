# § 14hw. P(scene) is a stage on a frozen head; a refit moves 2.2% of rows across 0.5 (2026-10-10)

`bg.scene_score` (`pad bg --scene`, entry 106) fitted its logistic on a fresh
random 20k tagger labels a side and rescored the corpus, by hand, last on
2026-09-30. § 14hv made `caption-qwen3-vl` pend on `scene_p >= 0.5`, so every
row scraped since was invisible to it: **1,691,066 gated live rows (19% of
the gated pool), 1,696,642 live**, all with a vector.

* **The head is a file now** (`STORE/scene_head.npz`, `bg.scene_head`), fitted
  once (45 s on 12 cores) and read by the `scene` stage: `vec` lane, after
  `reject`, pending on `embedded_at IS NOT NULL AND scene_p IS NULL` (revision
  0019, `idx_pend_scene`). `pad bg --scene` still refits and rescores all.
* **A refit is not the old head.** On 48,151 already-scored rows the frozen
  head against the stored score: mean |d| 0.029, p99 0.226, and **1,060 rows
  on the other side of 0.5, 2.2% [2.1%, 2.3%]**; the scene share reads 0.214
  against 0.227. The 7.2M stored scores were left as they are, so old and new
  rows differ by that much at the cut. Rescoring them is two writes a row on
  `images` for a 2% edge, and was not done.
* **Rate**: the runner standalone, three calls, 60,000 rows in 122 s = **493
  rows/s**, no card (a matmul and two writes a row), so the backlog is ~57
  minutes. Selection 41 ms for 20,000 ids, an index-only scan of
  `idx_pend_scene`. No pending row lacked a vector; one that does is handed
  back to `embed-image`.
* **What it adds to `caption-qwen3-vl`**: 21.1% of the first 60,000 scored
  are scenes, so ~0.36M rows before the gate, ~1.3 days at 193 img/min.
* **In the pipeline**: eight 20,000-row chunks 01:23:08-01:26:16, 140,000
  rows in 188 s = **745 rows/s** with the rest of the `vec` lane caught up
  (above the cold standalone figure), so the backlog is ~35 minutes.
