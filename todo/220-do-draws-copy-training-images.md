# 220. Do the one model's draws copy training images?

Owner 2026-12-16: noted for later, not booked. The question came up while choosing eval metrics: paired metrics
(PSNR, SSIM, LPIPS) against a draw's own training image are a narrow form of the standard memorisation test, which
looks for a draw's nearest neighbour in the whole training set (Carlini et al. 2023, Somepalli et al. 2023).

* **Status quo** - Nothing checks whether a draw reproduces a training image. Since 2026-12-16 the one3 evals log
  `train_<group>_ce` on 256 fixed training rows (`one3.train_bench`) beside `held_<group>_ce`, so a widening
  train-held gap now shows in the metrics. That is a loss read, not a check on the draws. By 2160 train-min,
  `one3_pyr13_colab/lr_x04_tail` had seen at most about 12.0M rows (about 188k steps at an effective batch of 64 or
  less) of 9,773,600 training rows: about 1.2 passes at most, over a corpus deduplicated by `dupe_edges`.
  Memorisation is unlikely at that point.
* **Improvement** - A copy test on a checkpoint:
  * Draw 512 images from training captions at the eval's draw settings.
  * Find each draw's nearest training rows by the data's own SigLIP2 vectors (`sig.npy`, chunked matmul on the
    card). Then confirm the top 8 candidates pixel by pixel on the palette-index maps, since SigLIP measures meaning,
    not copying.
  * Yardstick: compare the draws' nearest-neighbour similarity with the same read for 512 held reals (the
    real-vs-real floor, rule 1 in [learnings.md](../docs/generation/learnings.md)). A copy problem is draws sitting
    above that floor, quoted with a one-sided bound. Also quote the share of exact or near-exact map matches, with a
    95% upper bound.
* **Code ready** - partial. `one3.read` draws from captions, and `dupes.vectors` + `topk_sim` do the
  nearest-neighbour search. The probe itself (`probes/palette/one3_copy_test.py`) is not written.
* **Time** - about 1 h of code, then about 30 min of card per checkpoint.

When to run it:

1. Once on the 60 h run's `best.pt`, as a baseline, if a card is free after it ends.
2. When `train_pix_ce` pulls away from `held_pix_ce` across evals. The level of the gap is not the signal, because
   the pool and the held split need not mix alike (`probes/palette/arlink_train_held_gap.py` read a gap from the mix
   alone). A gap that keeps widening is.
3. Before any run planned for several passes over the data, or on a smaller subset.
