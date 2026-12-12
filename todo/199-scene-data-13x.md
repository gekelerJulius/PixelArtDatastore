# 199. Scene data: the 1.95M lossless scenes the generator does not see

Context: [coarse-to-fine.md](../docs/generation/palette-index/coarse-to-fine.md), "Step back while L4 REPA trains".

* **Status quo** - L4/L2 train on 146,073 scenes: gated, lossless, live, 128-512 px, with a qwen3-vl caption *and*
  taste >= 3. The same gate without caption or taste is **1,952,705** scenes, plus **686,734** lossless ones over
  512 px that the cap drops, although big scenes are the goal. 1.15M had no taste score only because `pad pref-deck`
  had not run since they were embedded (running 2026-11-14). L4 had seen ~2 epochs by step 18k, so data binds about
  a tenth of the way into a 72 h run.
* **Improvement** - a data v2:
  - every gated lossless scene, with taste as the condition `geo` already carries rather than a cut;
  - uncaptioned rows through the caption-dropped path that cfg already trains;
  - 256 windows from the >512 scenes, with the window's place in `geo`;
  - sampling balanced over the 64 SigLIP2 clusters (`scratchpad/sig_k64.npy`), so recolour and copy families do
    not over-weight a cluster.

  Yardstick: at equal train time from the same checkpoint, held-out CE on the *old* held-out split, and clip_fd32,
  sig_var and sig_clusters on the bench.
* **Code ready** - partial. `pad/gen/data.rows` is the query (drop the caption join and the taste cut, add a
  window sampler). Decoding 2M rows into one pickle does not fit (146k is 10 GB), so v2 stores 256 windows as
  uint8 token maps (4,096 B each, ~10 GB for 2.6M windows) in a memmap.
* **Time** - ~2 h of code and ~1 h of CPU to build. The train is a restart of L4, so it lands with todo/201's speed
  bench.
