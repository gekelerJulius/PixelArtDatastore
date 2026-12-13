# 203. One network for L4 and L2 (scale-wise AR)

* **Status quo** - L4 (4 px layout) and L2 (2 px cells) are separate 29.7M nets with the same D, depth and heads.
  G9 (2 px -> 1 px) is at the floor given the right cells. One AR over 1 px cannot keep global attention: 1.5
  s/sample a train step with hybrid attention (`flex_bench.py`).
* **Improvement** - one net with a scale embedding, trained on both levels, as in VAR's next-scale prediction. L2
  reads L4's knowledge of layout, and there is one model to ship. Yardstick: at equal total train time against the
  two nets, the chain's clip_fd32 and struct.
* **Code ready** - no. It needs todo/202 first.
* **Time** - ~2 h on top of 202, then a retrain warm-started from L4. Only if 202 is done and the two-net chain has
  stalled.
