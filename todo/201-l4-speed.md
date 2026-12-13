# 201. L4/L2 step speed: compile, and skip the blocks outside the scene

* **Status quo** - L4 trains at 0.84 s/step, batch 16, 4,096 tokens, eager mode. The card is at 98-100% and
  194 W of 200, so compute is the limit, not input. Blocks outside a scene smaller than the 256 window are computed
  and then masked.
* **Improvement** - `torch.compile` on the block stack, then packing or skipping the out-of-scene blocks.
  Yardstick: s/step and samples/s at the same loss on 50 steps, and the logits bit-close to eager on one batch.
* **Code ready** - no. A `speed` mode in `l4_ar.py` on synthetic tokens needs no data.pkl.
* **Time** - 30 min of code and a 5-min card bench, run at the restart todo/199 needs and never beside the trainer.

### Bench (queue38, 2026-11-14, `scratchpad/l4_speed.py`, synthetic batch 16, steps 10-30)

| arm | s/step | peak |
|---|---|---|
| eager, ckpt | 0.744 | 3.0 GB |
| compiled, ckpt | **0.609** | 3.1 GB |
| eager / compiled, no ckpt | out of memory | 12 GB |

- **Compile is -18% per step at the same memory.** It is adopted at the todo/199 restart, behind a COMPILE flag in
  `l4_ar.py`, after checking the logits against eager on one batch.
- **Checkpointing cannot go at batch 16.** Its recompute is the price of the batch.
- **DINOv3's REPA forward is 0.024 s a batch, 3% of a step.** Caching its features would not pay.
- What is left is skipping the out-of-scene blocks, which is worth the share of padding in a batch. Measure that
  share on data v2 before writing it.
