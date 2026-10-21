## 164. If no objective moves detail: LoRA rank and the last blocks

* **Status quo** - rank-64 LoRA on frozen Iris-3B, plateaued at eval loss
  0.0408 (§ 14jx). The base prior is photographic and smooth; a low-rank
  update may not be able to override it at 1-art-pixel frequencies.
* **Improvement** - run only after 160 and 163 fail or plateau: rank 256,
  and a second arm unfreezing the final DiT blocks + unpatchify layer
  (where per-art-pixel detail inside a 16 px patch is produced), with 160's
  best loss on. Yardstick: eval loss below 0.0408 *and* edge p50 up; if eval
  loss drops without detail, capacity was not the limit.
* **Code ready** - rank is a constant; unfreezing needs a param-group list
  and a memory check (1.64 img/s at 512² under full checkpointing, § 14jr).
* **Time** - 2 h of card per arm + bench; the memory check is 10 min.

**2026-10-21: demoted.** chain-r's ladder closes on real inputs (gap -0.0009
at t = 0.02), so the network is not short of capacity where the loss can see it.
