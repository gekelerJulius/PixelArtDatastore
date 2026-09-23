# § 14f. The captioner was running a third of it on the CPU (2026-09-04)


`pad caption qwen3-vl` had settled at **85.0 img/min** (340 rows in 240s,
measured against the live pass). `print_timing` said where it went: prompt eval
0.2-0.5s at ~1100 tok/s, then **decode at 12.5-17.2 tok/s per slot**, which is
80-85% of every request. Four slots were busy at every sample, so the client
was not the bottleneck - but the card was at **45% util and 135W of a 200W
cap**, and `llama-server` was burning 230% CPU while it generated. A dense 8B
Q8_0 fully resident on a 4070 (504 GB/s over 8.3GB of weights) should step in
~17ms; 62ms says a third of the layers were being read out of host RAM.

The cause was the `qwen3-vl` entry in `llama-swap.yaml` deliberately omitting
`-ngl`, inherited from `qwen-heavy` - where it is right, because that model
genuinely does not fit. This one does. Three changes, one restart:

* **`-ngl 99`.** llama.cpp's auto-fit was leaving layers on the CPU rather than
  filling the card.
* **`-c 16384` -> `-c 8192`.** The log's own `n_tokens = 281-564` per release
  is the whole request; with `kv_unified` and 4 slots, the other 15.5k of KV
  was VRAM that layers could have had.
* **`--cache-ram 0`.** 12,760 of 17,545 requests logged *"making room for
  prompt cache entry, removing oldest entry"* at 20-36 MiB a time. The cache
  can never hit here: every request carries a different image, and the slot
  selector's own `f_sim_best` was 0.29-0.48 - that is the shared prompt text
  and nothing else.

| | before | after |
|---|---|---|
| decode, per slot | 12.5-17.2 tok/s | **35-38 tok/s** |
| prompt eval | ~1100 tok/s | ~1900 tok/s |
| GPU util / power | 45% / 135W | **95% / 191W** |
| prompt-cache evictions | 73% of requests | 0 |
| **end to end** | **85.0 img/min** | **200.0 img/min** |

800 rows in 240s. **2.35x**, and it took the remaining 67,467 `reddit:PixelArt`
rows from 13.2h to **5.6h**. Nothing in `pad` changed; the whole of it was
three flags in another repo. VRAM after: 10.1GB of 12.28GB, no OOM.

The generalisation is the cheap part: **read `print_timing` against the card's
power draw before believing a rate.** 45% util on a stage that owns the GPU is
not "the model is slow", it is work happening somewhere else. Both the `-ngl`
comment and § 2's copy of it were wrong for this model for as long as it has
been running.
