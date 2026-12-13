# § 14jc. A prefix student on SigLIP2's 9x9 patch grid is no better on the subject than the pooled one: -0.057 [-0.097, -0.016] against the 4B on a ±0.042 bar and -0.016 [-0.049, +0.018] against the pooled student (546 rows), held loss 0.926 against 0.937, at 0.68x its rate (2026-10-16)

todo/145. § 14iz traced the pooled student's 0.734 subject to its input, a
single vector. This test gives the same decoder the patch grid instead.
`probes/prefix_caption.py patch`.

## What ran

* **Tokens:** SigLIP2 so400m's `last_hidden_state`, a 27x27 grid
  average-pooled 3x3 to 9x9 (81 tokens of 1152), in fp16 for each split.
  * The pooled output agrees with the stored `emb_image` at p1 cos 0.9991,
    so the forward is the stored one.
  * Extraction of the 50k train split took 843 s.
* **Student:** Qwen3-0.6B + LoRA, the same 50k `qwen3-vl` pairs, steps and
  seed as the pooled `qwen3-vl-prefix` (§ 14ix).
  * The input is the 8 pooled-vector prefix tokens followed by the 81 patch
    tokens, the patch tokens through `LayerNorm -> 1152x2048 -> GELU -> d`.
  * 6,250 steps at 0.295 s/step, card 98%, 11.4 GB.
* **Ruler:** the 546 corpus rows, judged by `bench.judged` with
  `qwen3-vl-8b`, seed 139, the same ruler as § 14ja.

| text | held loss | img/min (gen) | subject [95%] | against the 4B | against the pooled student |
|---|---|---|---|---|---|
| qwen3-vl-4b (teacher) | | ~318 (soak) | 0.775 [0.737, 0.809] | | |
| pooled prefix | 0.937 | 2,343 | 0.734 [0.695, 0.771] | | |
| **patch grid** | **0.926** | 1,583 | **0.718 [0.678, 0.755]** | **-0.057 [-0.097, -0.016]** | -0.016 [-0.049, +0.018] |
| text only (no image) | 1.112 | 3,109 | 0.689 [0.648, 0.727] | | |

## Result

* **The gate fails.** The patch student loses to the 4B: -0.057 is outside
  the ±0.042 TOST, and the whole interval sits below zero.
* **The grid buys nothing on the subject.** Against the pooled student the
  interval is [-0.049, +0.018], and the upper bound is under half of the
  0.042 bar. The patch grid does not raise the subject by as much as half the
  margin the teacher has over the noun text.
* **The written words are mostly level.** These are micro-F1 against the
  teacher on 2,000 held rows.

  | word class | patch | pooled |
  |---|---|---|
  | verbs | 0.607 | 0.606 |
  | prepositions | 0.697 | 0.704 |
  | nouns | 0.468 | 0.468 |
  | counts | 0.377 | 0.343 |

  Counts are the only class that moves.
* **The chip deck is level.** Ordered right on 0.545 [0.536, 0.555] of
  36,985 pairs, against 0.546 [0.537, 0.555].
* **Held loss is level.** It drops 0.011, against the 0.174 that separates
  text-only from pooled.

So the cap is not one vector against 81 tokens. The decoder learns to write
`qwen3-vl`'s style from SigLIP2's representation, and the subject that the
VLM reads off the pixels is not in that representation at a form a 0.6B
decoder on 50k pairs can use. § 14iz's 18x data did not move the subject
either (+0.005).

## Decides

Entry 145 is closed. A cheaper captioner than the 4B would need either an
encoder trained for captioning (a VLM's own vision tower) or a larger
decoder, and either is a smaller VLM, which § 14ja already measured: the 2B
is -0.070. The scene backlog stays with the 4B.

The probe keeps the `tokens` and `patch` commands and `pool_grid`, so the
result can be reproduced.
