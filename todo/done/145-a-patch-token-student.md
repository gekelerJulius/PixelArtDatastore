## 145. A captioner that reads SigLIP2's patch tokens, not the pooled vector

* **Status quo** — the prefix student on the pooled vector writes counts and
  relations but sits at 0.734-0.742 on the subject against qwen3-vl's 0.777,
  the same as the noun text, whatever the training set (§ 14ix, § 14iz). On
  the owner's whole-caption cards it lost, 0.33 [0.22, 0.45] of 73 decided:
  it misses small details. The limit is the input, one vector. Captions now
  come from Qwen3-VL-4B at ~318 img/min (§ 14ja).
* **Improvement** — the same Qwen3-0.6B + LoRA decoder, prefixed by a small
  projector over SigLIP2's patch tokens (a 4x4 or 8x8 pool of the grid)
  instead of the pooled vector. This is 139's option 4, the one route to
  facing, counts and lettering a vector cannot hold (the flip is not an axis
  of it, § 14ff). Tokens cannot be stored corpus-wide (a 4x4 grid is 52 GB,
  § 14fi), so the student would run its own SigLIP2 forward inside
  `embed-image` and caption at embed time.
  * **Gate (kill on a sample):** 50k qwen3-vl pairs, ~1-2 h of card,
    checkpointed on the 30-minute clock. The subject on the corpus ruler must
    be within the ±0.042 TOST of the 4B (`bench.judged`, judge
    `qwen3-vl-8b`); level with the pooled student (0.74) kills it.
  * **Then:** 149 whole-caption cards against the 4B, on the bar "not
    measurably worse" (`probes/cheap_teacher.py picks`' rule).
  * **Alternative for facing and counts only:** a small pixel classifier, or
    the vector of the mirrored image beside the original's. Each is a prefix
    tag and needs no captioner (139's ideas).
* **Code ready** — partial: `probes/prefix_caption.py` has the decoder, data
  and eval; the projector and token extraction are new.
* **Time** — ~1 day of work plus 2 h of card for the gate. The prize is
  small now: the 4B writes the scene backlog in ~3 days, so this pays only if
  the corpus keeps growing at today's rate, or if the generator wants facing
  and counts.

**Done 2026-10-16** — killed on the gate (§ 14jc). The decoder was trained on the same 50k pairs with SigLIP2's 27x27 grid pooled to 9x9 (81 tokens) after the 8 pooled-vector tokens. On the subject it scores 0.718 [0.678, 0.755], -0.057 [-0.097, -0.016] against the 4B on the ±0.042 bar and -0.016 [-0.049, +0.018] against the pooled student, so it is level with the pooled student, which is the kill line. Held loss is 0.926 against 0.937. Words and chip deck are level; counts are +0.034. The VLM's subject is not in SigLIP2's tokens in a form a 0.6B decoder takes from 50k pairs.
