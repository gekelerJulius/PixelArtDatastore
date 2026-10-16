## 146. Distil Qwen3-VL-2B on the 4B's captions

* **Status quo** — the 2B base is 2.0x the 8B (483 img/min) but -0.070
  [-0.110, -0.031] on the subject, past the ±0.042 bar (§ 14ja). The 4B now
  writes the scene backlog at ~318 img/min.
* **Improvement** — a LoRA on Qwen3-VL-2B over ~50k of the 4B's (or the 8B's
  stored) scene captions, then GGUF for llama-swap. Draw the training rows by
  a k-centre pass over uncaptioned vectors (`dupes.topk_sim`) rather than
  md5 order, so the teacher's captions land where the store knows least (139's
  idea). Yardsticks, in order:
  * the subject on the corpus ruler within ±0.042 of the 4B (TOST, judge
    `qwen3-vl-8b`);
  * the rate in the production harness (`probes/cheap_teacher.py gen`);
  * 149 whole-caption cards, "not measurably worse".
* **Code ready** — no: a VLM LoRA trainer (transformers + peft) and a
  GGUF re-export with the mmproj are new.
* **Time** — ~1 day of work, ~4-6 h of card. Worth ~1.5x the 4B's rate on
  what scene captioning is left; below 146's bar if the backlog is gone
  before it is ready, so read `./status.py`'s `caption-qwen3-vl` eta first.

**Gate read 2026-10-17, not booked.** `./status.py` puts `caption-qwen3-vl` at 350,985 pending, 26 h at the pipeline's 222/min. The student is ready in ~1 day of work plus 4-6 h of card with the pipeline stopped, so the backlog is gone, or nearly gone, before the student exists. After that the stage serves only arrivals. The heaviest day of scene arrivals last week was 209,940 (10-15), and the 4B's soak rate of 318.5 img/min is 458k a day, so a 1.5x on arrivals buys idle card. Two things the 2B would not touch:
* `artist-focus`'s 5.28M rows on the same lane (stays on the 4B, todo/done/144);
* the third yardstick's 149 owner cards (this entry is not label-free).

Re-open if `caption-qwen3-vl`'s pending set stays above a day of the 4B (~450k) for a week, or if the corpus's scene arrivals pass that rate.
