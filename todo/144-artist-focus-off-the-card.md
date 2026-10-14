## 144. `artist-focus` without `attrs` behind it, and off the VLM

* **Status quo** — `artist-focus` holds 1,885,118 gated rows (562,190
  scene), one qwen3-vl text call per distinct post text (§ 14iy). It reads no
  image. Its readers are `attrs`' prompt (gone with 141), `align`'s `artist`
  source, and the embedder fine-tune's pairs (`finetune.py`). These are the
  artist's own words, the best-ranked source here. Its pending clause waits
  on the tagger (`cap_wd_at`), and its comment keeps it "ahead of attrs".
  Its rate over the backlog's distinct texts has not been measured.
* **Improvement** — in order:
  1. Count the distinct texts over `FOCUS_MIN` in the backlog and read the
     stage's calls/min, which gives its card time. If that is under a day,
     stop here and only rewrite the predicate and comment after 141/143.
  2. If it is days: a small text model (Qwen3-0.6B/1.7B, on the CPU cores
     8-19 or the box worker) on 300 distinct texts against the qwen3-vl
     answers. Yardstick: the extracted subject is the same (`bench.judged`
     text judge) within ±0.05, and the empty-vs-non-empty agreement interval
     is clear of 0.9.
* **Code ready** — 1 is SQL. For 2, `attrs.ask` takes a model name and
  llama-swap serves text models.
* **Time** — 1 is 15 minutes. 2 is ~2 h of work, no card.
