## 147. Speculative decoding on the `qwen3-vl` entry

* **Status quo** — the 4B spends its time in batched decode: 465 s of slot
  time against 62 s of prompt eval on the 547-row run, and halving the bits
  bought nothing (§ 14ja). Captions are ~23 words of short, predictable
  text.
* **Improvement** — llama.cpp's draft model (`-md`, a Qwen3-0.6B or the
  2B's text half sharing the tokenizer) on the `qwen3-vl` entry. Output is
  identical by construction under greedy sampling, so the yardstick is the
  rate alone: img/min and card utilisation on the 547-row ruler
  (`probes/cheap_teacher.py gen`), and a 20,000-row soak before adoption,
  vision path, -np 6. Check first that the build supports a draft model
  beside `--mmproj` and with `-np 6 --kv-unified`; batched decode gains
  less from drafting than single-stream, so a rate under 1.15x closes it.
* **Code ready** — config only (`/home/juli/llm/llama-swap.yaml`), plus a
  draft GGUF.
* **Time** — ~1 h of work, ~15 min of card for the ruler, 1 h for the soak.
