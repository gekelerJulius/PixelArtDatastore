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

**Done 2026-10-16** — killed. A Qwen3-VL-2B Q8 draft (`--spec-type draft-simple`, which `-md` alone does not turn on) is **0.45x** the plain 4B at n-max 3 (159.0 against 354.4 img/min) and 0.27x at n-max 8. It accepts 7.2% and 2.7% of its drafted tokens, because the draft reads text only and never sees the image. `ngram-mod` drafts on 23 of 547 captions and is 0.99x. Speed here would need a draft that reads the image (an MTP or EAGLE head), and that is a training project, not a config change (§ 14jb).
