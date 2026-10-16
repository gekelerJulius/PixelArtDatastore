## 7. CapFilt round two: fine-tune the captioner

* **Status quo** — the captioner nearly every image has is an out-of-domain
  model nobody trained here.
* **Improvement** — mine (image, caption) pairs with the sharpened filter and
  fine-tune Florence-2; yardstick subj@12 on `opus` against the model it
  replaces. Never point it at `hf:opengameart`, where 40% has no subject a
  human can name (§ 2c).
* **Code ready** — no training script.
* **Time** — days of card per round.

**Done 2026-10-17** — superseded, not run. Florence-2 left the pipeline with `attrs` (todo/done/142, § 14iy), so there is no Florence-2 captioner to fine-tune. The captioner nearly every image gets now is `qwen3-vl` (Qwen3-VL-4B, § 14ja). Fine-tuning a captioner here is entry 146: a 2B student on the 4B's captions, with subject@12 on the corpus ruler as its yardstick.
