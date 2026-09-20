## 7. CapFilt round two: fine-tune the captioner

* **Status quo** — the captioner nearly every image has is an out-of-domain
  model nobody trained here.
* **Improvement** — mine (image, caption) pairs with the sharpened filter and
  fine-tune Florence-2; yardstick subj@12 on `opus` against the model it
  replaces. Never point it at `hf:opengameart`, where 40% has no subject a
  human can name (§ 2c).
* **Code ready** — no training script.
* **Time** — days of card per round.
