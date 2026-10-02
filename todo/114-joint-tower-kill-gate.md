## 114. Joint image+text tower training, killed or kept by one alternating step

* **Status quo** - each tower has been tuned with the other frozen, and both
  land at the same deck level: image tower 0.859 MLP, +0.004 [-0.002, +0.011]
  over the stored vector (§ 14fv run 2); text tower 0.854 zero-shot (§ 14gf).
  A joint run moves the image tower, so it means a re-embed of 7.9M images
  (~36h of card at 61.5 img/s) into a second ~18 GB table, because a tuned
  image tower costs variant mAP -0.045 and cannot replace `emb_image`.
* **Improvement** - a joint optimum the two one-sided runs cannot reach.
  **Yardstick (kill-gate, no re-embed):** one alternating step. Retrain
  110's text-tower LoRA against `emb_pixel_content2`'s image vectors, which
  are already embedded for the 50k labelled rows and the deck, then score
  the deck zero-shot as § 14gf does, paired against `pixel_nouns` on the
  stored vectors. **Kill** unless overall pair AUC beats 0.854 by >= +0.02
  with its lower bound above zero. The full joint run is booked only on a
  pass.
* **Code ready** - mostly. `finetune.train_nouns` (entry 110) and the
  `pixel_content2` vectors exist; `train_nouns` reads its image vectors twice
  (the npz's `X` and `suspects.vectors` for the caption rows); both have to
  come from that tower instead of `emb_image`, about 10 lines.
* **Time** - ~1h of card plus 30 min of code. Run only after 113 says
  open-vocab tags are worth having, since a joint run serves nothing else.
