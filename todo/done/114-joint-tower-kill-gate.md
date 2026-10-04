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

**Weakened 2026-10-02.** § 14gg found no sign that the stored image vector is
what the head lacks: on the 189 cards qwen3-vl was asked about, the gap is
+0.016 [-0.011, +0.044], and the teacher-only and head-only disagreements
split about evenly. § 14gl's blend of the head with the tuned text tower
moved the deck +0.005 [-0.008, +0.020]. Neither rules a joint optimum out,
but both say the +0.02 this gate asks for is unlikely. Run it only when the
card is free for an hour anyway.

**Killed 2026-10-04 (§ 14gw).** The alternating step ties: the text tower
retrained on `pixel_content2`'s vectors reads the deck at 0.865, +0.001
[-0.011, +0.011] over `pixel_nouns` on the same, grown deck (25,895 pairs).
The upper bound is half the +0.02 bar. Its held BCE was 4.8% lower than
§ 14gf's and the deck did not move. The full joint run is not booked.
