## 112. Blend the noun head with `pixel_nouns`' zero-shot score on the 2,000 nouns

* **Status quo** - on the deck's train nouns, entry 101's P(yes) head reads
  0.876 and `pixel_nouns` zero-shot reads 0.872, -0.004 [-0.021, +0.016]
  (§ 14gf). They reach the same score by different fits: one per-noun
  linear head on 45k rows, and one shared text tower prior.
* **Improvement** - score = a·z(head logit) + (1-a)·z(s·cos + b), where z
  standardises each noun's column on the labelled rows. Pick a in
  {0, .25, .5, .75, 1} on the held tenth of `content_distill-data.npz`
  (`train_nouns`' early-stopping slice), by AUC against P(yes) > 0.5. Read
  the deck once, at that a. Never pick a on the deck.
  **Yardstick:** same-noun pair AUC on the deck's train nouns, blend - head,
  paired bootstrap at seed 0. Adopt if the lower bound > 0.
  **Expect little:** both are linear readouts of the same stored vector, so a
  blend is itself a linear head. It can only win as a regulariser, where the
  text prior steadies a head fit on few positives. § 14fv puts the vector's
  ceiling near the MLP's 0.855 overall. The value is in the rare nouns, so
  also print the gain split by the noun's positive count in the 45k.
* **Code ready** - no. `textnouns` already builds both score matrices
  (`Z["head"]`, `Z[name]`) on the deck rows. About 30 lines.
* **Time** - ~1h of work, CPU only, stored vectors.

**Done 2026-10-02 (docs/measured/embedder.md § 14gl): not adopted.** a=0.25
won on held rows (+0.026 macro AUC against the teacher) and reads +0.005
[-0.008, +0.020] on the deck. The rare-noun half (113 pairs) has zero-shot
ahead of the head by +0.113 [+0.000, +0.254]; only a deck dealt toward rare
nouns would settle it.
