## 110. A text tower that scores any noun, tuned on qwen3-vl's P(yes)

* **Status quo** - entry 101's heads score only the 2,000 nouns they were
  fit on: 0.849 lin / 0.855 MLP same-noun pair AUC on the chip deck, ceiling
  qwen3-vl's 0.889. A noun outside the vocabulary (the typed ones: ogre,
  milkshake, corpse) has one scorer, zero-shot cosine to SigLIP2's text
  vector of "pixel art of a <noun>", and it reads the deck at **0.630**. Two
  image-tower LoRAs on the same labels were flat (§ 14fv), so the image
  vector is not where to spend card.
* **Improvement** - LoRA on `emb_pixel`'s *text* tower
  (`finetune.train_nouns`), image tower frozen, so the stored vectors are the
  image side and no re-embed follows. Loss: BCE of sigmoid(s*cos + b) against
  P(yes) on the 50k labelled rows, plus SigLIP's caption loss on stored
  vectors as the leash. The vocabulary is split by md5 of the noun
  (`finetune.noun_split`): 1,385 train, 200 select (early stopping on
  held-row BCE), **415 test that are never a noun target**.
  **Yardstick:** zero-shot same-noun pair AUC on the deck's *test* nouns,
  paired against `pixel`'s and siglip2's text towers; adopted for open-vocab
  scoring if the lower bound is above 0. On train nouns, the distance to the
  vlm head fit on them says how much of a head a text vector can replace.
  Floor: validate()'s tag AUC no more than 0.01 under step 0.
* **Code ready** - yes: `finetune.train_nouns`, registry name `pixel_nouns`,
  `probes/content_distill.py textnouns` (trains if missing, then gates).
* **Time** - 64 minutes of card for 2,000 steps (1.9 s each, text forwards
  plus validation), and 2 more for the gate.

The test nouns still occur inside the caption term's texts, as any word
outside the vocabulary would in use; what they never get is a P(yes) target.

**2026-10-02 - run and gate (§ 14gf).** The kept checkpoint is step 1250.
Held BCE on the 200 selection nouns, which got no gradient, went
0.0345 -> 0.0150. Tag AUC 0.931 and caption AUC 0.995 did not move.
Same-noun pairs on the deck, zero-shot on stored vectors:

* **test nouns** (never a target, 56 on the deck): **0.804**, against
  `pixel`'s 0.546: +0.258 [+0.194, +0.333]. Against the P(yes) head fit on
  those nouns: -0.025 [-0.061, +0.010].
* **train nouns:** 0.872, level with the head (-0.004 [-0.021, +0.016]).
* **overall:** 0.854, against the head's 0.841: +0.013 [-0.005, +0.032].

The gate passes. A noun outside the vocabulary now scores about as well as a
trained head, with no re-embed and no per-noun fit. The 0.035 gap to
qwen3-vl is unchanged.

**Left:** the owner's call on what reads `emb_pixel_nouns`. The options are
`pad search`'s text side, the content tags for nouns beyond the 2,000, or
both. It is a separate name from `pixel`, so `align` and every stored
threshold are untouched until then.

**2026-10-04 - closed: both.** The owner's call was search and the content
tags, and both had landed with entries 111 and 113 (commit `77c154b`):
`embed.search` on `emb_image` encodes the query with `pixel_nouns`' text tower,
and a noun outside the 2,000 is that search with a top-k rather than a stored
`probe:pixel_nouns` fact, because the crossing differs per noun (§ 14gm). Every
other `query_text` caller keeps siglip2, so `align` and its thresholds are
untouched.
