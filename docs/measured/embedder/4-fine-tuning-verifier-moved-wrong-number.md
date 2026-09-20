# § 4. Fine-tuning the verifier: it moved the wrong number (2026-09-02)


One LoRA epoch over the 194,937 pairs (r=16, both towers' attention, 8.0M of
1.14B params, SigLIP's own sigmoid loss, batch 48 at 6.5 GiB, 4,061 steps,
~4s/step, 4.5h on the 4070). Held out: pixelgpt's own test and validation
splits plus all of knownworld (`finetune.HELD_OUT`), 2,142 images.

Coarse grain improved a lot. Fine grain regressed. Crossing the two runs'
towers says which side moved — off-manifold, so a diagnostic and not a
deployable configuration. Tag AUC over 9,557 held-out wd-tagger pairs banded to
0.5–20% document frequency, cluster-bootstrapped by image:

| img tower | txt tower | tag AUC | Δ vs base (95% CI) | cap AUC pgpt / kw |
|---|---|---|---|---|
| siglip2 | siglip2 | 0.6247 | — | 0.9609 / 0.9739 |
| siglip2 | **pixel** | 0.6226 | −0.0021 [−0.0055, +0.0012] | 0.9885 / 0.9880 |
| pixel | siglip2 | 0.6110 | −0.0136 [−0.0193, −0.0080] | 0.9965 / 0.9810 |
| pixel | pixel | 0.6065 | −0.0180 [−0.0244, −0.0115] | 0.9984 / 0.9915 |

Retrieval (`pad bench embed`) also improved: cat@1 0.188 → 0.230, cat-mAP 0.250
→ 0.291, fam@1 0.314 → 0.358, fam-mAP 0.398 → 0.417. The concatenation
`siglip2+pixel` beat both on every retrieval metric (fam-mAP 0.429).

**The whole regression is the image tower.** The adapted text tower is
indistinguishable from base on fine grain while carrying most of the caption
gain; the adapted image tower loses fine grain with or without it. The same
crossing on the smaller attrs-facet set agrees and is larger there: 0.7970
base, 0.8076 adapted-text, 0.7174 adapted-image. Sizes disagree (−0.018 vs
−0.070) because wd-tagger's labels are bad and label noise pulls every AUC
toward 0.5 — **read the wd-tagger figures as floors.**

**Why the image tower.** The loss says: make images whose texts are similar
have similar embeddings. 80% of the pairs are titles, lift 0.023, and a title
names the pack or the post rather than the object — so the image tower
reorganised toward pack-and-genre identity, which is exactly what `cat@1`
rewards and what single-tag AUC punishes. The text tower had an easy win
available (map this corpus's phrasing into an already-rich image space); the
image tower had none, because any movement destroys detail nothing in the loss
pays it to keep. General form: **when the supervision is coarser and noisier
than the representation you already have, adapting the encoder you depend on
can only cost you.** The null table in §3 predicted this before the run.

**So the next run is `pad finetune --freeze-image`**, which adapts the text
tower only. `emb_image` stores image vectors, so freezing that tower means no
re-embed of 694k, no invalidated vectors, and no image-to-image threshold to
recalibrate (`dupes`, `outliers`, `groups.sheetness` never see it). Measured
ceiling: caption AUC ~0.989 with tag AUC flat. Unfreezing the image tower needs
fine-grained supervision that does not exist yet (§2).

**Note the score scale shifts even where the fine-tune wins** — right-caption
cos 0.111 → 0.205, wrong 0.010 → 0.033. `align.GATE` and every threshold
calibrated against siglip2 must be recalibrated, never inherited.
