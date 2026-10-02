# § 14fv. A content LoRA on SigLIP2's image tower moves entry 101's deck +0.004 [-0.002, +0.010] and costs variant retrieval -0.048 (2026-10-02)

Entry 101's heads cap at 0.854 on the noun chip deck, against 0.889 for the
teacher. § 14fe and the eighth read ruled out the head and the span, which
leaves the vector itself. This section asks whether fine-tuning the image tower
moves that number.

**Run 1** (`pad finetune --content scratchpad/content_distill-data.npz`,
`finetune.train_content`, output `emb_pixel_content`):

* **Model and data:** a LoRA (r16, lr 2e-5, 2,700 steps of 48) on the image
  tower only. Half of each batch is one of 44,983 rows that carry qwen3-vl's
  P(yes) for 2,000 nouns. The other half is one of 64,800 caption-only rows.
* **Caption term:** sigmoid loss against `emb_pixel`'s frozen text tower.
* **Noun term:** BCE of a linear head on P(yes). The head is warm-started on
  the stored vectors (BCE 0.0083) and weighted to the caption loss on the
  first batch.
* **Leash:** § 14bi's leash to the stored SigLIP2 vector, at drift=4.
* **Checkpoint:** early-stopped on held noun BCE, which reached its best at
  step 1750.
* **Time:** about 2h of card.

The validation trail is below. Held noun BCE improved by 3%. The caption→tag
AUC fell 0.009 from its untrained value, so the tower learned the head's
coordinates and not the text tower's.

```
step     capAUC  tagAUC  held noun BCE
   0     0.9958  0.9252  0.01036
 500     0.9953  0.9272  0.01088
1000     0.9941  0.9205  0.01028
1750     0.9930  0.9166  0.01005   <- kept
2500     0.9931  0.9177  0.01014
```

**Gate** (`probes/content_distill.py tower pixel_content`). Fresh heads are fit
on the 50k rows re-embedded through each tower and scored on the 15,627
same-noun pairs. Intervals are paired bootstraps over images.

```
lin/full   0.848 [0.821, 0.875]     mlp/full   0.854 [0.827, 0.880]
lin/tuned  0.851 [0.823, 0.876]     mlp/tuned  0.858 [0.831, 0.884]
lin tuned - full  +0.002 [-0.005, +0.009]
mlp tuned - full  +0.004 [-0.002, +0.010]
```

The upper bound of +0.010 is under a third of the 0.035 left to the teacher,
so the fine-tune does not close the gap.

**Retrieval** (`probes/visreg_eval.py embed:pixel_content`, mAP, SigLIP2 →
tuned). "Both" is the two vectors concatenated.

```
authors   0.247 -> 0.251  +0.004 [+0.001, +0.006]   both +0.005
variants  0.858 -> 0.810  -0.048 [-0.054, -0.042]   both -0.022
frames    0.888 -> 0.892  +0.004 [+0.001, +0.008]   both +0.003
```

Variant retrieval loses about five points at the leash that § 14bi measured as
safe for tags. That rules run 1 out as a replacement for `emb_image`, even
before the cost of re-embedding 7.9M images.

**Run 2** (`--noun-text probes/content_vocab.json`, `emb_pixel_content2`) is
run 1 plus one term. Each noun's P(yes) also goes through the frozen text
tower, as SigLIP's sigmoid(scale·cos(image, text(noun)) + bias). The scale and
bias are warm-started at 46.2 and -8.85, and the term is weighted to the
caption loss. This puts noun content into the shared image-text space rather
than into a private head. At the time of writing it is training. Its gate and
retrieval run in `scratchpad/content_ft2_chain.sh` and will be added here.

**Not tried: realigning the text tower.** That would freeze the image side and
tune the text tower instead. It needs no re-embed, but it adds no information
to the image vector. Entry 101's gate reads the image vector, so it could not
measure the change, and a separate text→noun zero-shot yardstick would be
needed. If run 2 is also flat, the vector is not where the gap lives either.
