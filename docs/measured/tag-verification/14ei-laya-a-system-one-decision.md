## 14ei. Laya, a System One decision model, on the negative control - and Laya Vision on `human_medium`

TODO entry 85's kill-gate, both halves, on the card for about twenty minutes
and no labels bought. `probes/layaprobe.py` and `probes/layavisionprobe.py`.

**The text checkpoint is a real verifier.** `convaiinnovations/laya`
(ModernBERT-large 421M + decision head, Apache 2.0) asked one `noul` per word -
*"The image this text describes contains a %s."* - over the four instruments of
`verify.INSTRUMENTS` as one block of state, on the same pairs as every other
scorer:

| draw | scorer | AUC | 95% CI | pairs | dec | acc |
|---|---|---|---|---|---|---|
| opus | **laya** | **0.8300** | [0.782, 0.874] | 137 | 1.000 | 0.854 |
| opus | agree | 0.7362 | [0.693, 0.781] | 137 | 0.489 | 0.985 |
| opus | cosine | 0.9050 | [0.877, 0.931] | 200 | 1.000 | 0.950 |
| tags | **laya** | **0.6317** | [0.580, 0.685] | 200 | 1.000 | 0.645 |
| tags | agree | 0.5885 | [0.551, 0.628] | 200 | 0.330 | 0.773 |
| tags | agree:qwen3-vl | 0.5526 | [0.518, 0.596] | 57 | 0.105 | 1.000 |
| tags | freq | 0.5107 | [0.454, 0.564] | 200 | 1.000 | 0.490 |

Laya reads exactly what `agree` reads and beats it on both draws, and the
column that matters is `dec`: `agree` separates a third of the `tags` pairs and
is silent on the rest, Laya separates **every** pair. That is the shape § 14p
says an ensemble wants - the string match is precise (acc 0.773 where it
speaks) and blind everywhere else; the model is the coverage half. It shares an
encoder with nothing in `INSTRUMENTS`.

**And it is worth nothing on top of the six features that are already there.**
Entry 5's logistic over `verify.FEATURES`, out-of-fold and grouped by image,
400 pairs of the `tags` draw: **0.7506 [0.715, 0.782] without Laya, 0.7490
[0.713, 0.781] with it** - a 0.0016 *drop*, well inside a CI that is +-0.034
wide, and its weight does not make the top six. `neighbour` (+0.80), `family`
(+0.66) and `cosine` (+0.45) carry the ensemble, and all three look at the
image. What Laya adds over `agree` is coverage of the *text*, and the vector
features already cover those rows for a better reason. A standalone AUC of
0.6317 against an incumbent's 0.5885 is a real ordering and not a column worth
writing: entry 5 does not have a text-coverage problem.

Rate, pipeline stopped and llama-swap unloaded: **44.5 pairs/s (89
questions/s) on the 4070 at 36% util and 14W** - unbatched, one state per
forward, so the utilisation is the headroom, not the ceiling. On the idle
P-cores (`taskset -c 8-19`, `PAD_DEVICE=cpu`) it is 2.7 pairs/s, which is the
form a gate can run in beside a working pipeline. fp32 on CPU against amp on
the card moved the AUC 0.0008 (0.6317 -> 0.6309), so the cheap arm is not a
different measurement.

**Laya Vision is not worth a column.** `thaitea/laya-vision-smolvlm-256m`
(SmolVLM-256M, frozen vision tower, ~150M trained) asked one `choice` over
`attrs.MEDIA` per image against `images.human_medium`, 591 labelled rows:
**balanced accuracy 0.203** over eight kinds (chance 0.125), accuracy 0.166,
10.6 img/s. It answers "vector or flat illustration" to everything - 56 of 128
pixel-art rows, 61 of 112 line art. Its `noul` *"this image is pixel art"* is
the only signal in it, AUC 0.717, against `medium.py`'s fitted head on the
stored SigLIP2 vector at **0.877 balanced accuracy on five kinds and 0.88-0.95
P(pixel art) held-out-source** (§ 4f). The model is trained on COCO photos and
science diagrams and a 256M tower at 512px sees less of a sprite than the
vector the corpus already stores; nothing about this is a calibration problem
a fine-tune would fix cheaply. The vision arm of entry 85 is closed.

**What this retires.** TODO entry 85 was written against an `attrs` that merged
the caption ensemble into ten closed-vocabulary facets on the card. That half
of `attrs` has been deleted since § 12d (redesign § 8, the 1,991 rows it wrote
live on in `image_facts`): what runs now writes one free-text caption, which is
generation and not a typed decision, and the closed facets that survived are
`medium.py`'s fitted heads on stored vectors. So the swap the entry was ranked
for no longer has a stage to swap, the per-facet confidence it wanted is
already what `image_facts.conf` carries, and the verifier and vision arms are
the two measurements above. The one question this class could still answer for
us is `perspective` - the single field § 12d found a free instrument could not
reproduce - and it needs a deck before it needs a model, because nothing has
ever scored perspective against a human.

**And the class is a poor fit for this corpus, not just these checkpoints.**
What a typed-decision model buys over a fitted head is that the question text
is an *input*, so one model answers questions it was never trained on - which
amortises across many questions with few labels each. We have the opposite
shape: a handful of fixed questions, each with its own `/label` deck, each a
closed label set over features already stored in `emb_image`. That is ordinary
supervised classification, and it is what `medium.py` does - 0.948 AUC
held-out-source on P(pixel art), 0.877 balanced accuracy on the kind head
(§ 4f), against 0.717 and 0.203 for the vision checkpoint above. Training our
own decision model on the stored vectors would re-derive that with more
machinery and nothing to amortise it over. Fine-tuning the tower underneath is
separately measured and lost: § 14cv's LoRA on SigLIP2 is AUC -0.012 [-0.027,
+0.002] on its fold-0 kill-gate, and a tower swap invalidates 1.35M stored
vectors, so it is benchmarked under a new name or not at all. The condition
under which this reverses is narrow and cheap to test: a question SigLIP2's
representation does not encode, which shows up as a fitted head plateauing far
below its ceiling. Neither `medium` head did. Fit the head first; it is the
test.
