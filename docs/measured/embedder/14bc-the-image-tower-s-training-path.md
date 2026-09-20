# § 14bc. The image tower's training path, and the two things the sampler had to be told (2026-09-08)


`finetune.train_image` is entry 1's other half: LoRA over the vision tower,
supervised by `variants` families rather than by (image, text) pairs. It reuses
`train()`'s LoRA, its gradient-checkpointing incantation (both halves of which
are load-bearing on a 12GB card) and its two-AUC validator; what is new is the
sampler, the loss and the selection rule. Three of those four were decided by a
measurement rather than by taste.

**The pairs.** 66,741 from families above the ink floor, over 96,476 distinct
images - against 194,937 for the text run, and free. `variants` proves `copy`
and `recolour` exactly, so unlike the text pairs there is no `RANK_MIN` to
separate supervision from phrasing.

**The ink floor is the one filter, and § 14ba is why.** Split by opaque
fraction, the share of families whose weakest link loses to a random negative
runs 26-31% below 5% ink, 44-47% at 5-20% and **70-80% at 20-50%**. Below the
floor "tell these two apart" means telling apart two near-empty canvases, where
the only separable thing is the background - and those families are ~45% of the
population, so uncapped they *are* the gradient, in the same way asset-pack
blurbs were before `TEXT_CAP`. `FAM_CAP = 4` is that same lesson: one family has
557 members and 154k available pairs.

**The drift anchor is free, and it is the whole reason this is attemptable.**
Adapting the image tower is what took fine grain 0.6247 -> 0.6110 (§ 4), so it
has to be trained on a leash to the frozen base. The obvious implementation
keeps a second 1.14B-param tower resident, which a 12GB card does not have room
for beside the trainable one. It is not needed: **every training image's base
embedding is already in `emb_image`** (5,000 of 5,000 sampled), so the anchor is
a table read.

**Selection reads the margin, not the tag AUC.** § 14ba's violation rate is what
the run exists to move; tag AUC is the guard. Picking the checkpoint with the
best tag AUC picks the tower that moved *least*, which is this run's null result
wearing the yardstick's clothes - so the rule is lowest violation rate subject to
tag AUC within 0.01 of the best seen.

**And the metric needed its own held-out families.** The natural move is to
score on `HELD_OUT`, the split the text run uses. Between them `knownworld` and
`pixelgpt`'s test split hold **6** variant families, which is a coin toss and
not a metric. `MARGIN_MOD` reserves ~2% of families by a deterministic slice of
`variant_id` instead: `families()` drops them, `marginset()` keeps them, 150 are
scored against a fixed 1,200-image background, and the leak check is 0 of 2,004.

**One caveat the sampler cannot fix, and it is a sampling question not a bug.**
The pairs are **86% `hf:opengameart`** (57,043 of 66,739, then `hf:lpc-4view`
6,927 and `reddit:PixelArt` 1,221), because that is what `variants` finds
families in. Anything measured off this run is source-weighted toward one
collection unless it is split, which is § 14af/§ 14ah's lesson arriving in a new
place. The reserved margin families carry the same skew, so the violation rate
should be read per source before it is read pooled.

**And `--limit` had to be made representative.** It slices the front of
`families()`, and `variant_id` runs with ingest, so the unshuffled prefix was
one source: the first 2,000 pairs were 1,726 `hf:opengameart` before a
deterministic shuffle and are now in the corpus's own proportion. The kill-gate
run *is* a limited run by definition, so the bug would have landed exactly where
it is least visible - the smoke test passes either way, and the number that came
back would have been about one collection.

Written and tested on the E-cores while the pipeline held the card
(`tests/test_finetune_image.py`, plus a CPU smoke run - `train_image` honours
`PAD_DEVICE` for exactly that reason, since finding a shape bug inside the
window booked to measure the run is the way that window gets spent).

**The smoke run needs `--batch 2`, and gradient checkpointing is not the knob.**
12 steps of batch 8 did not finish in 15 minutes on the E-cores, so the obvious
move was to drop checkpointing on CPU - it buys memory by recomputing every
forward, and the box has 78GB free. That replaced the timeout with **14.5GB of
resident activations and a kill**: 27 layers x 729 tokens x batch 8 in float32
is exactly what it had been buying back. Checkpointing stays on everywhere and
the batch is what shrinks. (The pipeline was untouched throughout - `oom (24h)`
0, up 12:06 - because it runs in its own scope, which is what `run-all.sh` is
for.)

**The smoke's loss is ~71 at batch 2, and that number is the § 14ba finding
again.** SigLIP's own `logit_scale` is ~118 and its bias ~-12.7, so a positive
at cosine 0.99 scores ~104 and costs nothing; the loss is almost entirely the
*off-diagonal*, where an unrelated pair at cosine ~0.98 scores ~103 and pays all
of it. A loss dominated by the negatives is what "two different families look
identical to this tower" reads as from inside the training loop, which is the
encouraging direction - but it also means the gradient arrives at a scale
`train()` never saw (its text pairs sit near the null), so the first real run
should be watched for the LR being too high rather than assumed stable at the
2e-5 chosen for it.

Nothing is trained yet, and `emb_pixel_img` is a separate name from `emb_pixel`
on purpose:
that model is deployed, `align` scores the corpus with it, and its image tower
being bit-identical to base is what keeps 1.03M stored vectors valid.
