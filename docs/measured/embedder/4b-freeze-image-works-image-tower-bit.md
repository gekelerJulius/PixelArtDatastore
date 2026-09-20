# § 4b. `--freeze-image` works, and the image tower is bit-identical (2026-09-02)


§ 4 found the first fine-tune's gain and regression were in different towers:
adapting both lifted caption AUC and cost fine grain. `pad finetune
--freeze-image` adapts the text tower only. One epoch, 4,101 steps, 196,894
pairs, ~4.5h, LoRA r=16 over the text tower's attention (3.98M of 1.14B
params), best step by fine grain = 3500.

Both towers measured on the same held-out set (800 images, 692 fine-grain
pairs from content words of human captions):

| | caption AUC | fine-grain AUC |
|---|---|---|
| base siglip2 | 0.9612 | 0.8761 |
| **`emb_pixel`, text tower only** | **0.9926** | **0.9156** |

**Fine grain went up, +0.0395.** The first run's −0.018 to −0.024 regression is
not merely avoided, it is reversed — so the regression was the image tower
drifting, exactly as the crossed-tower experiment in § 4 said.

Do not compare 0.8761 to the 0.6247 in § 4: that was scored on wd-tagger tags
and this is on human caption content words (TODO entry 12). Both numbers here
are on the same set, which is the point of validating at step 0.

**The image tower is unchanged, and this was verified rather than assumed:**
448 vision tensors, max absolute difference **0.000e+00**; `logit_scale` and
`logit_bias` also untouched. So the 694k stored `emb_image` vectors stay valid,
`dupes`, `outliers` and `groups.sheetness` cannot move, and no re-embed is
owed. Only the text side changes.

**Which is the catch, and it is not small.** Every threshold calibrated against
a base-tower cosine sits on the text side: `align.GATE` (0.068),
`attrs.ARTIST_GATE` (0.10), `notpix`'s cutoff, and whatever `pad search`
returns. Adopting `emb_pixel` for `align` means recalibrating them on the new
tower, on the same bands § 1 used. Until that is done this is a measured model,
not a deployed one.

**The run crashed after training, at the merge.** `out` held the output
directory and the training loop reassigned it to the forward result, so
`save_pretrained(out)` got a `SiglipOutput` four hours in. The adapter
checkpoints are written every 250 steps for exactly this reason and cost
nothing to merge afterwards, so no training was lost. Fixed; the loop variable
is `fwd`.
