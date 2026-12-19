# Decode at higher resolution, and where the held cards fail (2026-10-06)

previous: [127. The object tree: EoMT-DINOv3 with parent pointers, trained on labels the corpus
proves](01-127-the-object-tree-eomt-dinov3-with-parent-pointe.md) · part 2 of [127. The object tree: EoMT-DINOv3 with
parent pointers, trained on labels the corpus proves](../127-object-tree-eomt-dinov3.md) · next: [The run with the
review's fixes, and the owner's deck on the misses
(2026-10-06)](03-the-run-with-the-review-s-fixes-and-the-owner-s-de.md)

`--held` re-decodes the 241 held cards from a stored checkpoint. EoMT's
RoPE takes any input size once `grid_size` is set per call:

| decode | tree | flat (no pseudo) | cards5 (Swin, 512) |
|---|---|---|---|
| whole | 161 (fair 72) | 163 (74) | 170 (77) |
| letterbox, commonest border colour | 159 (71) | 162 (73) | 170 (77) |
| 1.5x (960 / 768) | **167 (74)** | **168 (76)** | 158 (75) |
| 2x (1280 / 1024) | 165 (75) | 166 (77) | 137 (63) |
| 2x only when the whole cut has 4+ pieces | 161 (72) | 164 (75) | 164 (75) |
| whole + tiles | 162 (73) | 165 (76) | 172 (77) |

The paired figures come from `probes/obj_held_pairs.py`. **EoMT at 960 vs
its own 640 decode:**
- tree: +6 held, 95% [-1, +13], 9 wins against 3 losses;
- flat: +5 held, [-1, +12], 8 against 3;
- fair cards only: +2 for both, [-2, +6].

Both checkpoints move the same way, and neither move is separable from
zero on its own. **Against cards5's whole-image decode:**
- flat at 960: -1 fair, [-8, +5];
- flat at 1280: 0 fair, [-6, +6].

So a decode-only resolution change brings EoMT level with Swin, and no
further. Swin falls apart above its training size, while EoMT's RoPE does
not. Letterboxing does not help at 640: it shrinks the content further.

**Which held cards fail** (`probes/obj_held_pre.py`, tree checkpoint,
640 / 1280):

| held cards | n | right at 640 | right at 1280 |
|---|---|---|---|
| one piece | 149 | 0.83 | 0.86 |
| 2+ pieces, every piece at least 64 tokens | 21 | 0.71 | 0.71 |
| 2+ pieces, a piece under 64 tokens | 68 | **0.34** | 0.32 |
| 2+ pieces, file over 640 px (bilinear downscale) | 19 | **0.21** | 0.26 |
| 2+ pieces, aspect at least 1.5 | 19 | 0.32 | 0.47 |

A token is a 16 px patch at 640. Two more facts from the same probe:
- `model_x`'s final BILINEAR resize is non-integer on 200 of 241 cards and
  squashes the aspect ratio on 92.
- No card carries junk RGB under alpha = 0.

**The composites are not missing this regime**
(`probes/obj_comp_stats.py`, 400 training draws on the `--smoke` bank,
whose layout code is the same):
- 43% have 4+ pieces;
- 48% have a piece under 64 tokens;
- 13% have one under 16 tokens.

They are smaller than the held files, though: median 127 px and 90th
percentile 341, against 123 and 864. More of the same layouts is therefore
not the lever. The gap is synthetic against real, and the large real sheets
are rare in training.

**Open questions this leaves for the yardstick:**
- **Selection bias.** A held card is a *right*, a cut some earlier model
  made and the owner passed. The images every model fails on enter only
  through `fixed/`.
- **One answer per card.** `match` fails a card on any piece over 2% that
  differs, so a second acceptable granularity on a multi-piece card scores as
  wrong. The real-image training labels carry the same mixture of
  conventions: islands' cuts and the m2f decks' cuts both passed.
- **No power where the misses are.** Only 89 held / 33 fair cards are
  multi-piece. A per-piece score uses 547 / 197 pieces.
- **The owner's grade is the cheapest true reading.** At 0.7-2.7 s/card,
  grading the new model's cuts on the held images takes minutes and says how
  many of the 33% are wrong rather than different.

**Next, by value per hour:**
1. Owner-grade EoMT's held cuts (minutes).
2. A per-piece score on multi-piece cards (no card time).
3. Train on an aspect-preserving, integer-NEAREST input at native size past
   640, padded to a multiple of 16 rather than squashed. A decode-only test
   cannot show this, because the model has only ever seen squashed bilinear
   input.
4. Keep the union loss from rewarding a blanket query: penalise overlap
   between kept masks, or put the union target on matched queries only.

**Step 4: the parent read from mask containment instead of the head.**
The rule: a node's parent is the smallest kept mask that is larger than it,
holds at least 0.8 of it, and is not a near-copy of it (IoU 0.8 or more);
with no such mask, the parent is root. It is scored by mask (the container's
IoU with the true parent at least 0.5), not by query, because kept queries
carry duplicates of a parent.

| reader | all nodes | children | roots |
|---|---|---|---|
| containment | 0.356 | 0.481 | **0.180** |
| learned head | 0.574 | 0.554 | |

- **The head is better on children too**, so containment is not a
  replacement for it.
- **Roots fail because something contains them.** On 82% of top-level
  objects, a kept query's mask holds the object while being larger than it.
  That is a blanket query over the subject, which is exactly what the union
  loss leaves unpunished (next-step 4 above).
- **The head may be learning to step around the same blanket.** That would
  be part of why it plateaus near 0.57.

The query-identity scoring read 0.097 for duplicates alone, and that figure
is withdrawn.
