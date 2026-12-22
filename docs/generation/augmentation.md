# Augmentation

A training sample is transformed only into another piece of pixel art whose
condition is still true of it. CLAUDE.md sets the medium half of that rule:
flips, right-angle rotations, grid-aligned crops and integer scales, never
colour jitter, bilinear crops or arbitrary angles. This section sets the other
half, which is that **the caption must still describe the transformed image**.
The design's own example says "facing left".

Counted by `probes/flip_words.py` over 20,000 `merged` captions per class
from the train tier (2026-09-28, 95% Clopper-Pearson):

| | names a side | mentions writing | both |
|---|---|---|---|
| sprite (`sheet = 0`) | 0.1976 [0.1921, 0.2032] | 0.0512 [0.0481, 0.0543] | 0.0153 |
| sheet | 0.5869 [0.5800, 0.5937] | 0.0006 | 0.0002 |

A side in a sprite caption is mostly handedness ("holding a sword in his right
hand"), not facing. A mirror moves the sword into the left hand as well, so
the swap covers every side word and not only "facing". A side in a sheet
caption is mostly the panel order ("shown from front, back, left, and right").
A mirror reverses that order, and swapping the words does not repair it.

**The policy:**

1. **Horizontal flip, p = 0.5, sprites and scenes.** Swap `left` and `right`
   in the prose, including `left-facing`, `leftward` and the like. No prefix
   field names a side (`perspective` is a view, not a direction), so the
   prefix is unchanged. **Skip the flip** on a row whose caption matches the
   probe's `TEXT` words. That is 5.1% of sprites. Mirrored lettering is not
   lettering, and a false match only costs that row its flip. **Sheets are
   never flipped.** A per-panel flip would be correct, but it needs the
   panel grid (`groups.cells`) and it is not worth building while sheets are
   their own conditioned class.
2. **No vertical flip and no rotation for now.** Both break gravity and
   `perspective` for a side-view sprite, and the corpus has no tile flag to
   tell a texture from a sprite (entry 57). They become legal for tiles once
   that flag exists.
3. **Grid-aligned crops for scenes only, never sprites.** A crop of a sprite
   cuts its silhouette, which is the thing the sprite model is learning. The
   store is already on the native grid (`clean` restores it), so any integer
   offset is grid-aligned there. Cropping an upscale means cropping at
   multiples of `pixel_scale`. The size prefix is rewritten to the crop. The
   prose can name something the crop removed. That risk is the one the
   yardstick below measures. Start by keeping at least 70% of each axis, a
   guess for the read to correct.
4. **No integer-scale augmentation for the sprite model.** It trains at
   native size and the prefix states the size and the scale
   ([sprite model](sprite-model.md)). Scaling the pixels would make the
   prefix false, or teach one drawing under two sizes.
5. **No synthetic palette swap.** A hue shift contradicts the colour words
   `attrs` wrote, and a hue rotation is not what an artist's recolour does.
   The real recolours are already in `variants` as families with their own
   pixels. They are sampled as members once entry 17 says whether a member
   needs its own caption.

The transform lives in the loader of build step 1, applied per step and not
stored. The REPA target is computed on the fly for the same reason
([sprite model](sprite-model.md)).

**Yardstick (build step 1):** 200 rows drawn from `sprite-anneal` and
`scene`, each shown once augmented and once not, in random order, and read by
a person as "does the caption contradict the image". Pass if the paired
difference in contradiction share (augmented minus plain) has an upper bound
under +0.03. That is a bound on the difference, not a p-value. If 200 pairs
cannot reach it at the observed discordance, deal more cards rather than
quote the point estimate.
