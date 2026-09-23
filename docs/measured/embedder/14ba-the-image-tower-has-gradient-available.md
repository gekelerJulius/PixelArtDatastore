# § 14ba. The image tower has gradient available, and it is free: 42% of proved variant families lose to a random negative (2026-09-08)


Entry 1's remaining half is the image tower, and the reason it sat unstarted is
that it "needs per-image supervision" nobody has: wd-tagger's tags are a
frequency prior (§ 14u), the answer key is 1,097 images, and `attrs` facets are
thin. That framing missed the supervision the store already proves. `variants`
groups **55,285 families over 393,127 images** by exact `copy` and `recolour` -
no human, no model, no threshold - and every family is a positive pair.

The kill-gate for a contrastive run is not "do positives score high", it is
**does the positive already outrank every negative**, because that is where the
loss is zero. `probes/emb_margin.py` reads stored `emb_image` vectors only - no
card, no forward pass, 500 families against a 20,000-image background:

| | |
|---|---|
| positive cos (family's weakest link) | p10 0.9372, p50 **1.0000** |
| hardest negative (best of 20,000) | p50 **0.9877**, p90 1.0000 |
| margin | p10 **-0.0439**, p50 +0.0034 |
| **families whose margin is <= 0** | **210 of 500 (42%)** |
| families within 0.05 of violating | 480 of 500 |

So for two families in five there is an unrelated image closer to a member than
the family's own weakest link, and the loss on those is large. Three checks
before that is believed:

**The space is not simply compressed.** Background cosine is p50 0.7053 and p99
0.8990, and the median query has **2 of 20,000** images above 0.95. The top end
is crowded; the space is not.

**The negatives are not near-duplicates `variants` failed to prove.** That would
make them false negatives and training on them would push apart two crops of one
drawing. Over the 210 violations the phash Hamming distance between the query
and its winning negative is **p50 30 of 64** - indistinguishable from random -
and only 2 are within 8.

**They are not hubs.** 198 distinct negatives for 210 violations, top count 3.
It is a property of the population, not of a handful of degenerate vectors.

**It is not explained by image size, and that is not the same as being flat.**
Split by area the violation rate is 42% / 40% / 42% across `<=64x64`,
`64k..256px` and `>256x256`. That reading was quoted as "not the sprite tiles"
and it was over-claimed: pixel dimensions do not measure how much of a tile is
*drawn on*, and a 64x64 cell that is 95% transparent is a different population
from a 64x64 dense sprite. Split by ink (`1 - alpha_ratio`, the opaque fraction,
taken over the family's most-inked member) the effect is strongly structured and
stable over three draws of 600 families:

| ink | n | margin p50 | violating |
|---|---|---|---|
| <= 5% (near-empty cells) | ~270 | +0.0060 | **26 - 31%** |
| 5 - 20% | ~250 | +0.0036 | 44 - 47% |
| **20 - 50%** | ~65 | **-0.0188** | **70 - 80%** |
| > 50% | ~14 | +0.0740 | 0 - 28% (n too small) |

So the violations concentrate on tiles that carry *real content*, not on blank
canvases - the opposite of what the contact sheet's worst-30 suggested, because
sorting by worst margin selects a tail that is mostly near-empty cells. For
training this is the good direction: the gradient is on drawings. It also names
the one filter the sampler needs, which is a predicate and not an architecture -
drop the `ink <= 5%` families, where "separate these two" means separating two
almost-empty canvases and the loss is a licence to overfit background.

What is *not* established: nothing here has looked at the images. phash says the
winning negatives are unrelated and the captions that exist agree, but most of
these rows have no `merged` caption yet, so "the negative is a true negative" is
carried by phash alone. That is the one thing to check by eye before booking a
training run - a contact sheet of 30 violations, not a pass.

**The cost this reprices is the cutover, not the training.** An image tower that
moves invalidates every stored `emb_image` vector: a re-embed is ~4.7h at the
measured 61.5 img/s (§ 14v), and `notpix`, `dupes`, `outliers`,
`groups.sheetness` and `align`'s `GATE` are all thresholds calibrated on
siglip2 cosines. That recalibration, not the LoRA, is the entry's real hours.
