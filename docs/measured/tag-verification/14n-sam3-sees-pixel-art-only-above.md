# § 14n. SAM3 sees pixel art only above 128px, and its verifier is one scalar (2026-09-05)


Entry 5's step 1, the kill-gate: 200 images from the `opus` set, each prompted
with its own hand-written subject noun and with a noun stolen from another
image in the same set. The false noun comes from that set on purpose — drawing
it from an unrelated word list would measure the tokenizer rather than the
detector. Nearest-neighbour upscale to >=512 first, so a 32px sprite is not
measured through the processor's bilinear resize. CPU, 12 E-cores, 21.4s/image
while the card ran entry 0's caption pass; `PAD_DEVICE` does not reach this
model, it was run with `taskset` and `dtype=float32`.

### The model separates three signals and `post_process` hides two of them

`Sam3Model` returns `pred_logits` (per-query text match), `presence_logits`
(one scalar per image-text pair, from a dedicated presence token) and
`pred_masks`. `post_process_instance_segmentation` returns
`pred_logits.sigmoid() * presence_logits.sigmoid()` and thresholds it, which is
also what a web demo shows. That product is why SAM3 reads as all-or-nothing:
`presence_logits` is clamped to +-10, so its sigmoid is 0.9999 or 0.00005 and
it gates every box at once. The underlying per-query score is not bimodal.

| signal | AUC | true p50 | false p50 |
|---|---|---|---|
| `presence` | 0.6967 | 0.1418 | 0.0223 |
| `cls` (best query) | 0.6603 | 0.8348 | 0.7399 |
| `score` (= cls x presence) | 0.7012 | 0.1129 | 0.0161 |
| mask area | 0.5565 | 0.2672 | 0.2270 |

`cls` sits at 0.57-0.84 whether the noun is right or wrong: on its own it
barely discriminates. **The verifier is `presence`,** a single scalar — which
is cheaper than the mask pipeline, and directly comparable to the whole-image
cosine this entry already has.

### It fails the gate, and the size split says why

Entry 5's condition was "clearly above the 0.68-0.76 the cosine already has".

| slice | n | AUC | CI95 | true @ .5 | false @ .5 |
|---|---|---|---|---|---|
| pooled | 200 | 0.697 | [0.646, 0.745] | 0.255 | 0.080 |
| < 24px native | 52 | 0.670 | | 0.096 | 0.019 |
| 24-32px | 51 | 0.649 | | 0.059 | 0.020 |
| 64-128px | 20 | 0.610 | | 0.300 | 0.200 |
| >= 128px | 73 | 0.812 | [0.738, 0.882] | 0.493 | 0.123 |
| < 32px | 103 | 0.650 | [0.573, 0.724] | | |

Native size is `max(width,height)/pixel_scale`, so an 8x-stored 32px sprite
counts as 32. The upscale does not rescue the small end: below 32px the true
noun fires 6-10% of the time, which is a verifier that abstains on the slice
`hf:opengameart` is made of.

### And no threshold buys the precision the entry wanted

On the slice where it does work at all, >=128px:

| presence >= | recall | FPR | precision |
|---|---|---|---|
| 0.30 | 0.616 | 0.151 | 0.804 |
| 0.50 | 0.493 | 0.123 | 0.800 |
| 0.70 | 0.411 | 0.096 | 0.811 |
| 0.90 | 0.260 | 0.068 | 0.792 |
| 0.95 | 0.192 | 0.041 | 0.824 |
| 0.99 | 0.027 | 0.014 | 0.667 |

Precision is flat at ~0.80 across two orders of magnitude of threshold while
recall falls 0.62 -> 0.19. The score is not calibrated in the region that
matters, so tuning the cutoff trades recall for nothing, and entry 5's
98-99% target is not reachable by moving it. Precision here is against a 1:1
true:false prior; a real tag stream is not 1:1, so read the AUC and the FPR,
not this column, when comparing against another verifier.

**Mask area at AUC 0.557 is the finding behind the finding.** Localisation is
the property entry 5 wanted SAM3 for — "it either returns pixels or it does
not" — and localisation is the signal that carries nothing. What works is a
scene-level presence scalar, which is the same *kind* of instrument as the
cosine it was meant to beat.

### SAM3.1 was not measured, and the run that looked like it was is void

`facebook/sam3.1` ships `sam3.1_multiplex.pt` and no HF weights.
`convert_sam3_to_hf.py` runs to completion on it and reports 840,376,374
parameters, but it loads with `strict=False` and the mapping is a total miss:
**1468 missing keys, 1867 unexpected**. The result is a randomly initialised
model, and it scores like one — presence 0.502 for every prompt, true and
false alike. Anyone re-trying this needs a key map for the multiplex layout
first; the parameter count agreeing is not evidence of anything.

**Read § 14p before quoting the comparison above.** This section scored SAM3
against "the cosine's 0.68-0.76", which is § 5's fine-grain figure from a
different setup. Measured on these same 200 rows the cosine is 0.9348, so the
gap is 0.24, not a tie.
