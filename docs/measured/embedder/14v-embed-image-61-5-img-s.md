# § 14v. `embed-image` is 61.5 img/s, so entry 22 is 3.8 hours (2026-09-05)


Nothing in `docs/` recorded an `embed-image` rate, which made "re-embed
`emb_image`" an unbounded commitment on 845,414 rows. Measured on rows that
already have vectors, so the number arrives before the irreversible half
(`probes/embedrate.py`): **61.5 img/s at 93% utilisation and 187W of a 200W
cap**, warm, over 5,488 images after discarding the first 512 to model load and
warmup. All 6,000 paths decoded, so there is no hidden loss rate.

The card is saturated, so this is a ceiling rather than a config left on the
floor - unlike § 14f and § 14g, where a stable rate next to 45% and 30%
utilisation was the whole finding. **845,414 rows is 3.82 h**, and `align`
behind it is ~55 min (§ 14i), so entry 22 is **~4.8 h of card** end to end.

**The first reading of this said 3.4 img/s and 69.75 hours.** `image_batches`
yields `(paths, vecs)` per batch and the probe counted `len()` of the tuple -
2 an batch instead of 32 - so it timed 94 batches and reported 188 images.
What caught it was the rule this file exists to enforce: `nvidia-smi` said 88%
and 177W throughout, and a saturated card doing 3.4 img/s of ViT-L is not a
result, it is a broken instrument. The utilisation reading is worth as much
when it *refutes* the rate as when it explains it.
