# § 14o. What the tag-verification problem actually consists of (2026-09-05)


Taken before designing anything, because entry 5 was written as though `attrs`
were the thing to verify:

| tags | rows | distinct |
|---|---|---|
| `source` (scrape metadata) | 1,907,570 | 2,397 |
| `object` | 14,584 | 1,496 |
| `style` | 6,124 | 423 |
| `item` | 3,991 | 487 |
| `character` | 2,252 | 221 |
| `scenery` | 415 | 165 |

`attrs` has run on **6,124 images**, so its tags are not the corpus-scale
problem yet. `wd-tagger` is: 845,423 captions, one per image with a clean
derived file.

**wd-tagger's probabilities were never stored.** The row is the thresholded
list — `frog, mushroom, fire, english text, no humans, ...` — so the model's
own per-tag confidence, the strongest prior available for exactly this
question, exists at inference and is discarded. Recovering it is a re-run.

**The 184 tag verdicts are 25 images.** `verdicts` holds 184 rows with
`model LIKE 'tag:%'`, 134 of them `ok=1` (72.8%), over 118 distinct tags — but
only **25 distinct images**. That is enough to sanity-check a verifier and not
enough to calibrate one, and it is the same 184 rows § 14j could not collect.
Their vocabulary is Danbooru, which confirms the paragraph above: the labelled
set verifies wd-tagger, not `attrs`.
