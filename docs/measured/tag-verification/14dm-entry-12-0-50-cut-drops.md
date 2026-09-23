# § 14dm. Entry 12: a 0.50 cut drops a quarter of the shipped tags, three in four of them right (2026-09-15)


`probes/tag_confidence.py --share`: 3,000 live images in the § 2c hash order
(no pixel-art filter, because a re-tag would not have one), re-tagged with
`caption.tagger(scores=True)` at the 0.05 floor; every tag at or above today's
0.35 is counted, with what 0.50 would drop bootstrapped by image. 39.8 img/s at
53% and 144W - `tag()` decodes on the thread feeding the card, so that is the
probe's rate, not the stage's 58.

The wiring check: fresh scores at >= 0.35 give 19.06 tags/image against 19.05
stored, equal on 98.3% of images, so the scores are what the corpus holds.

| cut | tags / image | share of today's tags dropped |
|---|---|---|
| 0.35 (today) | 19.06 | - |
| 0.50 | 14.20 | **0.255 [0.250, 0.259]** |

* No image loses its last tag at either cut (0.000 and 0.000).
* The dropped band, [0.35, 0.50), is right 0.739 [0.660, 0.810] of the time on
  § 14dg's deck (n 264). So a 0.50 cut removes **~3.6 right tags per image to
  remove ~1.3 wrong ones**; corpus-wide, ~3.3M tags dropped, ~2.5M of them right.
* What it buys is § 14dg's kept precision, 0.845 -> 0.877, deck-weighted.

Nothing is wired; a cut is a ~6h re-tag and the owner's call.
