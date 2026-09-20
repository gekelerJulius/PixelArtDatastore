# § 14dn. Entry 37: `VETO` re-read held out - 0.995 to 0.997 on pixel_img, and at today's recolour share a tenth of the false suspects (2026-09-15)


`probes/dupes_sep.py`, both populations with `--heldout`, pixel_img fresh on the
card against stored siglip2. **This corrects § 14dl**: `_pairs` accepted
`--heldout` and ignored it, so § 14dl's proved recolours came from all 11,691
signatures, 98% of them families pixel_img trained on; 230 are held out. The new
`matched` step reads the pixel_img cut that keeps siglip2's share of recolours
at >= 0.99, with a paired bootstrap interval.

**Proved pairs** (`--pop proved --heldout -n 230`: 189 copies, 230 recolours,
230 different; no cosine in the selection):

| tower | recolour p25 / p50 / p75 | recolours >= 0.99 | different p50 |
|---|---|---|---|
| siglip2 | 0.93999 / 0.95787 / 0.97553 | 0.126 | 0.69098 |
| pixel_img | 0.97296 / 0.98293 / 0.99012 | 0.257 | 0.66836 |

The held-out median recolour is § 14dl's to four places, so the training leak
did not move the placement. Carried unchanged, 0.99 vetoes twice today's share
of recolours; the matched cut is **0.99466 [0.99341, 0.99658]**. Copies are 1.0
and different pairs never clear either cut, on both towers (a wiring check).

**Band pairs** (`--pop band --heldout -n 1500`: dhash pairs with a stored cosine
above 0.98, the population `dupes.propose` reads; 1,723 pairs on 2,930 images):

| class | n | >= 0.99 siglip2 | >= 0.99 pixel_img | >= 0.99691 pixel_img |
|---|---|---|---|---|
| recolour | 261 | 0.080 | 0.904 | 0.096 |
| recolour-merged | 16 | 0.438 | 0.625 | 0.188 |
| moved (frame, pose, other sprite) | 1,325 | 0.121 | 0.153 | **0.011** |
| different canvas (unknown) | 117 | 0.282 | 0.333 | 0.060 |
| copy | 4 | 1.000 | 1.000 | 0.750 |

* Exact relation against moved: AUC 0.4932 [0.4570, 0.5301] on siglip2, 0.9240
  [0.9070, 0.9393] on pixel_img - § 14bg's gain again, on a larger held-out draw.
* Carried unchanged, 0.99 makes 90% of the band's recolours suspects where it
  makes 8% today. The matched cut is **0.99691 [0.99655, 0.99722]**, and at it
  **moved pairs clearing the veto fall from 12.1% to 1.1%**: at the same
  recolour share, a tenth of the frames and other sprites become suspects.
* Copies are 4 pairs and one misses the cut: blind. `dedupe --apply` proves
  copies from bytes, so no retirement depends on it, but a copy under the veto
  is not worked last - the one cost to read on more pairs before a cutover.

The two cuts do not overlap because the band is selected by siglip2's cosine:
its recolours are the close ones (10.1% at >= 0.99 against 12.6% unselected).
`VETO` acts on the band, so 0.997 is the cut a cutover would ship, re-read on
the re-scored `dupes` table after it, since pixel_img selects a different band.
Nothing is wired.
