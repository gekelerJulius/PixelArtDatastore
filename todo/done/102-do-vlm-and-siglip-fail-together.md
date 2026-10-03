## 102. Do the captioners and SigLIP2 fail on the same images?

* **Status quo** - every agreement-based signal here assumes the captioners
  and the image vector make independent mistakes: `align.cos`, the neighbour
  vote (§ 14z), entry 5's ensemble, and entry 101's agreement weights. If they
  fail together - a sprite too small, too abstract, or too far from web photos
  for either to read - then an agreed wrong subject scores as a confirmed one,
  and the images both misread are exactly the ones no agreement signal can
  flag. Nothing has measured it. The one hint is that agreement as an
  arbitrator lost to a fixed order (0.290 and 0.320 against 0.397, § 2h).
* **Improvement** - on entry 101's chip truth, per (image, noun): the VLM is
  wrong if its caption names an absent noun or misses a present one; SigLIP2
  is wrong if the noun head (or the text cosine at its cut) disagrees with the
  chip. Report **P(SigLIP2 wrong | VLM wrong) against P(SigLIP2 wrong)**, as an
  odds ratio with a bootstrap over images, split by native size and source
  (method lesson one: split before quoting). Then the consequence, whichever
  way it lands: the image vector is **one member of the ensemble with a weight
  fit on human truth**, not the referee - and if the odds ratio is high, the
  rows where they agree get *less* weight as training truth in the small-size
  or abstract strata where both fail, not more.
* **Yardstick** - the odds ratio's interval. Independence is OR = 1; the
  entry is answered either way, and the size decides entry 101's weights.
* **Code ready** - no, and nothing to write before the chips: it is one probe
  over entry 101's deck and the stored captions.
* **Time** - ~2h once entry 101's chip deck has its target.
