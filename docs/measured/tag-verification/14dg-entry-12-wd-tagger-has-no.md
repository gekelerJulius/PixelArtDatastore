# § 14dg. Entry 12: wd-tagger has no usable cut below 0.35, and 0.50 sits on the bar rather than over it (2026-09-15)


`probes/tag_confidence.py`, yardstick written into the script before a card was
answered. 3,000 hash-drawn images re-tagged with `caption.tagger(scores=True)`
at a 0.05 floor (38 img/s on the card, the pipeline's own forward pass); 70
cards of 6 chips dealt to fill seven probability bands, 414 of their 420 chips
answered, pooled with the 906 older `tag:` verdicts still valid against today's
tags on 74 images, re-scored for their probability. 1,320 judged tags on 143
images; intervals are a 95% bootstrap clustered by image (§ 5).

| band | n | precision |
|---|---|---|
| [0.05, 0.15) | 63 | 0.603 [0.431, 0.754] |
| [0.15, 0.25) | 65 | 0.662 [0.509, 0.803] |
| [0.25, 0.35) | 65 | 0.723 [0.576, 0.841] |
| [0.35, 0.50) | 264 | 0.739 [0.660, 0.810] |
| [0.50, 0.70) | 302 | 0.818 [0.759, 0.876] |
| [0.70, 0.90) | 311 | 0.859 [0.815, 0.896] |
| [0.90, 1.00] | 250 | 0.972 [0.947, 0.990] |

| cut | n kept | precision of everything kept |
|---|---|---|
| >= 0.05 | 1,320 | 0.818 [0.781, 0.852] |
| >= 0.25 | 1,192 | 0.838 [0.797, 0.873] |
| **>= 0.35 (today)** | 1,127 | **0.845 [0.805, 0.879]** |
| >= 0.50 | 863 | 0.877 [0.844, 0.908] |
| >= 0.70 | 561 | 0.909 [0.880, 0.934] |

The bar was 0.844, what today's cut earns on the old chips, and the deck
reproduces it to the third place (0.845). Read against it:

* **Lowering the cut is ruled out.** The three bands nobody had been shown are
  0.60-0.72, every band below 0.50 has its upper bound under 0.844, and each
  step down costs precision monotonically.
* **0.35 does not clear its own bar on this deck** (lower bound 0.805): 143
  images cannot certify a number it reproduces exactly, so by the rule written
  first the pre-registered answer is "keep 0.35" only in the sense that nothing
  below it is better.
* **0.50 is the lowest cut whose lower bound reaches 0.844, and it reaches it
  exactly**, dropping the [0.35, 0.50) band - 0.739, the weakest band that
  ships today. It is a +0.032 point gain on the deck's mix.

The pooled rows are **deck-weighted, not corpus-weighted**: the upper bands are
mostly the older chips and the lower ones were filled to ~60 on purpose, so
"precision of everything kept" is not the corpus's tag precision at that cut,
and the share of shipped tags a 0.50 cut would drop is not read here (the
3,000-image score distribution was not persisted). The per-band numbers are
what transfers. Nothing is wired: moving the cut to 0.50 means a corpus re-tag
(tags are stored as names only), which is the owner's call.
