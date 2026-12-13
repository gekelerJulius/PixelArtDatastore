# § 14fh. The sprite stages as pixel budgets: +7.6% of the train tier, and the padding is size, not shape

2026-09-28, `probes/aspect_buckets.py`, 6s over `images` (no card). TODO 89.

**Question.** `sprite-model.md` trained at square stages 32 → 64 → 128, native
and padded. How much of each stage is padding? And what do equal-area buckets
change, where a stage is an s² pixel budget and not an s×s square?

**Population.** Live, cleaned, `sheet = 0`, by `native_w × native_h`. That
column is the grid `clean` restored, so it is the drawn size. Two sets:
`tier != 'reject'` (3,016,248 rows, the `sprite-pretrain` shape) and
`tier = 'train'` (771,965).

**Buckets.** For stage s, every w on an s/8 grid gets the largest h on that
grid with w·h ≤ s², at aspect ≤ 4:1. A sprite goes to the smallest stage
with a bucket that holds it, into the holding bucket nearest its aspect,
with least waste breaking a tie. Buckets under 1% of their stage are
removed, smallest first, and their sprites re-placed. Placing by waste
alone was the first run, and it was wrong. It put 737k 100×100 sprites into
112×144 (16,128 px) rather than 128×128 (16,384).

| Set | Stage | Square: rows, fill, non-square | Equal-area: rows, fill | Lost to 1% |
|---|---|---|---|---|
| train | 32 | 750, 0.968, 2.8% | 810, 0.958 | 2 |
| train | 64 | 20,708, 0.834, 24.2% | 21,861, 0.842 | 319 |
| train | 128 | 171,192, 0.680, 38.6% | 183,769, 0.702 | 595 |
| pretrain | 32 | 145,612, 0.935, 4.9% | 147,871, 0.934 | 648 |
| pretrain | 64 | 263,872, 0.774, 13.3% | 269,334, 0.784 | 1,659 |
| pretrain | 128 | 977,576, 0.621, 13.1% | 991,907, 0.632 | 3,666 |

Fill is the share of each training canvas that is sprite rather than
padding.

**Reading.**

* **What buckets buy is rows, not fill.** The train tier gains 14,706
  sprites, +7.6%. These are sprites that fail `≤ 128` on one side and fit
  the budget, up to 208×64. Fill moves by at most +0.022. In a square stage
  the padding comes mostly from a small sprite in a large budget, and a
  bucket cannot remove that. The pretrain set gains only +2.0% (28,025
  rows).
* **Every stage clears the 1% rule with 4-6 buckets**, and each keeps its
  square bucket as the majority: 61-91% of the train tier, 87-95% of
  pretrain.
* **Most of the single-subject corpus never reaches the sprite model.**
  1,601,163 of 3,016,248 pretrain rows (53%) and 564,609 of 771,965 train
  rows (73%) exceed 128² or 4:1. That is `data-selection.md`'s question for
  the scene set, not this entry's, but it bounds what "sprite" means here.
* **Stage 32 holds 810 train-tier rows.** That is a warm-up stage on
  pretrain (147,871), not on the curated tier.

**Side finding.** `facets.drawn()` divided `native_w` by `pixel_scale`. That
column is already the restored grid, so the size token for 4.52M live rows
was their drawn size divided by the upscale a second time: a 100px drawing
at 12x read as an 8px `icon`. Nothing in `pad/` consumed it yet, and it is the
prefix's size field. Fixed with `min(native, width // scale)`, which also
keeps the 34k rows where `clean` found no grid and the exact detector did.
