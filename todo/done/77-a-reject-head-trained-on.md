## 77. A reject head trained on every retired row, not on 5k cards

*Done 2026-09-22 (docs/measured/bookkeeping.md § 14en, `probes/reject_head77.py`,
`probes/reject_head77_deck.py`, `probes/reject_head77_retire.py`).*

* **Status quo** - v36's live reject tier read **30.0% bad** on 300 uniform
  cards, so its ~1.84M rows stayed live. A logistic head on the stored
  SigLIP2 vectors alone - fit on the retired **judgement** rows
  (`manual_review%`, `reject_suspect%`, `medium:%`, 60k a family) against 150k
  of the `train` tier, every person-answered card held out - read **AUC
  0.7993** on those 300 and ranked them 2.7x, but a uniform deck bounded its
  top decile no better than 0.684 and the top of the curve was 13 cards.
* **What it took** - two decks drawn at the head's *own* quantiles over the
  live tier, 400 then 960 cards. The top 1% is **0.992-1.000 bad on both
  looks**, the 1-5% band cleared on look one and missed on look two, and the
  search carried out to 40%. Per band `BAR = 0.95` certifies the top 1%
  (18,367 rows); cumulatively it certifies the top 5% (91,836).
* **What was retired** - the owner took **20%, 367,460 rows**, on 2026-09-22,
  explicitly overriding both readings of the bar: cum. precision 0.928
  (lb 0.903, a stratified normal approximation), **26,449 good images lost =
  2.1% of the tier's good**, because the band the cut adds over 10% is still
  89.2% bad and those rows were being captioned and embedded every pass.
  Undo is `pad restore --reason 'reject_suspect:head77:top20'`.
* **Left unmeasured** - the 22 scalars (they need a full `pad outliers --iso`),
  LightGBM over the concatenation as `suspects.fit` does it, whether the
  `medium:%` positives are half of what the head learned, and a second look
  below 5%: deck one stops there, so the 5-20% bands were retired on one.
