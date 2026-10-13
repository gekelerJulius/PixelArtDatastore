## 13. Medium tags: the starved kinds, by the medium deck

* **Status quo** — `pad/medium.py` (2026-09-14): P(pixel art) at 0.948 on
  r/PixelArt held out against notpix's 0.828 (§ 4f), and a kind head at 0.632
  balanced accuracy over seven kinds - 3d render 112/118 and UI/text 107/114,
  but digital painting 3/10, screenshot 0/5, vector 4/7.
* **Why it moved up (2026-09-25)** — since § 14ex the caption stage opens
  with the kind head's medium, so a wrong kind is now written into the
  caption: on pixel art the head calls something else, 24.2% of captions
  name that other medium. Digital painting (0.415 still contradicted after
  the fix) and screenshot (0.339) are the kinds that were starved here.
* **Improvement** — every kind to 100 answers, which is what the deck's kind
  strata deal toward. Yardstick: per-kind recall under family folds
  (`pad medium --fit`) and the round's top kind against the answers on
  `:random` cards (`medium.tally`). A kind under `MIN_KIND` has no column and
  nothing finds it - the zero-shot cosine to its MEDIA name is the fallback if
  one stalls.
* **Code ready** — yes: `/label?q=medium` deals its own rounds, and `p` in the
  suspects decks now takes a kind chip.
* **Time** — a person: ~340 cards a round, a few minutes of CPU between them.

Decided 2026-09-03: a photograph in a pixel art corpus is a labelled
photograph. Decided 2026-09-14: one medium per image, from `attrs.MEDIA`
unchanged, so the ~690 older `human_medium` answers stay training data.

**2026-09-27 — served by the scheduler.** The kind deck becomes one entry in
entry 99's list rather than the fourth sub-deck behind `prefhi`, and its old
answers get entry 100's blind re-asks: the owner treats the existing medium
labels as noisy, and kind moved 0.632 -> 0.708 on labels alone (§ 4g), so a
cleaner answer set is worth as much here as a larger one.

**2026-09-27 — the learning curve is flat, so the default deck no longer
serves kind.** On uniform subsampling, kind's balanced accuracy goes from .453
at 25% of its labels to .472 at 100%, +.0004 per 100 cards (§ 14ez). Doubling
its 4k labels buys .0085. The `medium` sub-deck is at target 0 in
`browse_label.QUEUE`, and `?q=medium` still serves it.

That curve does not price this entry's starved-kind strata, which add labels
exactly where balanced accuracy averages. Measure those before raising the
target: rarest-kind recall on stratum labels against uniform ones. Entry
100's flip rate says whether the flat line is noise in the labels.

**2026-10-14 — closed (§ 14iv).** Six of seven kinds are past 100 answers
(vector 74). The strata are priced: the 157 kind labels `:kind:` cards
produced buy -0.004 [-0.017, +0.010] balanced accuracy on the rows no such
card produced, the same as 157 other kind rows, and -0.024 [-0.039, -0.008]
against 157 rows of the same kinds from elsewhere - `deal` sends the card
where the head already answers that kind. So the target is not raised and no
cards are asked for; a later budget should deal a kind's *uncertain* rows.
The probe also found `fit` about to make `borderline` a kind (-0.112 [-0.130,
-0.094]), fixed before v5.
