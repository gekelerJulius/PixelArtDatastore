## 13. Medium tags: the starved kinds, by the medium deck

* **Status quo** — `pad/medium.py` (2026-09-14): P(pixel art) at 0.948 on
  r/PixelArt held out against notpix's 0.828 (§ 4f), and a kind head at 0.632
  balanced accuracy over seven kinds - 3d render 112/118 and UI/text 107/114,
  but digital painting 3/10, screenshot 0/5, vector 4/7.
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
