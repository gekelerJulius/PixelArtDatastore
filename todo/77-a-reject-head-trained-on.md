## 77. A reject head trained on every retired row, not on 5k cards

* **Status quo** - **1,921,959 live rows sit in v36's `tier='reject'`** and are
  retired by nothing: they skip the captioners and cost only disk (the owner's
  call, 2026-09-20 - they stay live until a rule is certified). Meanwhile
  1,842,691 rows *are* retired and keep their vector under their own id since
  the state-column redesign, and entry 75 adds ~1.43M more. The suspects head
  that decides tiers was fit on ~11k hand cards; the retired half of the corpus
  has never been a training set.
* **Improvement** - two steps, in order, and the first is what the owner asked
  for on 2026-09-20:
  - **a few hundred uniform cards from v36's live reject tier**, to measure how
    far the model's judgement is from the owner's *on today's corpus* - the
    same shape as `:top`, read as a disagreement rate with an interval, not as
    a certification.
  - then a head fit on the retired rows as positives against the train tier as
    negatives. **Restrict the positives to judgements** (`manual_review%`,
    `reject_suspect%`, `medium:%`): `blank`, `too small`, `duplicate` and
    `unsplit` are rules the head would simply relearn, and they are the
    majority of the retired half. Yardstick, and it is the § 14u lesson: score
    it **only** where the label did not come from the rule being scored - a
    person's `/label` verdicts and a fresh uniform draw - never on
    `reason LIKE 'reject_suspect%'`, which separates the classes by
    construction. Before it retires anything it clears entry 43's bar twice.
* **Code ready** - partial: `suspects.fit`, `write_tiers`, `retire_fires` and
  the deck are the template and need a different label source, not new
  machinery. `emb_retired` is gone as a separate table; the vectors are under
  the rows' own ids.
* **Time** - ~a day plus the cards. No card for the fit; the vectors are
  stored. Behind 74-76: unsplitting 1.43M cells and re-cleaning 459k GIFs moves
  the population any of this would be fit on.
