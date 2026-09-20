## 67. The preference score has no reader, and no model predicts it

* **Status quo** - `/label?q=pref` writes one discrete score per image to
  `attributes` (`attr='pref'`, value `1`-`5` or `notpix`, 2026-09-17). A `1`
  retires the image through `retire_family`; the label survives the retirement,
  because nothing cascades out of `attributes` (ingest.retire). Nothing reads
  the column: no training set is filtered by it and no model predicts it.
* **Improvement** - two consumers, in order:
  - the anneal set: `pad pref --list 5` written once beside the round it was
    read in, the way `suspects --train` lists a tier, so a later session cannot
    move the set under a training run;
  - a head on the stored SigLIP2 vectors predicting the score, fitted exactly
    as the suspects head is (`suspects.fit`, LightGBM, family folds).
  Yardstick for the head: Spearman against held-out hand scores, and the
  precision of its top decile as "a 4 or a 5" - it has to beat the corpus base
  rate of 4/5 by its own lower bound before anything downstream reads it.
* **Code ready** - partial: the deck and the column exist; the listing and the
  head are not written. `suspects.py` is the template for both.
* **Time** - ~2h for the listing, ~half a day for the head. No card for the
  fit; the vectors are stored.
