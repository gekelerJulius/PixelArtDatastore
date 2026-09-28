## 101. A content tagger from caption nouns, with a chip deck to score it

* **Status quo** - the subject tags come from wd-tagger, a booru model: its
  vocabulary is anime and game-sprite terms, and single-tag AUC is 0.68-0.76
  (entry 78). Its own confidence is a frequency prior, 0.3382 on the
  non-circular subset (§ 14u), and the best tag scorer is entry 5's ensemble at
  0.8038. Captions say more (four captioners plus `merged`, and the author's
  title), but a caption is free text, hard to measure, and the generator's
  content conditioning should not hinge on it. There is no human truth per
  noun: the subject deck grades captions, and the `tagconf` deck grades wd's
  own chips only.
* **Improvement** - three parts:
  1. **A content chip deck** (owner, 2026-09-27): 6-10 nouns per card, toggled
     present/absent, with a key to add a missing one. Chips mixed from the
     captions' nouns, wd's tags above *and* below its cut, and random decoys
     from the vocabulary, so every noun gets true negatives. `tagconf`'s card
     is the UI. Scheduled by entry 99; the target is set by how many nouns the
     eval needs at ±0.02 AUC.
  2. **Noun heads, no fine-tune first**: the top ~2k nouns from the captions
     (spaCy noun chunks, the medium/style/colour vocabulary stripped -
     `probes/content_ridge.py`'s `strip`, § 14fd), one linear head each over `emb_image`, trained on millions of
     caption rows. Each caption row carries **its agreement** - across
     captioners, the author's title, and the image's cosine to the noun's text
     vector - and the fit takes it **both ways, scored against each other**: as
     a sample weight, and as an input feature beside the vector. Not as a
     filter: an agreement filter keeps the images every teacher finds easy and
     the student learns vocabulary, not the hard cases.
  3. **The text-tower fine-tune** (the `emb_pixel` recipe, § 4c, the one
     fine-tune that won) on (image, noun phrase) pairs - only if the linear
     heads plateau below the chip deck's ceiling. The image tower has lost
     three times (§ 14bi, § 14bl, § 14cv).
* **Yardstick** - per-noun AUC on the chip deck, macro and frequency-weighted,
  against wd-tagger and entry 5's ensemble on the same chips, paired bootstrap
  over images. **Never on agreement-selected rows**: that is § 14u's trap, the
  label measuring its own construction. Entry 102 decides how much the image
  cosine may be trusted as one of the agreement terms.
* **Code ready** - partial. The captions, the text tower (`align`), the
  `tagconf` card, the harness. Missing: noun extraction, the chip deck's draw
  and save, the per-noun heads, the agreement terms.
* **Time** - ~a day of human work plus the chip labelling; heads are CPU.
  Its stoplist is `probes/content_ridge.py`'s `strip`. Entry 81 (a linear
  content span of `emb_image`) is ruled out (§ 14fd), so content for the
  generator is this entry's text-side answer.
