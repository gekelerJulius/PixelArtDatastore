## 126. Text is not an object: a text class in the object model

* **Status quo** — the object cut (entry 118) colours lettering as objects:
  titles, labels and signatures on a sheet come back one piece per word or
  line, and the owner graded those cards right because nothing else was on
  offer (418551 "deadmaus", 5042457 "MALE", 8838753 "HP", 542156's tutorial
  text, which `tiles` then parts into words). Nothing in the store says where
  an image's text is or what it reads; entry 109 wants exactly that for
  signatures and has an OCR gate of its own.
* **Improvement** — a second class in the Mask2Former head (`num_labels=2`:
  object, text), so the one object pass also returns text regions, stored
  apart and left out of `obj:pieces`. Labels: text rendered into the
  composites with bitmap fonts at integer scale (exact and free, on the
  backdrop and across sprites), plus the text pieces of the graded rights
  relabelled, found by an off-the-shelf detector (docTR or RapidOCR on
  `caption.prepare`d input) run once over the ~1,500 training cards and
  checked by eye. Lettering drawn *on* an object (a shirt's logo, the robot's
  "R") stays the object's, by the same rule that keeps a held sword with its
  bearer; only text standing on the backdrop is text. The instance decides,
  not the pixel, so overlap never cuts a hole in a sprite. Reading the
  strings is a second, gated step over the images the pass found text in,
  not a corpus stage. Yardstick: on the graded obj cards, text pieces
  counted as objects fall to under a tenth of today's while held rights
  stay within 2 cards; the kill-gate first is the share of graded cards that
  carry text at all (under 5% and this waits behind 118). **Gate passed
  (2026-10-05):** RapidOCR (PP-OCRv6, CPU, `probes/objects_text.py`) finds
  text on 331 of 1,600 graded obj cards, 20.7% [0.187, 0.228]; about 4 in
  30 of its hits are sprite edges read as words (feet, a sword strip), so
  its boxes are checked by eye before they are labels: 20 of the 237 cards
  with text pieces had whole sprites, panels or blobs inside a box and are
  dropped (`objects_m2f.TEXTBOX`). The owner chose
  this over a corpus-wide OCR stage (2026-10-05).
* **Code ready** — yes for training: `objects_m2f.py` has two classes (a
  one-class checkpoint gains the text row as a copy of the object row 4
  logits down), `text_of` turns a card's pieces inside its OCR boxes into
  one text instance per box, a crop keeps them as text while a sheet of cards
  or a cut-out drops them to backdrop, `lettering` draws 1-3 lines of 13 OFL
  pixel fonts on 30% of card samples (a quarter inside a sprite, where they
  stay the sprite's), and the union loss counts text as subject, as ToonOut
  does. `val_cards` scores held rights without their text pieces and prints
  text instances coloured as objects - the yardstick. cards4 is the first
  run. Not written: storing the text regions a cut finds.
  **cards4 (2026-10-05):** held text cut as objects 84/87 (cards2) -> 46/87,
  with held rights within 1 card on the fair subset (78 vs 79/101). Half way:
  the yardstick is under 9. Its m2f3 and hard decks leave lettering dark.
* **Time** — ~1h to count text on the graded cards (the gate), ~3h of code,
  one 8k-step run (~100 min of card), ~1h of the owner's eye on relabelled
  text pieces. No corpus pass of its own: it rides the student pass 118 runs.
