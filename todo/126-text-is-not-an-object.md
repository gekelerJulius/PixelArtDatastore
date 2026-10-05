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
  carry text at all (under 5% and this waits behind 118).
* **Code ready** — no. `objects_bank.composite` and `objects_m2f.py`'s
  card samplers are where the text goes in; the class head is one argument.
* **Time** — ~1h to count text on the graded cards (the gate), ~3h of code,
  one 8k-step run (~100 min of card), ~1h of the owner's eye on relabelled
  text pieces. No corpus pass of its own: it rides the student pass 118 runs.
