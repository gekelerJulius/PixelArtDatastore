## 118. Objects, the top level: the subject mask's islands

* **Status quo** — nothing is segmented below "subject vs backdrop":
  `bg:subject` stores a bbox and a fraction for the 5.6M images with
  P(scene) < 0.5 (3.0M by their alpha, 2.6M by the student). The owner wants
  the hierarchy - objects, their parts, labelled - for generator conditioning
  and for augmentation (cut, move and recombine objects), which pixel art
  otherwise barely has.
* **Improvement** — `objects.pieces`: the mask's connected pieces, pieces
  within `GAP` = 2 native px merged, specks under 4 px dropped. On 200 images
  (`probes/objects.py`) 73% are one piece, 15% two to five, 12% more; sheets
  split per frame and lineups per figure. Seen failing: touching objects
  merge (a hand on a pistol, eight portrait frames into three), text is its
  own piece, the student keeps a noisy backdrop. Yardstick: the 200-card deck
  at `/label?q=obj` (100 per mask source, uniform, so each source's share is
  a rate): RIGHT / MERGED / SPLIT / MASK WRONG, graded on the top level
  only (owner, 2026-10-04): a top-level object still makes sense cut out
  alone, what is worn, held or ridden belongs to its bearer, things touching
  by layout are separate, and parts are never graded here. Store the pieces corpus-wide
  if RIGHT is >= 80% (lower bound) on a source; MERGED vs SPLIT decides
  whether `GAP` moves.
* **Code ready** — partial: `pad objects --deal` dealt the 200 cards
  (2026-10-04), served in the default `/label` deck after `fg`; the corpus pass and its column are not written. Parts are
  entry 119.
* **Time** — 200 cards of the owner's; then ~1h for the pass. CPU only: the
  student mask is already a GPU pass's worth per image, so the pass either
  re-runs it (~2.8h of card, § 14fg) or stores the mask instead of the bbox
  next time `bg --mask` runs.
