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
  whether `GAP` moves. First 84 answers: 64 right (76%), 18 merged, 1 split,
  1 mask. Two causes fixed 2026-10-04 (`objects.islands`): a GIF montage's
  opaque frames were one piece (cut per cell, `bg.detect` per full cell),
  and `GAP` bridged neighbours on alpha (now only a piece under `BRIDGE` =
  0.2 of its group's largest crosses it; on student masks the bridge broke
  as many rights as it fixed, so it stays alpha-only). 6 of the 18 fixed by
  eye, no right moved; `pad objects --recut` re-stamped the 31 cards whose
  pieces moved (11 answered). Left: drawn overlap, a backdrop circle as
  subject, screenshots, a gradient-backdrop GIF, a black-on-black GIF cell
  that `detect` shreds (439259), and the student blobbing neighbours
  (362911, 485372, 586020, 511323) - its gaps are noise, so that is a mask
  fix, not an islands one. **Graded 2026-10-05: alpha 98/100 [0.930,
  0.998] passes; student 78/100 [0.686, 0.857] needs 88.** No cheaper
  route gets there (docs/measured/pixels-and-sheets.md § 14he): a stricter
  student threshold moves 11 rights for at most 4 wrongs. SAM 3 on generic,
  caption and zero-shot nouns keeps 29 of 78 rights and is empty on 6+ cards.
  SAM 3 only parting the student's pieces reaches 81/100 [0.719, 0.882] at
  13-17 days of card. Next: a seam channel on `bg.student`
  (`probes/objects_student.py`), trained on `objects.compose` layouts of
  alpha sprites whose labels are exact, with half of each batch ToonOut real
  masks for the subject channel. **First run (seams where objects touch)
  failed:** 244/500 held-out composites against 256 from its own mask without
  seams, f:fg 182/216, and 12 of the 17 deck cuts it moved were rights. Its
  target could not win: a perfect head on it reaches 330/500 against islands'
  312, because `GAP` glues objects 1-4 px apart that no seam separated.
  `seams(near=5)` lifts that ceiling to 425/500 (`--ceiling`, § 14he).
  **Second run, training now (2026-10-05):** `near=5`, subject loss on real
  images only, 10k steps. Yardsticks: held-out composites against
  bg.student's 180/500 (the bank is ordered now, so this number is fixed) and
  the 410-425 ceiling; f:fg rights not below bg.student's 200/216; then the
  re-cut student cards that move, re-asked on the deck (only those, paired;
  nothing tuned on the deck), to >= 88/100. If it fails again, the next step
  is a fine-tuned instance model (Mask2Former), gated on a measured img/s.
* **Code ready** — partial: the deck, `--recut`, `objects.compose` /
  `seams` / `cut` / `match` and the training script (CPU smoke and a
  200-step card run pass every path, 2026-10-05:
  `./gpu-job.sh obj-student .venv/bin/python probes/objects_student.py`).
  The corpus pass and its column are not written. Parts are entry 119.
* **Time** — ~25 min of card to train (10k steps), about 15 cards
  to re-ask; the alpha source's pass is CPU, ~1h. The student
  source's pass re-runs the model (~4.5h of card for 2.6M at `bg --mask`'s
  162 img/s wall, § 14fg), in place of `bg --mask` next time.
