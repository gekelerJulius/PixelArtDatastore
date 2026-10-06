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
  **Second run failed too:** `near=5` seams with the subject loss on real
  images only held the mask (real 0.924, 58%), but its seams matched 136/500
  against 190 from its own mask without them. Seam precision is 0.196: the
  head marks drawn edges, not object borders, and no threshold beats the
  no-seam score. The seam head is retired (§ 14he). **Alpha is stored**
  (2026-10-05): 2,996,592 `obj:pieces` rows plus label PNGs, 98 min of CPU.
  **Mask2Former** (Swin-tiny, `probes/objects_m2f.py`) learns the composites,
  382/500 at 20k steps against islands' 180. On real sheets it takes a flat
  backdrop for an object: on the deck its own cut moves 47 cards, 33 of
  them rights. **The fine-tune** (ToonOut union loss on real images,
  real backdrops in a third of the composites, 8k steps) lifts real IoU from
  0.827 to 0.894 (bg.student 0.941) but not the deck. The best decodes are
  `split` ~78, `zoom` ~79, a gated `m2f` ~81, and qwen3-vl refereeing stored
  vs m2f in both orders ~82 at ~1M VLM calls. The student AND NOT flat
  backdrop, and a panel peel, move rights for every wrong. About 9 of the 22
  wrongs are panels, cards, circles or screenshots that the student keeps as
  the subject, so 88 needs a mask that knows a panel is backdrop (§ 14he).
  The owner chose labels: `pad objects --train 400` dealt 400 student cards
  (`"deck": "train"`, 2026-10-05) to `/label?q=obj`, graded like the deck;
  the probes' yardstick reads only the first 100, so it stays held out.
  **Graded: 339 right, 45 merged, 12 mask, 4 split.** Its wrongs are the deck's
  again (~26 backdrop shapes kept as subject, ~19 touching neighbours, 7
  full-bleed close-ups). A fine-tune on the rights (`--cards`: crops, sheets of
  cards, cut-out pieces laid touching, flips, turns, channel order) lifts
  held-out rights 32 -> 35/47, and `m2f`'s cut reaches ~83/100 on the deck by
  eye (~11 fixes, ~6 breaks). **Dealt 2026-10-05:** 400 fresh uniform student
  images cut by that model (`objects_m2f.py --load=... --deal=400`, `"deck":
  "m2f"`) - their right share is m2f's rate measured, not read by eye, and
  their rights join `--cards`' training labels (§ 14he). **Missed objects**
  (2026-10-05): m2f has 100 queries and reads a GIF montage whole, so
  589577's ~230 birds came back 75 coloured; the card gains a MISSED answer.
  Each frame cut alone (`--montage`, 70 montage cards) matches 26 of 35
  graded-right islands cuts against the whole sheet's 28 - zoomed in, it
  parts panels into icons. The whole cut plus only the per-frame pieces it
  left dark (`missed`, at least half its median piece) keeps 28 and fills
  589577 and a dark snake in 8276093; the next `--deal` cuts that way. A
  non-montage sheet past 100 objects (3397844, 63 of ~180) is not covered.
  **m2f deck graded (2026-10-05): 351/400 right, [0.841, 0.908]** (islands
  78/100): 18 merged, 14 split, 9 missed, 8 mask. The wrongs are four kinds:
  sheets past the queries (all 9 missed), a sheet's cells or bands coloured
  as the object (~10), montage frames joined (4), hair or a held item parted
  from its bearer (~7), and 8 full-bleed close-ups. For the next run:
  `compose(sheet=)` lays card layouts on one sheet's panels (flush cells
  with border lines, a band behind a row); 14 wrongs fixed by hand into
  `obj/fixed/` (splits as one piece, montages per cell, 4 missed sheets as
  overlapping `tiles` cut them), drawn 4x; and the deck's 351 rights. The
  decode never crosses a montage cell (`by_cell`). `tiles` as the default
  decode fills 8 of 9 missed but adds pieces to 16 of 351 rights (grass
  tufts, text), so it is not. Close-ups have no label fix yet.
  **Queued for the run after (2026-10-05):** `--queries=200` (new queries start
  random: near-copies of trained ones cut objects twice, held 23 -> 10 of 30
  before a step, random 22); training whole sheets up to 1024 px, where the
  384 cap never showed one past the queries; 3/4 of layouts drawn from one
  sprite's 32 SigLIP2 neighbours (`objects_bank.neighbours`), since real
  touching objects share a sheet's style; a tenth of card samples are
  close-ups, a sprite crossing the frame on a flat, split or banded backdrop
  (the 8 MASK cards' backdrops, all coloured); `--deal --hard` deals the
  cuts that 3 flips and turns disagree with (tag `hard`, not a rate); and a
  tap on two pieces of an obj card joins them into `obj/fixed/`
  (`objects.join`), so a split is fixed while it is graded.
  **cards2 (2026-10-05)** holds 81/101 held rights against cards1's 71 on
  the same cards. **m2f2 graded: 348/400 as cut, [0.833, 0.901]** - no
  change from m2f's 351 - and 372 after 24 owner joins on the card; 26
  splits (24 joined), 11 merged, 8 mask, 7 missed. The `hard` deck (not a
  rate) is 112/200 as cut, 136 joined. The 136 wrongs and joins are four
  kinds: a figure's hat, hair or clothes parted from it (the 48 joins, now
  labels, 4x); dense sheets missed or blobbed (49 of 88 wrongs, all but 2
  past 40 pieces); close-ups on patterned backdrops coloured (17: checker,
  polka rows, a diagonal, a dithered gradient - now drawn by `closeup`);
  and lettering cut as objects (graded right, entry 126). `tiles` alone on
  cuts of 40+ pieces re-cuts 47 of the 60 dense wrongs sprite by sprite and
  moves 12 rights, mostly text parted into words: it is the deal's decode
  past 40, and the 44 without a hand fix are re-dealt as deck `tiles` for
  grading. A join answered wrong afterwards is not a label (11 were).
  **`tiles` graded: 21/44 right** (all 44 were wrong as first cut), 16
  missed, 7 merged; the missed ones leave a few sprites of a sheet dark
  (about 15 of 225 on 3335715), so only the 21 rights are labels - the
  first dense sheets cards4 trains on. cards4 also learns text as its own
  class (entry 126), so its cut leaves lettering dark, and that is right.
  **cards3** (200 queries, close-ups, the joins) held 80/101 against
  cards2's 81 - no gain. On the 170 held cards that now include m2f2, hard
  and tiles it read 117 against 133, but those decks were dealt as cards2
  cut them, so a right there is cards2's own output: the gap measured the
  label. `val_cards` now prints the fair subset (held cards from `train` and
  `m2f`) and scores a hand-fixed card against its fix. **cards4** (from
  cards2, text as a class, the tiles rights) holds 78/101 fair against
  cards2's 79: the 21 dense sheets did not move the held rights. Dealt as
  `m2f3` (400 uniform) and `hard` (200). **m2f3 graded (2026-10-06): 337/400
  as cut, [0.803, 0.877]** - no change from m2f2's 348 - and 376 after 39
  joins (3 joined and still wrong); 14 merged, 9 mask, 1 split. Splits a join
  fixes are now most of the wrongs. `hard` is 147/200 as cut, 175 after 28
  joins. **cards5** (from cards4 on these rights and joins) holds 77/101
  fair against cards4's 78, text as object 49/87 against 46: the m2f3/hard
  labels did not move the held rights either. Five Swin-T fine-tunes sit at
  77-81, so the next lever is the encoder (entry 127), not more cards.
  **Frozen backbones** (`probes/backbones.py`, `models/`, 2026-10-06): 249
  owner-joined pairs against 252 separate neighbours on right cards, folds
  by image (geometry alone 0.527). Cosine of pooled features is near or
  below chance for every arm - part-splitting encoders do not say "same
  object" by similarity - but a learned pair readout does: EoMT-DINOv3-L
  COCO 0.853, C-RADIOv4-H 0.812, DINOv3-L 0.768, EUPE-B 0.767, LingBot-L
  0.763, our cards4 Swin-T 0.741 (trained on some of these cards), Swin-T
  COCO 0.632. So a parts-up merge or tree head on EoMT-DINOv3 is the next
  architecture to try; only a fine-tune on the deck settles it.
* **Code ready** — partial: `pad objects --store` (alpha, done), the deck, `--recut`, `objects.compose` /
  `seams` / `cut` / `match` and the training script (CPU smoke and a
  200-step card run pass every path, 2026-10-05:
  `./gpu-job.sh obj-student .venv/bin/python probes/objects_student.py`).
  The student's pass is not written. Parts are entry 119.
* **Time** — the alpha pass is done. A Mask2Former fine-tune is about 70 min
  of card for 8k steps at 0.51 s/step. The student
  source's pass re-runs the model (~4.5h of card for 2.6M at `bg --mask`'s
  162 img/s wall, § 14fg), in place of `bg --mask` next time.
