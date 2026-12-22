# 127. The object tree: EoMT-DINOv3 with parent pointers, trained on labels the corpus proves, part 4

previous: [The run with the review's fixes, and the owner's deck on the misses
(2026-10-06)](03-the-run-with-the-review-s-fixes-and-the-owner-s-de.md) · part 4 of [127. The object tree: EoMT-DINOv3
with parent pointers, trained on labels the corpus proves](../127-object-tree-eomt-dinov3.md) · next: [Can training
iterate faster (2026-10-08)](05-can-training-iterate-faster-2026-10-08.md)

- **Merged is the largest miss and has no label.** 108 cards today, 247 of
  3,275 gated grades in all. By eye (12 of hard3's): two figures that touch
  or overlap, and a figure with the flat shape behind it. A join repairs a
  split; nothing repairs a merge, so none of the 247 trains anything.
- **What a split is, from the pair cards** (342 pairs, 233 images, all cuts
  by the student): orange part of blue 132, blue part of orange 9, both parts
  57, same thing 51, mask wrong 73, separate 20. So 198 pairs on 146 images
  are real parent/child labels, the first on real images. 20 pairs on 15
  images say the join itself was wrong.
- **"Same" and "mask wrong" are one failure: a ragged second mask.** A has
  three or more components on 98 of those 124 pairs, against 62 of the 198
  part pairs. 275 of 342 pairs touch.
- **Absorbing ragged pieces at decode is not the fix.** "3+ components and
  30% of the rim on one neighbour" fires on 78 of the 124, and on 187 of
  6,075 pieces (3.1%) of multi-piece cards graded right as cut.
- 29 pairs on 13 images were never served (a pair card was keyed by image,
  dd92e94); they are open at `/label?q=objp`.

**Next**: `objects.keep_rights`, then S + sheets + the hard2/hard3 labels
with the dial and the deep trees, retraining the S control gated too.
Compare with `held_cmp --any` on the gated held cards, and read "three
levels" against the two-level line of the same run.

### Three S runs: the harder dial costs real cards, pair labels move nothing (2026-10-08)

EoMT-S, 8,000 steps each, same 374 gated held cards (`logs/eomt-s-{ctl,dial,pairs}.log`,
`probes/held_cmp.py`). `ctl` is the gated labels alone, `dial` adds the
harder dial and the three-level trees, `pairs` adds the pair answers to the
parent loss.

| | ctl | dial | pairs |
|---|---|---|---|
| held cards right | 231/374 | 215 | 220 |
| ... any right cut | 255 | 236 | 241 |
| fair | 72/102 | 67 | 69 |
| joins | 30/51 | 28 | 25 |
| pieces, multi-piece cards | 946/1169 | 897 | 858 |
| three-level trees, top level | 56/200 | 69 | 69 |
| pairs in one object, `part` | 42/53 | 39 | 41 |
| real parts (39 held images): children's parent | 0.048 | 0.047 | 0.115 |
| ... by containment | 0.512 | 0.512 | 0.529 |

- **The dial and the deep trees cost 16 held cards**: ctl to dial is -16,
  95% [-28.6, -3.4] (`--any`: -19, [-32.6, -5.4]). They buy 13 three-level
  tops on their own synthetic set and nothing on a real card. The composite
  rows are not comparable across the two, the dial changes what is drawn.
- **Pair labels in the parent loss: no measurable effect.** dial to pairs is
  +5 cards, 95% [-4.8, +14.8]; the probe cannot see under about 10 cards
  (2.7% of 374) either way.
- **The parent head does not work on real parts.** Children's parent right
  is 0.05-0.12 on the 39 held images in all three runs, against 0.51-0.53 by
  plain containment. Synthetic trees read 0.59.
- **No gap that an L run would be asked to widen.** L is not booked.
- **The merged deck's first cut was unusable**: the owner graded 11 of the
  first 14 `mask`. It cut with parts beside objects, and a part's query took
  the object's rim. `deal_merged` now takes the top-level cut snapped to
  colour regions and keeps A only as one solid region; on the same 16 images
  it parts 12 into figures (`--deal-merged=<ids>` previews, deals nothing).
  615 old pairs are still open in the deck.

### The merged deck's second cut was blind on sheets, the model is not worse (2026-10-08)

The 615 open `merged-*` pairs were voided (`objp:card:void`) and 303 dealt as
`merged2`. The owner graded 10 of the first 17 `mask` and asked whether the
model had got worse at cutting.

- **It has not.** The older checkpoints re-scored on today's 374 held cards
  (`--load --deck`, `held_cmp.py`), with `objects.parted` counting which way
  a card is wrong:

  | checkpoint | held right | objects cut apart (cards) | pieces merging two (cards) |
  |---|---|---|---|
  | S `ctl` (dealt both decks) | 231 | 68 (41) | 60 (34) |
  | S sheets + tree, 10-06 | 226 | 79 (41) | 53 (31) |
  | S sheets, 10-06 | 225 | 92 (52) | 79 (36) |
  | L flat, 10-06 | 240 | 31 (25) | 107 (32) |

  The 10-06 S tree run to `ctl` is +5 cards, 95% [-6.6, +16.6], so `ctl` is
  not worse by more than 7 cards (1.8% of 374). 29 of the 374 are pair
  images the older runs trained on, which favours them. L cuts half as many
  objects apart as any S and merges nearly twice as many pieces.
- **The deal was the fault.** `finer` cut the whole image squashed to 640,
  and merged cards are sheets: 125 of the 303 pairs came from images longer
  than 640 px, and A spanned under 4 of the model's 16 px patches on 136.
  The 10 `mask` grades have a median span of 1.4 patches. The deck also
  shows only one kind of error by construction, every place the model
  divides a stored piece, so a wrong split always becomes a card.
- **Fix: each stored piece is cut on its own crop** (`zoom`, which the deck
  eval already had). On the 12 answered images it deals 26 pairs on 9, and
  by eye they are figure against figure or figure against its dust cloud;
  the half skulls and the head without its body are gone. Dealt as `merged3`:
  235 pairs on 115 of the 247 images, and about 22 of the first 30 are two
  whole things by eye. The 286 open `merged2` pairs were voided.

### The merged deck is cut by the backdrop now, and an L run on every label (2026-10-08)

The owner graded 13 of `merged3`'s first 16 `mask`: two objects, one of them
merged with other things, and cuts through the middle of an object.

- **A model cut cannot deal this deck.** A card graded `merged` is a card
  the model cut wrongly, so asking the same model for a finer cut returns
  its own mistake as side A or B. `objects.sprites` asks the backdrop
  instead: inside each stored piece it peels the cell's fill and frame and
  what is left, connected, is a sprite. No model is in it.
- **Three filters came from looking at the previews** (375 pairs, then 297,
  then 236). A side that fills over 0.8 of its box is a cell fill, not a
  sprite. A side whose pixels are over half one rim colour is a flat panel
  (`_flat`). And a blob's ground is peeled only where it is wide, so an
  outline in the ground's colour stays on its figure.
- **Dealt as `merged4`: 236 pairs on 95 of the 247 images**, the 219 open
  `merged3` pairs voided. About 26 of the first 30 are two whole clean
  sprites by eye. What is left wrong is slivers of an illustration, a few
  cells that kept their fill, and candle outlines.
- **The recipe uses every label that states a target.** Rights and hand
  fixes as before, the join pairs under `--tree --pairs`, and new: a card
  graded `merged` trains from its own pair cards (`objects.merged_card`).
  `separate` makes each side an object, a part answer makes the pair one
  object with A under it, and every sprite no pair speaks for goes
  transparent so it is not taught as backdrop. `--no-dial --no-pseudo` are
  the S runs' measured best. A wrong grade without a pair card (`missed`,
  `split`, `mask`) says a cut is wrong and not what is right, so it trains
  nothing, and ungraded backdrop sprites are not used as labels.
- **Today that new path is 7 training images** (12 graded sprites): the
  three older merged decks were mostly `mask`. It reads the deck at start-up,
  so every `merged4` answer joins the next run with no code.

- **EoMT-L on that recipe ties L flat on held cards and merges less.**
  8,000 steps from the COCO heads, `--eomt --tree --pairs --no-dial
  --no-pseudo --queries=200 --chunk=1 --name=all`, about 4.8 h with evals, best at
  step 7,155 (`logs/pad-job-eomt-l-all.log`,
  `scratchpad/obj_eomt_tree_nopseudo_sheets_all/best.pt`).

  | | L flat, 10-06 | S `ctl` | L all labels |
  |---|---|---|---|
  | held cards right | 240/374 | 231 | 239 |
  | ... any right cut | 277 | 255 | 268 |
  | fair | 74/102 | 72 | 77 |
  | joins | - | 30/51 | 28/51 |
  | pieces, multi-piece cards | - | 946/1169 | 970 |
  | objects cut apart (cards) | 31 (25) | 68 (41) | 72 (33) |
  | pieces merging two (cards) | 107 (32) | 60 (34) | 45 (26) |
  | synthetic trees, parent right | - | - | 0.715 |
  | real parts (39 held images): children's parent | - | 0.048 | 0.224 |
  | ... by containment | - | 0.512 | 0.459 |

  Against L flat it is -1 card, 95% [-14.7, +12.7], so no worse by more
  than 15 cards (3.9% of 374) and not shown better; on any right cut -9,
  [-22.1, +4.1]. Against S `ctl` it is +8, [-7.2, +23.2]. L flat trained on
  29 of the held pair images, which favours it. Both L checkpoints were
  picked by this same held set, one of eight evals each.
- **What moved is the kind of error.** Pieces merging two objects fell from
  107 to 45, the lowest of any run, and objects cut apart rose from 31 to
  72. That is the trade the tree asks for (parts are cut, then pointed at
  their parent), and the pointer is not good enough to undo it yet: 0.22 of
  real children name their parent, under containment's 0.46.
- **EoMT-L at 640 no longer fits in chunks of two.** Every step ran out of
  memory in the card phase, with the 10-06 flat command too, which sat at
  11.7 of 12 GB then. `--chunk=1` is 9.6 GB and 1.79 s/step against 1.72,
  with no batch skipped in 8,000 (the 10-06 runs skipped 2%).

### The owner joins the model's pieces: the join deck (2026-10-08)

The owner's fail labels read as masks mixing text and character and cut on
straight lines, and their proposal was to let the model over-split and to
label by joining. Checked on the 374 held cards before building it (L tree
`best.pt`, window decode at 960, `--propose`):

| decode | right as cut | right after the best joins | cards with a piece over two objects (pieces) | objects cut apart | pieces a card p50, p90 (gold 2, 17) | taps p50 / p90 / mean |
|---|---|---|---|---|---|---|
| top level | 243 | 278 | 30 (47) | 45 | 1, 15 | 0 / 1 / 0.6 |
| top level, tidied | 234 | 284 | 26 (40) | 49 | 2, 16 | 0 / 2 / 2.0 |
| finest, parts 0.5, tidied | 50 | 306 | 23 (31) | 231 | 12, 85 | 8 / 56 / 28.5 |
| finest, parts 0.9, tidied | 51 | 305 | 24 (34) | 192 | 11, 74 | 8 / 44 / 19.4 |

- **Joining is worth 50 to 72 cards of 374, and the fine level is 22 of
  them at eight taps a card.** It un-merges 3 of 26 merge-cards, so about
  23 cards (6%) cannot be fixed by joining at either level (overlapping
  characters, two faces in one blob). The part threshold barely moves it.
- **So the deck deals the top level and keeps the fine pieces one tap
  away.** `/label?q=objj`: *join* (j) two pieces that are one thing, *group*
  (g) pieces that are right and together make an object (kept as parts),
  *open* (o) a piece into the model's finer ones, *bad* (d) an outline that
  is wrong and is left out of training, x undoes the card. DONE / CAN'T
  SPLIT / missed / mask wrong are the answers. `objects.edit`,
  `objects.join_card`, `tests/test_objects.py::test_join_card_gestures`.
- **Dealt: 280 cards** (`--deal-join`), the owner's 247 `merged` and 33
  `split` object cards. Pieces a card p50 4.5, p90 68; 54 are one piece and
  need *open*. The 216 open `merged4` pairs are voided (20 answered kept):
  one join card asks what several pair cards did.
- **Training reads them already.** `--cards` takes a join card answered
  DONE as top + parts through `objects.join_card`, 4x like the other owner
  cards. No DONE answer exists yet, so that path has not run in training.
- **A join card is a crop, and an image is several cards.** Whole-image
  cards were "not really possible" on a phone (owner, 2026-10-08): 84 of
  the 280 had over 12 pieces, 48 were over 1024 px (p50 48 pieces, one of
  1,162). `objects.crops` halves the pieces by position until a card holds
  at most 12, no further apart than 10 of their own sides; an object over
  384 px whose parts would not fit a card is cut by its parts. Only 30 of
  the 280 have a stored sheet grid, so the grid is not used. 279 images
  are 2,104 crops (167 images stay one card, p50 4 pieces a card), and at
  most 8 crops an image are dealt: 831 cards. Each crop is its own answer
  (`f:objj:<crop>`); training keeps the crops answered DONE and makes the
  rest of the image's pieces transparent. The owner's earlier taps were
  kept.
- **`open` shows only solid pieces (`objects.solid`, 2026-10-08).** The owner: opened parts "are not distinct objects,
  often not even connected, or just a weird outline around the parent". Measured on the 279 dealt images: of 10,255 fine
  pieces under 1,656 objects 56% were disconnected, 32% a rim, and 162 objects had only clean pieces. The part queries
  mostly claim an object whole and the unclaimed edge was dealt as a second piece. Now a piece is a connected blob with
  an interior and the rest goes to the nearest one: 6,642 pieces under 1,497 objects, rims 0%. What is left is the
  model's real part level, which is weak; it is trained by the joins, not fixed by a rule.
- **`cut` and `zoom` on the join card (2026-10-08).** `cut` makes the one-colour region under a tap its own part of the
  same object, for a part the model left inside another (a foot in a body, where `open` had nothing finer); `zoom` is a
  3x view a tap still lands in. Neither is tried on a phone yet.
- **`line` on the join card (2026-10-08).** `cut` reads colour and a foot is usually its body's colour, so `line` takes
  two taps and severs the piece the stroke crosses most, both sides parts of one object. Not tried on a phone yet.
