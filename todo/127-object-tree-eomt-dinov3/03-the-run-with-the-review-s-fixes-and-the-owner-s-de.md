# The run with the review's fixes, and the owner's deck on the misses (2026-10-06)

previous: [Decode at higher resolution, and where the held cards fail
(2026-10-06)](02-decode-at-higher-resolution-and-where-the-held-car.md) · part 3 of [127. The object tree: EoMT-DINOv3
with parent pointers, trained on labels the corpus proves](../127-object-tree-eomt-dinov3.md) · next: [127. The object
tree: EoMT-DINOv3 with parent pointers, trained on labels the corpus proves, part
4](04-127-the-object-tree-eomt-dinov3-with-parent-pointe.md)

`--pix` replaces `bg.model_x`'s bilinear squash: alpha over grey 128, the
largest integer NEAREST factor that fits, centred on a canvas padded with the
commonest border colour - labels, teacher masks and decoded logits all through
the same `place()` box. `--overlap=1` penalises the union loss's blanket query
(`relu(sum p_q m_q - 1)`). `val_cards` adds pieces found one-to-one on
multi-piece cards (`objects.found`). Flat (no pseudo), 896 canvas: 960 ran out
of memory in every chunking, and 896 fits only at `--chunk=1` with
bitsandbytes' 8-bit AdamW (`--adam8`; the fp32 moments are 2.4 GB on EoMT-L),
11.2 GB, 3.35 s/step at 95% - 4,000 steps is 3.7 h. Two confounds against
the 640 flat run: the optimizer and the canvas both changed.

`--deal-held` dealt the 73 held rights the flat 960 decode does not reproduce
(168/241, as `--held` measured) to `/label?q=objb`: the student's cut, its
own fact (`objb:card`), task (`f:objb`) and folder (`objects.B`), so no graded
card or fix is touched. A right there is a second acceptable cut; the share of
them bounds how much of the held gap is convention rather than error.

**Graded (2026-10-06): 50/73 are right** (0.68, 95% CI 0.57-0.79): 5 merged,
3 split, 4 mask, 11 missed. So the flat 960 decode is acceptable on 218/241
held cards (0.90), not 168, and on 95/101 fair (19/25 of the fair misses were
right). The misses that are real errors sit on multi-piece cards: rights are
28/32 where the student cut one piece (CI 0.71-0.96) and 22/40 where it cut two
or more (0.38-0.71), and 9 of the 11 misses are there. Two consequences:
`held cards m2f` is mostly measuring agreement with one convention - a 5-card
gap between two models is inside what a second grading moves - and the lever
left is pieces on multi-piece cards, which the per-piece count now reports.
Crediting the 50 second cuts in the eval would favour this model's cuts over
any challenger's (only its alternatives were graded), so they stay out of the
scored deck. A fair version deals every challenger's misses the same way.

**What the 73 grades say past the count (2026-10-06).** The script is
`scratchpad/objb_islands.py` (scratchpad, because nothing below is quoted as a
model's score).
- **Most real misses are long images.** 9 of the 11 misses have an aspect of
  1.5 or more. Over the 240 held cards, 9 of the 45 long ones are missed against
  2 of the 195 others (Fisher OR 24, p 6e-6). The acceptable share is 0.78
  (CI 0.63-0.89) on long cards against 0.93 (0.89-0.96) on the rest.
- **Six of the misses are a collapse, not a bad partition.** The student's
  subject is under a third of gold's, at fractions 0.002, 0, 0.148, 0.171,
  0.04 and 0.026, and five of those six are long images. The graded cut was
  `bg.model_x`'s square squash, which flattens a 4:1 strip fourfold. `--pix`
  stops the squash, but it letterboxes, so the same strip keeps only a quarter
  of the canvas's short side. The two misses past the queries are long sheets
  too: 806 and 129 gold pieces against 100 queries.
- **Next step: decode a long image in square windows along its long axis.**
  Each window gets the short side's integer scale and its own 100 queries,
  and instances are stitched where windows overlap. That is one change for
  both failures, and the yardstick is the 45 long held cards.
- **Subject extent is a convention of its own.** 19 of the 50 rights fail
  `match` on the 0.8 subject gate alone, with IoU as low as 0.12. In 11 the
  student kept the figure and gold kept the scene or frame as well; in 4 it
  was the other way round. The same "student smaller" shape is also 6 of the
  11 misses, so no rule over the masks separates convention from error.
- **Granularity is a tree level.** Of the 31 rights whose subject agrees, 22
  have fewer pieces than gold, mostly one piece against gold's two to four,
  while only 5 coarser cuts were graded merged. So the whole and its parts
  are both right on most multi-piece cards, and a flat cut can only be
  scored against one of them.
- **Together these say a card has a set of right cuts, not one.** The held
  score should match any cut the owner graded right for that card, and each
  challenger's cuts that match none should be dealt before two models are
  compared. That deck costs minutes, at 0.7-2.7 s/card. It also removes the
  bias against crediting this model's 50, because every challenger gets the
  same chance.

**Held cards score against every right cut (2026-10-06).** `objects.keep_rights`
copies each objb cut graded right into `obj/alt/<id>-<hash>.png` before the next
deal rewrites `obj/b/` (50 so far, all held), and `objects.refs` is a card's own
cut plus those. The probe prints `any right cut N` beside the gold count; gold
still picks checkpoints, because the 50 are one model's cuts. The comparison
protocol between two models: `--load=<ckpt> --deal-held` for each (it now deals
only cuts that match none of the right cuts), grade /label?q=objb, then compare
`any right cut` paired. The per-piece count stays against the card's own cut.

**Long images decode in square windows (code ready, 2026-10-06).** `objects.windows`
lays square windows half a side apart along the long axis of an image past
`objects.LONG` (1.5), `window_cut` runs each at the short side's integer scale
with its own queries, and `objects.stitch` joins pieces across the overlaps
(test: a gold cut cropped per window stitches back to itself). `--held` prints
`window` and `window <1.5x>` with a `long` column; `--long` scores only the 45
long held cards; `--deal-held --window` deals its misses. CPU diagnostic on the
old squash checkpoint, first 6 long held cards: the collapsed 416224 (whole 0
pieces) gets 4, subject IoU 0 -> 0.49; the 129-piece sheet 3209928 goes 104 -> 138
pieces, subject 0.72 -> 0.90; 3118712 subject 0.25 -> 0.37; 551152 loses one of
its 2 pieces at the seam. Yardstick on pix896 after its run (queued as
`pad-job-after-pix896`): `long N/45 any` for window vs whole.

**Recipes iterate on EoMT-S, L confirms a gap (owner's call, 2026-10-06).** L is
3.3 s/step at pix896, so a recipe costs ~4 h. `--small` (660692f) trains the
same model at ViT-S, assumed to rank recipes as L does; a recipe goes to L only
once S shows a gap paired held can confirm. Every run now writes
`held_cards.json`, and `probes/held_cmp.py A B` gives B's wins and losses on the
same cards with a 95% interval in cards. Its resolution, on L's own runs: tree
vs flat +1 [-7.1, +9.1] of 241; flat vs cards5 (Swin-T) +7 [-6.1, +20.1] -
paired is about half the +-14 of two totals, and still blind to a 2-card recipe.

**First S pair (2026-10-06).** S runs at 0.39 s/step at 640 (GPU 56-91% in
single reads, 4.2 GB) and 0.76 at 896 (86-100%, 6.4 GB), so a 640 recipe is
under an hour. Best checkpoints, held cards of 241:

| run | held | fair /101 | text as object /87 | pieces /503 | composites /500 |
|---|---|---|---|---|---|
| L flat squash 640 (reference) | 163 | 74 | 27 | | 389 |
| S flat squash 640, 200 queries, 8k (best 4,643) | 153 | 68 | 27 | **365** | 319 |
| S pix896 overlap, 100 queries, 4k, adam8 (best 2,000) | 152 | 69 | **47** | 269 | 282 |

- **S costs L about 10 held cards**: -10 [-20.7, +0.7] (10 wins, 20 losses).
  Text read as an object is the same 27, so S keeps that ranking.
- **pix896 against the S control: -1 held [-10.4, +8.4]**, so blind to a
  recipe under 9 cards, but it loses ~96 pieces and gains 20 text-as-object.
  That run also changed queries, steps and optimizer, so it says nothing
  about `--pix` alone yet.
- **Window decode does not rescue long cards on that checkpoint**
  (`--held --long`, CPU): window 25/45 against whole 23, +2 [-2.8, +6.8];
  1792 whole +2 [-1.9, +5.9]; window at 1344 +0 [-5.5, +5.5].
- **Pixel-exact input is what costs text and pieces, not the overlap
  penalty.** Same 200 queries, 8k, 640 and AdamW as the control:
  pix + overlap 158 held (+5 [-4.8, +14.8]), 40 text, 307 pieces, 289
  composites; pix alone 153 held (+0 [-9.6, +9.6]), 37 text, 354 pieces,
  286 composites. Squash stays the base.

**Per-cell sheet decode (`--cells=200`, S control, 2026-10-06).** Each cell
cropped to its ink on the known backdrop and cut on its own, against the
window decode, paired:

| decode | 200 val sheets, all right | 40 graded gutter sheets | GPU time |
|---|---|---|---|
| window | 101 | 30 | 86 s |
| cells at 640 | 156, +55 [+40.3, +69.7] | 29, -1 [-5.4, +3.4] | 139 s |
| cells at 320 | 140, +39 [+23.6, +54.4] | 28, -2 [-6.8, +2.8] | 77 s |
| cells at 192 | 140, +39 [+23.9, +54.1] | 25, -5 [-10.7, +0.7] | 57 s |
| cells, ink as one object | 200 (by construction) | 29, -1 [-6.2, +4.2] | 29 s |

- On the generated sheets the cell crop is a large win, but those sheets
  are the window decode's worst case: a model never trained on a 180-sprite
  sheet, and a grid given by the labels.
- On real sheets it is level within +-5 cards of 40, which is the whole
  population it applies to: `groups.detect_sheet` finds a grid on **41 of
  1,848 graded rights (2%)**, and on 0 of 12 generated ones (3-12 drawings
  fail its equal-ink test; gap 0 leaves no gutter). Real misses are cells
  holding two pieces, which a crop cannot part.
- So it is not a decode to adopt for the corpus. The sheets-trained runs below
  decide whether the whole decode closes the val gap on its own.

**Half the training composites as big sheets (S, 2026-10-06).** Same S recipe
as the control (200 queries, 8000 steps, 640, AdamW, no pseudo), with
`SHEET_P` 0.5: half of all composites are wide, tall or large sheets up to
2,048 px. 0.41 s/step, GPU 85-97%, 4.7 GB. Paired against the control
re-scored with the any-right-cut column (152 own, 180 any):

| run | held own | held any | fair | text | pieces | composites |
|---|---|---|---|---|---|---|
| S control | 152 | 180 | - | - | - | - |
| S + sheets (best, step 4493) | 160, **+8 [-0.7, +16.7]** | 187, +7 [-2.4, +16.4] | 70 | 41 | 358 | 310 |
| S + sheets + tree (step 8000) | 155 | 184, +4 [-5.6, +13.6]; -3 [-12.0, +6.0] vs sheets | 66 | 41 | 360 | 324 |

- The sheets run is the best held recipe so far. Its interval does not quite
  clear 0, so confirm it on L only once the hard2 labels below are trained in.
- The tree costs nothing measurable on held cards (-3, within +-9), and it
  adds top level 110/200 with parent right 0.504. It is not yet worth a
  recipe of its own.
- On the val sheets the training helps the decode it was aimed at. With the
  sheets checkpoint the window decode goes from 101 to 119 of 200,
  +18 [+7.6, +28.4]. On the 40 real gutter sheets it is level,
  -1 [-5.4, +3.4].

The cell decode, re-run on the sheets checkpoint, paired against its own
window decode:

| decode | 200 val sheets | 40 graded gutter sheets |
|---|---|---|
| window | 119 | 29 |
| cells at 640 | 164, +45 [+31.6, +58.4] | 29, +0 [-2.8, +2.8] |
| cells at 320 | 150, +31 [+17.1, +44.9] | 30, +1 [-0.9, +2.9] |
| cells at 192 | 148, +29 [+15.0, +43.0] | 27, -2 [-5.9, +1.9] |

The verdict above stands. Sheet training closed about a third of the gap on
generated sheets, and on real ones the cell decode remains a tie within
+-3 cards of 40.

**Decks dealt, awaiting the owner.**
- Pair cards at `/label?q=objp`: 342 of 371 graded, 29 open, head of the default deck.
- `obj` (449 gated cards open) and `objb` (the S control's 55 held misses)
  left the default deck on 2026-10-07 (owner): the pair cards replace their
  question. Both still open by name, cards and answers untouched.

**Gated (owner, 2026-10-07).** 2,552 of the 3,002 object cards were
suspects' `reject` tier, which the owner graded as images that should not be
there. Cards, deals, training rights, the sprite bank and backdrops now pass
`pg.gate_sql` and `state = 'live'` first. That leaves 316 of 2,194 graded
rights and 67 of hard2's open cards. `hard3`, 730 gated cards (L flat,
window decode, seed 4, `--width=10`), replaces the rest.

**Harder composites and three-level trees (code ready, untrained, 2026-10-07).**
Nothing here is measured on a model yet: the card is held for the owner.
- `objects.compose(hard=)` takes `objects.dial`'s draw of twelve hardenings
  (`objects.HARD`, each with the deck failure it copies): 10% of training
  composites get none, 20% one, 35% two to four, 35% all. The owner read
  thirty all-on renders in three rounds and set the level. Held-out
  composites take none, so every earlier score still compares.
- The gap rule, the owner's: a rectangle that shows the backdrop behind the
  sprites keeps the object's label, a flat colour is a thing on top and
  removes it, and a gap over more than half of an object removes it too.
- Two renders the owner could not read set floors: copies of one sprite never
  overlap, and no crop, resize or lossy pass takes a picture under 32 px.
- Trees are three levels (`unit3`: a bearer whose item is itself a bearer
  with items) and a bearer takes up to three items. The parent pointer and
  its loss already took any depth, so only the data and `tree_masks`
  changed. `TREE_VAL` is byte-identical (sha `851fe47e` before and after);
  a second held set, `TREE_VAL3` (142 of its 200 trees reach three levels),
  is scored beside it as "three levels".
- Cost: an all-on composite is 262 ms on one core against 230 before, and a
  hard training tree 75 ms.
- Pair cards at `/label?q=objp` (371 on 233 images) ask the owner how two
  pieces relate, which is the only real-image source of levels below the top.

**The owner's grades of 2026-10-07: 342 pair cards, 1,078 hard2/hard3 cards.**
Scripts are in the session scratchpad; nothing here is a model's score.
Both decks are hard picks, so none of this is a corpus rate.

| deck (cut) | n | right as cut | joined, then right | merged | mask | missed | split |
|---|---|---|---|---|---|---|---|
| hard2 | 538 | 423, 0.79 [0.75, 0.82] | 33 | 37 | 23 | 20 | 2 |
| hard3 (L flat, window) | 540 | 380, 0.70 [0.66, 0.74] | 37 | 71 | 27 | 21 | 4 |
