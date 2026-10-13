## 127. The object tree: EoMT-DINOv3 with parent pointers, trained on labels the corpus proves

* **Status quo** — the object cut is a flat Mask2Former on Swin-T (entry
  118). Six fine-tunes have held 77-81/101 fair, and dealt decks sit at
  337-351/400, against the 88% lower bound (366/400 under `util.ci`). Nothing
  below the top level exists, and the owner's joins (hats, hair and held
  items parted from their bearer) are the largest kind of wrong left. Of
  the frozen encoders, EoMT-DINOv3-L carries "same parent" best: a learned
  pair readout of 0.853 against Swin-T COCO's 0.632 (`probes/backbones.py`).
  The six architectures and their add-ons are in
  [object-hierarchy](../docs/model-research/object-hierarchy.md); this is #1.
* **Improvement** — fine-tune `tue-mps/eomt-dinov3-coco-instance-large-640`
  with classes object / part / text and a parent pointer per query, trained
  on exact synthetic trees, recolour and motion parts, and the graded
  cards and joins. The owner's labels are whole objects only, so every
  level below the top comes from the proved sources. Run it in three phases, each with its own gate:
  * **Phase 1, flat** (the same data and classes as cards5). It must beat
    cards5's fair held score, and then a fresh 400 dealt from it must reach
    **≥ 366/400 right as cut**, which is the 88% lower bound.
  * **Phase 2, tree.** The top level must not fall on fair held. Parent
    accuracy must be at least 0.80 on held-out synthetic trees, and on the
    held-out fifth of the joins the joined pieces must come out inside one
    top-level object at least 0.80 of the time (where they sit below that
    is not graded, see the joins' caveat).
  * **Phase 3, naming.** This goes to entry 119's gate.
* **Code ready** — partial. These pieces exist:
  * `probes/objects_m2f.py`: the training loop, `--cards`, `val_cards`,
    `--deal`, `--hard`, the montage, tiles and `by_cell` decodes, and text
    as a class;
  * `objects.compose` with `parts`, `panel` and `sheet`;
  * `objects_bank.neighbours`;
  * `variants.parts`;
  * `groups.frames`;
  * `obj/fixed/` joins;
  * `models/backbones.py`, which loads EoMT.

  These do not exist yet:
  * the EoMT arm in the trainer;
  * the parent head and its loss;
  * the nesting in `compose`;
  * the motion parts;
  * the tree's yardsticks.
* **Time** — phase 0 is half an hour of card. Phase 1 is the trainer arm
  (~3h of work) plus a run, whose length is phase 0's s/step × 8k; at a guess
  of 2 s/step it is about 4.5h. Phase 2 is a day of work plus a run. Each
  400-card deal is ~10 min of the owner at 0.7-2.7 s/card.

### Phase 0: kill-gates (before anything is booked)

1. **Rate.** Time EoMT-L's forward at 640 in bf16 on the card, at batch 1
   and batch 8, with `nvidia-smi` beside it. For the student source's 2.6M
   images the budget is the ~4.5h `bg --mask` pass it replaces, a few times
   over: 30 img/s is a day, while 3 img/s is 10 days and calls for a
   distilled student (an add-on in the doc) before this can ship.
2. **Memory.** One training step at 640 with batch 2 and gradient
   checkpointing has to fit in 12 GB. If it does not, freeze the first half
   of the blocks, as EoMT's layer-wise LR decay nearly does anyway. Smaller
   EoMT-DINOv3 checkpoints are the fallback arm if `tue-mps` lists them.
3. **Loss path.** On a CPU smoke, `EomtForUniversalSegmentation` takes
   `mask_labels` / `class_labels` and returns a loss, as Mask2Former does in
   the trainer today. Its training-time masked-attention annealing has to be
   switched on, or the run trains a model that infers differently.

### Phase 1: the same run on the better encoder

This is cards5's recipe with the encoder swapped:
* composites with real backdrops in a third;
* ToonOut union loss on real images;
* `--cards` on the rights and joins from train, m2f, m2f2, m2f3, hard and
  tiles;
* `obj/fixed/` 4x;
* closeups;
* the neighbour layouts;
* text as a class;
* 200 queries;
* 8k steps.

On the same held cards this answers whether the encoder alone moves the
deck. If fair held is not above cards5's, phase 2 still runs, because the
tree is the goal, but the flat cut stays on Swin.

### Phase 2: the tree, from labels nothing has to grade

Each query emits `p(parent = j)` over the other queries plus a root slot,
as a bilinear `q_i W q_j` (the learned pair readout from the probe, as a
head). Matched queries take a cross-entropy on their target's parent, and a
child's mask outside its parent's is penalised. The decode builds the tree
from argmax pointers and breaks a cycle at its weakest edge. The top level
(root's children) is what the deck keeps grading, so nothing in 118's
yardstick changes. The label sources, all exact or proved:

* **Nesting in `compose`.** Sheet → panel group → figure → part, where each
  layer's mask is the union of its children's. This is the bulk of the
  data, and every level is exact.
* **Attachments.** A second alpha sprite (hat, weapon, shield; picked by
  SigLIP2 zero-shot over the sprite bank, then checked by eye on 100) is
  laid overlapping a figure's edge. At the top level it belongs to the
  figure, and below it is its own child. This is the joins' failure with an
  exact label, and the owner's top-level rule says nothing more.
* **Recolour parts.** `variants.parts` on alpha recolour families: the
  colour sets that change together are the figure's children. Families are
  also the colour augmentation: a sample swaps to a proved sibling, which
  keeps the labels exactly, in place of colour jitter (inside the medium).
* **Motion parts.** On alpha GIFs (`groups.frames`), pixels whose colour
  changes between frames at the same position, grouped by connected region
  and by which frames they change in, are children: an arm, a cape. Every
  frame carries the same tree, so frames are also a consistency pair (the
  same parent sets, up to masks moving). Gate this source on 50 by eye
  before it trains, because idle bobbing moves the whole sprite.
* **Owner joins: top level only.** Every owner label so far targets the
  *entire* object (owner, 2026-10-06). A join therefore says only that its
  pieces form one top-level object. It does not say they are parts. Some
  joins put back distinct things, such as a hat on its wearer, and those
  pieces are real children. Others repair a cut that parted an object for
  no reason. Those halves mean nothing on their own, so in a working tree
  the parent is already the leaf, or the real leaves are cut somewhere else
  entirely. So joins train the top-level mask and the root pointer, and
  never the part loss or a leaf. A joined piece is unsupervised below the
  top level (ignored in matching), not a negative either. Hold out a fifth
  by image as the top-level yardstick. To use them for parts, a
  one-question pass over the joins ("were these two pieces distinct
  things?", ~249 cards, minutes at the owner's pace) splits the two kinds
  first. Nothing is built on them until it has run.
* **Pseudo-labels.** cards5's cut on unlabelled student images, kept where
  three flips and turns agree (the inverse of `--hard`), adds real images at
  the top level only, with no part loss.
* **SigLIP2 (stored).** Layouts drawn from a sprite's neighbours, as today.
  Each top-level query of a composite also regresses its sprite's stored
  `emb_image` vector (cosine loss, a small projection), which is free and
  is phase 3's naming head started early.

### Phase 3: names

Query embeddings go to SigLIP2's space, and parts are named by the nouns of
their neighbours. This is entry 119's probe, and it gates this phase.

### Yardsticks, in one place

| what | where | bar |
|---|---|---|
| top level, fair held | `val_cards` fair subset | above cards5 |
| top level, rate | a fresh 400 deal at `/label?q=obj` | ≥ 366/400 (lb 0.88) |
| text | held text pieces read as objects | below cards5's |
| parent accuracy | held-out synthetic trees (exact) | ≥ 0.80 |
| joins inside one top-level object | held-out fifth of the 249 | ≥ 0.80, `util.ci` |
| parts on real images | a 200-card parts deck (entry 119's grade) | after phase 2 |

### Measured

**Phase 0 (2026-10-06, `probes/eomt_gate.py`).** Inference 32.9 img/s at
batch 8 compiled, so the 2.6M student images are about a day. A training step
at batch 2 with checkpointing is 0.48 s at 9.5 GiB. The checkpoint's
`attn_mask_probs` is all -1, so it never masks in training or inference, and
the trainer asserts that.

**Tree + pseudo run (8k steps, 2026-10-06).** Setup: `objects_m2f.py 8000
--eomt --tree --queries=200`, with LLRD 0.8, cards5's recipe, 35% of
composites as trees with attachment units (`probes/objects_attach.py`), and
2,782 three-flip-agreed pseudo-labels at 40% of card samples. It ran at 1.75
s/step with the GPU at 91-100% and 11.8 GB, and 2.5% of batches were skipped
on OOM by dense card chunks.

| step | fair held | joins | text as object | tree top level | parent right* |
|---|---|---|---|---|---|
| 2000 | **75**/101 | 12/16 | 33/87 | 109/200 | 0.548 |
| 4000 | 70 | 11/16 | 28/87 | 101/200 | 0.553 |
| 6000 (best) | 72 | 10/16 | 42/87 | 115/200 | 0.569 |
| 8000 | 71 | 10/16 | 40/87 | 126/200 | 0.618 |

\* The parent column was read through a many-to-one best-IoU pairing, and the
train CE was 0.1-0.2. A bearer that fills most of its unit gives the bearer
and the unit one query, and a self-pointer is impossible, so the metric is
now one-to-one (`linear_sum_assignment`). Re-scored that way the best
checkpoint reads **0.572** (children 0.557, nodes found 0.975,
`logs/eomt-eval-bf16b.log`), so the pairing was not the gap. The pointer head
itself misses the 0.80 bar while the nodes are found. The next arm is to read
the parent off the masks (the smallest kept mask that contains a node), which
needs no head and is a yardstick for whether the head adds anything.

The best checkpoint scores 31 img/s at batch 16 on the trainer's decode,
with the GPU at 99%.

**Verdict on top-level fair held: 71-75 against cards5's 77, so not above
it.** This run mixed the encoder, the tree and the pseudo-labels. The
pseudo-labels are cards5's own cut, and their teacher's errors are 40% of
the card samples. So phase 1 proper, the flat arm with no pseudo-labels
(`--no-pseudo`, `logs/eomt-flat.log`), runs next.

**Phase 1, flat, no pseudo-labels (8k steps, 2026-10-06).** Setup:
`objects_m2f.py 8000 --eomt --queries=200 --no-pseudo`. It ran at 1.72
s/step with the GPU at 85-100% and 11.7 GB, and 173 batches (2.2%) were
skipped on OOM.

| step | fair held | all held | joins | text as object | real union IoU |
|---|---|---|---|---|---|
| 2000 | 72/101 | 157/241 | 12/16 | 27/87 | 0.904 |
| 4000 (kept) | 74 | 163 | 12/16 | 27/87 | 0.911 |
| 6000 | **76** | 159 | 10/16 | 29/87 | 0.924 |
| 8000 | 75 | 162 | 9/16 | 30/87 | 0.925 |

The kept checkpoint gets 389/500 on composites. Changing the keep threshold
between 0.3 and 0.7 moves it by at most 1/500.

**Paired against cards5 on the same held cards** (per-card dumps
`held_cards.json`; bootstrap 95% CI of the difference, exact McNemar):

| arm | fair (cards5 78) | EoMT wins / losses | diff, cards | all (cards5 170) | wins / losses | diff, cards |
|---|---|---|---|---|---|---|
| flat | 74 | 5 / 9 | [-11, +3] | 163 | 19 / 26 | [-20, +6] |
| tree (fp8 eval) | 73 | 5 / 10 | [-13, +2] | 162 | 17 / 25 | [-21, +5] |

**Verdict, phase 1: fails its first gate.** On fair held cards EoMT gains at
most +3 cards over cards5 at 95%, the same size as the spread between cards
runs. So no 400-card deal was dealt. The encoder does buy what the frozen
probe predicted: joins go to 12/16 against cards5's 5, and text read as an
object to 27/87 against 49, which passes the text gate. Those gains are paid
for elsewhere on the deck (26 losses against 19 wins over all 241). The
pseudo-labels are what cost text: 27/87 flat against 40-42/87 with them,
though the tree head is in that arm too. Following the phase-1 rule, the flat
cut stays on Swin. Phase 2's parent bar is missed at 0.572 (above), and the
joins bar was not reached on the held fifth (9-12/16).

### Decode at higher resolution, and where the held cards fail (2026-10-06)

`--held` re-decodes the 241 held cards from a stored checkpoint. EoMT's
RoPE takes any input size once `grid_size` is set per call:

| decode | tree | flat (no pseudo) | cards5 (Swin, 512) |
|---|---|---|---|
| whole | 161 (fair 72) | 163 (74) | 170 (77) |
| letterbox, commonest border colour | 159 (71) | 162 (73) | 170 (77) |
| 1.5x (960 / 768) | **167 (74)** | **168 (76)** | 158 (75) |
| 2x (1280 / 1024) | 165 (75) | 166 (77) | 137 (63) |
| 2x only when the whole cut has 4+ pieces | 161 (72) | 164 (75) | 164 (75) |
| whole + tiles | 162 (73) | 165 (76) | 172 (77) |

The paired figures come from `probes/obj_held_pairs.py`. **EoMT at 960 vs
its own 640 decode:**
- tree: +6 held, 95% [-1, +13], 9 wins against 3 losses;
- flat: +5 held, [-1, +12], 8 against 3;
- fair cards only: +2 for both, [-2, +6].

Both checkpoints move the same way, and neither move is separable from
zero on its own. **Against cards5's whole-image decode:**
- flat at 960: -1 fair, [-8, +5];
- flat at 1280: 0 fair, [-6, +6].

So a decode-only resolution change brings EoMT level with Swin, and no
further. Swin falls apart above its training size, while EoMT's RoPE does
not. Letterboxing does not help at 640: it shrinks the content further.

**Which held cards fail** (`probes/obj_held_pre.py`, tree checkpoint,
640 / 1280):

| held cards | n | right at 640 | right at 1280 |
|---|---|---|---|
| one piece | 149 | 0.83 | 0.86 |
| 2+ pieces, every piece at least 64 tokens | 21 | 0.71 | 0.71 |
| 2+ pieces, a piece under 64 tokens | 68 | **0.34** | 0.32 |
| 2+ pieces, file over 640 px (bilinear downscale) | 19 | **0.21** | 0.26 |
| 2+ pieces, aspect at least 1.5 | 19 | 0.32 | 0.47 |

A token is a 16 px patch at 640. Two more facts from the same probe:
- `model_x`'s final BILINEAR resize is non-integer on 200 of 241 cards and
  squashes the aspect ratio on 92.
- No card carries junk RGB under alpha = 0.

**The composites are not missing this regime**
(`probes/obj_comp_stats.py`, 400 training draws on the `--smoke` bank,
whose layout code is the same):
- 43% have 4+ pieces;
- 48% have a piece under 64 tokens;
- 13% have one under 16 tokens.

They are smaller than the held files, though: median 127 px and 90th
percentile 341, against 123 and 864. More of the same layouts is therefore
not the lever. The gap is synthetic against real, and the large real sheets
are rare in training.

**Open questions this leaves for the yardstick:**
- **Selection bias.** A held card is a *right*, a cut some earlier model
  made and the owner passed. The images every model fails on enter only
  through `fixed/`.
- **One answer per card.** `match` fails a card on any piece over 2% that
  differs, so a second acceptable granularity on a multi-piece card scores as
  wrong. The real-image training labels carry the same mixture of
  conventions: islands' cuts and the m2f decks' cuts both passed.
- **No power where the misses are.** Only 89 held / 33 fair cards are
  multi-piece. A per-piece score uses 547 / 197 pieces.
- **The owner's grade is the cheapest true reading.** At 0.7-2.7 s/card,
  grading the new model's cuts on the held images takes minutes and says how
  many of the 33% are wrong rather than different.

**Next, by value per hour:**
1. Owner-grade EoMT's held cuts (minutes).
2. A per-piece score on multi-piece cards (no card time).
3. Train on an aspect-preserving, integer-NEAREST input at native size past
   640, padded to a multiple of 16 rather than squashed. A decode-only test
   cannot show this, because the model has only ever seen squashed bilinear
   input.
4. Keep the union loss from rewarding a blanket query: penalise overlap
   between kept masks, or put the union target on matched queries only.

**Step 4: the parent read from mask containment instead of the head.**
The rule: a node's parent is the smallest kept mask that is larger than it,
holds at least 0.8 of it, and is not a near-copy of it (IoU 0.8 or more);
with no such mask, the parent is root. It is scored by mask (the container's
IoU with the true parent at least 0.5), not by query, because kept queries
carry duplicates of a parent.

| reader | all nodes | children | roots |
|---|---|---|---|
| containment | 0.356 | 0.481 | **0.180** |
| learned head | 0.574 | 0.554 | |

- **The head is better on children too**, so containment is not a
  replacement for it.
- **Roots fail because something contains them.** On 82% of top-level
  objects, a kept query's mask holds the object while being larger than it.
  That is a blanket query over the subject, which is exactly what the union
  loss leaves unpunished (next-step 4 above).
- **The head may be learning to step around the same blanket.** That would
  be part of why it plateaus near 0.57.

The query-identity scoring read 0.097 for duplicates alone, and that figure
is withdrawn.

### The run with the review's fixes, and the owner's deck on the misses (2026-10-06)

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
- **`open` shows only solid pieces (`objects.solid`, 2026-10-08).** The owner: opened parts "are not distinct objects, often not even connected, or just a weird outline around the parent". Measured on the 279 dealt images: of 10,255 fine pieces under 1,656 objects 56% were disconnected, 32% a rim, and 162 objects had only clean pieces. The part queries mostly claim an object whole and the unclaimed edge was dealt as a second piece. Now a piece is a connected blob with an interior and the rest goes to the nearest one: 6,642 pieces under 1,497 objects, rims 0%. What is left is the model's real part level, which is weak; it is trained by the joins, not fixed by a rule.
- **`cut` and `zoom` on the join card (2026-10-08).** `cut` makes the one-colour region under a tap its own part of the same object, for a part the model left inside another (a foot in a body, where `open` had nothing finer); `zoom` is a 3x view a tap still lands in. Neither is tried on a phone yet.
- **`line` on the join card (2026-10-08).** `cut` reads colour and a foot is usually its body's colour, so `line` takes two taps and severs the piece the stroke crosses most, both sides parts of one object. Not tried on a phone yet.

### Can training iterate faster (2026-10-08)

- **More steps bought nothing the yardstick can see.** L tree, held right
  by eval: 221 (step 1,019), 222, 232 (3,066), 227, 224, 229, 239 (7,155),
  233 (8,000). S: 157 at 4,591 against 158 at 8,000 (of 241). The swing
  between neighbouring evals is 5 to 9 cards, the size of every recipe
  difference measured so far, and `best.pt` is a peak picked on the held
  set. 3,000 steps is the run length until the held set is larger.
- **Freezing the first 20 of L's 24 blocks (`--freeze=20`) is 1.16 s/step
  at 6.5 GB against 1.78 at 9.7 GB**, 1.53x, `--chunk=1` both. Loss at step
  200 is 12.25 against 11.21, held 189/374 at step 200; not run to the end,
  so its final score is unknown. Layer decay 0.8 already leaves block 0 at
  0.6% of the learning rate.
- **LoRA is not a speed-up.** The forward and the backward through every
  block still run; it saves optimiser memory. **SegFormer is semantic**, has
  no instances or parents, and gives up the features that read "same
  object" best (0.853 against Swin-T's 0.632). S stays the iteration model
  (0.39-0.52 s/step, 4x L).
- **The fast loop is a pair head on frozen features**: join / group /
  separate over two pieces, which is exactly what a join card labels. Not
  built; it needs the labels first.

**The join deck is dropped (2026-10-08): "not efficient anymore and really
tedious to label".** 827 open `objj` cards voided (`objj:card:void`), the 4
answered kept. The owner authored geometry part by part because nothing
proposed a part worth keeping. `probes/parts_teachers.py` asks who can: 50
crops of pieces the owner graded a part on the pair cards (`a_of_b`,
`b_of_a`, `parts`), found = IoU >= 0.5 with that piece, whose outline is a
model's.

| teacher | parts found of 50 | 95% CI |
|---|---|---|
| colour regions under 3 taps (the `cut` gesture) | 15 | [0.18, 0.45] |
| SAM 2.1 L, 3 taps | 33 | [0.51, 0.79] |
| **SAM 3 tracker, 3 taps** | **36** | [0.58, 0.84] |
| SAM 3 tracker, 3 taps, best of its 3 masks | 43 | [0.73, 0.94] |
| SAM 3 tracker, 1 tap | 23 | [0.32, 0.61] |
| qwen3-vl boxes (best box against the part's box) | 25 | [0.36, 0.64] |
| Strata swift-1.5-iq2_xs boxes | 31 | [0.47, 0.75] |
| SAM 3 text prompts, qwen3-vl's part names | 12 | [0.13, 0.38] |
| SAM 3 tracker, qwen3-vl's boxes as prompts | 27 | [0.39, 0.68] |
| SAM 3 tracker, Strata's boxes as prompts | 30 | [0.45, 0.74] |

Zero-shot, crops NEAREST-enlarged to ~1024. The VLM rows are recall of one
graded part among a median of 7-8 named; what the other boxes hold is
unread. Strata against qwen3-vl is 6 cards on 50, inside the noise, at
4.8 s a crop. By eye several "misses" of the tap arms are the label: a
reflection, one of two figures. SAM 3's text route stays dead for parts
(7 crops with no mask at all), as it was for objects (§ 14he). LPC's
generator is cloned to `/home/juli/Datasets/LPC/gen` (88,114 layer PNGs;
body, head, hair, torso, legs, feet stack into exact masks on a 64 px
frame) and is not scored yet.

## The tap deck (2026-10-08)

`/label?q=objj` is now one object a card and three taps a part
(`objects.edit`'s `tap`): SAM 3's tracker cuts, the mask is clipped to the
object under the first tap - a parent contains its child by construction -
and OTHER CUT walks its other masks. `pad objects --taps` dealt **1,087
cards on 270 images** from the dropped deck's stored proposals, with the
encoder's features beside each (10.6 MB a card fp16, 11 GB; 10 min of card
at 49% utilisation, not tuned for a one-off). The decoder runs in browse on
the CPU: **0.7-1.1 s a tap** end to end on small crops, 3.2 s on a 2022x2867
one, and the probe's IoU reproduced from stored features (0.937).
Zero-shot cuts are ragged by eye, which is the fine-tune's job.

### The decoder fine-tuned on exact labels (2026-10-08)

`probes/parts_sam_ft.py` trains the prompt encoder and mask decoder (4.22M
weights) with the image encoder frozen, so the 11 GB of stored features stay
valid. Half the samples are LPC characters stacked from `sheet_definitions`
layers (each layer a part, a fifth of the definitions held out), half
`objects.compose` layouts of alpha sprites; three simulated taps a part. 60
minutes of card, 0.91 s a step, utilisation bursty near 70% - the loader
starves it, untuned.

| train min | top mask /50 | best of 3 /50 | mean IoU | held LPC top |
|---|---|---|---|---|
| 0 | 36 [0.58, 0.84] | 43 | 0.680 | 0.545 |
| 10 | 44 | 47 | 0.771 | 0.835 |
| 30 | 39 | 47 | 0.723 | 0.860 |
| 60 | 46 [0.81, 0.98] | 47 | 0.789 | 0.880 |

Three caveats on that. The intervals overlap at n = 50; `best.pt` was picked
on the same 50 crops it is quoted on; and the top-mask count wobbled 39-46
between evals while best-of-3 sat at 47, so what moved is mostly the masks
and less the score that ranks them. On eight live cards with taps in the top
third of an object (`scratchpad`, no truth) the tuned outlines are cleaner -
a mage whole with its staff where zero-shot left a ragged torso - but it
also reaches for the whole object more often: 4 of 8 first masks cover
>= 0.89 of the object against 2 of 8. `FULL` skips those and OTHER CUT walks
the rest. The weights are `obj/j/heads.pt`; removing the file is zero-shot.

Two taps 60 ms apart wrote one card's file at once and left it unreadable
(`Bad CRC-32`); `edit` is serialised and writes beside-then-renames now, and
the card was salvaged (objects and pieces; its `bad` marks, if any, lost).

**Taps are stored (2026-10-13).** `objects.edit` keeps what was pressed
beside the part it made: `taps` in the card's `obj/j/fixed/<id>.npz`, rows of
crop, the part's label in `piece`, which of SAM's masks was kept (OTHER CUT's
choice is a label too: the mask the owner refused is a negative), row,
column in the image. OTHER CUT and `x` drop the taps of the part they take
back. A row is a prompt only while its label is still in `piece` - `cut` and
`line` reshape a part without touching its taps - so a reader checks that.
The 10 cards edited before this hold 90 pieces that are not the deal's and
no taps for them; they stay training masks and are not a tap test.

**Next**: the owner's taps on `/label?q=objj` (1,087 cards dealt) are the
clean test and the real-image training set; zero-shot against `obj/j/heads.pt`
on them, paired, is the first number. Then VLM boxes as pre-filled proposals.
