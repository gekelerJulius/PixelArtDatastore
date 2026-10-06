## 127. The object tree: EoMT-DINOv3 with parent pointers, trained on labels the corpus proves

* **Status quo** — the object cut is a flat Mask2Former on Swin-T (entry
  118). Five fine-tunes have held 78-81/101 fair, and dealt decks sit at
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
