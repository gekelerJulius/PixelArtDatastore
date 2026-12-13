# 127. The object tree: EoMT-DINOv3 with parent pointers, trained on labels the corpus proves

part 1 of [127. The object tree: EoMT-DINOv3 with parent pointers, trained on labels the corpus
proves](../127-object-tree-eomt-dinov3.md) · next: [Decode at higher resolution, and where the held cards fail
(2026-10-06)](02-decode-at-higher-resolution-and-where-the-held-car.md)

* **Status quo** — the object cut is a flat Mask2Former on Swin-T (entry
  118). Six fine-tunes have held 77-81/101 fair, and dealt decks sit at
  337-351/400, against the 88% lower bound (366/400 under `util.ci`). Nothing
  below the top level exists, and the owner's joins (hats, hair and held
  items parted from their bearer) are the largest kind of wrong left. Of
  the frozen encoders, EoMT-DINOv3-L carries "same parent" best: a learned
  pair readout of 0.853 against Swin-T COCO's 0.632 (`probes/backbones.py`).
  The six architectures and their add-ons are in
  [object-hierarchy](../../docs/model-research/object-hierarchy.md); this is #1.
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
