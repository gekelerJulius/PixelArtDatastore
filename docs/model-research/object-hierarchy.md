# Object hierarchy: six architectures and what helps any of them

The owner's goal (2026-10-06): a hierarchical object segmentation with
semantic labels. A figure is a parent of its head, a head of its eyes; a hat,
a held sword or hair belongs to its bearer and is still a part apart. The two
questions are which pieces share a parent and which are semantically
distinct. Entry 118 grades the top level, entry 119 names parts, entry 127 is
the run planned from this page, and entry 128 is the generative probe.

The evidence so far is `probes/backbones.py` (TODO 118, "Frozen backbones").
The cosine of two pieces' pooled features does not separate a joined pair
from separate neighbours on any encoder (0.44-0.57). A learned pair readout
does: EoMT-DINOv3-L COCO 0.853, C-RADIOv4-H 0.812, DINOv3-L 0.768, and our
Swin-T 0.741, against geometry alone at 0.527. "Same parent" is a relation
and not a similarity, so it needs a head that reads it. An encoder already
trained on instances carries it best.

## The six architectures (mutually exclusive), in estimated order of peak quality

1. **Direct tree prediction.** A query segmenter on EoMT-DINOv3 in which each
   query predicts a mask, a class (object / part / text) and a pointer to its
   parent query or to the root. The whole tree comes out in one pass, with
   Hungarian matching per node and a parent cross-entropy over the matched
   queries. Its strength is that one forward pass reads the whole tree. Its
   risk is that the deck has labels only at the top level, so everything
   below comes from free labels. **Planned: entry 127.**
2. **Bottom-up merging.** Over-segment into leaves (flat-colour regions or
   fine queries), then have a graph network over the leaves' features score
   every edge per level. Agglomerating on those scores gives a dendrogram,
   cut at learned heights. This is the probe's learned pair readout made into
   a model. It needs no fixed query count, and a dense sheet is just more
   leaves. Its risk is that the leaves must already respect every border.
3. **Top-down recursive split.** Begin with the subject mask, ask a splitter
   "is this one object, and if not, what are its pieces?", then recurse with
   a zoom into each piece. Detail grows with depth, because every level is
   read at full resolution. It costs one pass per node, and an early wrong
   split cannot be undone.
4. **Generative layer decomposition.** Qwen-Image-Layered (Qwen, 2025-12)
   decomposes an RGB image into RGBA layers and fills in what each layer
   hides. It would be the only arm that recovers occluded pixels, which is
   what an augmentation that moves objects needs. Its risks are cost (a 20B
   MMDiT) and the medium (diffusion output is not on the pixel grid or the
   palette). **Measured and ruled out, § 14ik:** both risks are what it
   costs - 528 s/img, a third of its pixels off the palette - and its layers
   are scene depth, not objects (0/4 of cards5's wrongs).
5. **Language-first tree plus grounding.** An MLLM writes the tree as text
   ("knight: helmet, sword, shield"), and a grounder places each node
   (LangHOPS-style). Labels are semantic by construction. Grounding is the
   weak half on this corpus: SAM 3 is blind below 32 px (§ 14n), and a
   VLM-per-image pass is out of the throughput budget corpus-wide.
6. **Granularity-knob SAM.** UnSAMv2 is SAM with a continuous granularity
   input: run it at a few settings and nest the results. It needs no
   training labels for the levels, but the levels are a scale rather than a
   meaning, so "hat belongs to its wearer" is not something it can learn.

## Add-ons usable with any of the six

None of these is an architecture, and each one feeds whichever arm wins.

* **Encoder: EoMT-DINOv3-L** (0.853 above). A part-splitting encoder plus a
  learned relation beats any similarity rule.
* **Flat-colour snapping.** Pixel art's regions are flat, so a mask
  boundary snaps to the palette index map's regions: a region is in the mask
  when its mean probability is over 0.5. This applies at decode and is free
  to ablate.
* **Per-cell zoom.** `by_cell`, `--montage` and `tiles` already exist for
  sheets.
* **Exact synthetic trees from `objects.compose` nesting.** A sheet is the
  parent of its group, a group of its figures, a figure of its parts. An
  attached sprite (a hat, a held item) is laid overlapping its bearer, which
  makes it a part at the top level and a child further down. That second
  case is the owner's join failure, reproduced with an exact label.
* **Free labels from the medium:**
  * colours that change as a set across a recolour family are parts
    (`variants.parts`);
  * a proven recolour sibling is a palette swap that keeps the labels
    exactly, replacing colour jitter;
  * pixels that move together across GIF frames are parts;
  * GIF frames and sheet cells are one object each (entry 125);
  * a sprite repeated on one sheet is one class.
* **Owner joins, with caution.** Every owner label so far targets the
  entire object. A join says only that two pieces make one top-level object.
  Some joins put back distinct things (a hat on its wearer), which are real
  children. Others repair an arbitrary cut whose halves mean nothing alone,
  and in a working tree the parent is the leaf there. Joins therefore train
  the top level, and train parts only after the two kinds are split (entry
  127). This also limits the probe above: its 0.853 is "same top-level
  object", not "parent of a part".
* **Teacher→student distillation.** cards5's cut, filtered by flip
  agreement (the `hard` logic), labels unlabelled real images at the top
  level. The winning model can then be distilled into a light student if
  its corpus-wide rate fails the budget.
* **SigLIP2 everywhere:**
  * neighbour layouts (`objects_bank.neighbours`) so that touching objects
    share a style;
  * stored `emb_image` vectors of alpha sprites as free embedding targets for
    a query naming head;
  * neighbour nouns as part names (entry 119).
* **VLM referee on uncertain decisions only.** This applies at decode, not in
  training. Earlier it measured about +1 card on the deck in both orders,
  so it is worth it only on edges the model is unsure of.
* **Corpus co-segmentation.** DINOv3 patch matching across a style's
  neighbours finds the parts that recur, such as the same helmet across an
  author's sheet.

## Recommendation

#1 on EoMT-DINOv3, with every add-on above that costs no cards (entry 127).
#2 is the fallback if pointers do not train from free labels alone, because
it reads the same features through the same pair relation. #4 is a separate
probe for augmentation and occlusion fill (entry 128) and does not compete
for the cut.
