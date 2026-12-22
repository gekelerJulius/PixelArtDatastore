# Can training iterate faster (2026-10-08)

previous: [127. The object tree: EoMT-DINOv3 with parent pointers, trained on labels the corpus proves, part
4](04-127-the-object-tree-eomt-dinov3-with-parent-pointe.md) · part 5 of [127. The object tree: EoMT-DINOv3 with parent
pointers, trained on labels the corpus proves](../127-object-tree-eomt-dinov3.md)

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
