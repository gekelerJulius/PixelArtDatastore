# § 14he. SAM 3 is not the objects teacher; exact alpha composites are (2026-10-05)

Entry 118's deck is graded: 200 cards, 100 per mask source, top level only.

| source | right | 95% CI |
|---|---|---|
| alpha | 98/100 | [0.930, 0.998] |
| student | 78/100 | [0.686, 0.857] |

The gate is a lower bound of at least 80% on each source. Alpha passes. The
student needs 88/100 to pass (lower bound 0.800). 17 of its 22 wrongs are
MERGED: touching figures, a hand on a tool, frames of a sheet. On a model's
mask the gaps between objects are noise, so islands cannot part them, and
`BRIDGE` broke as many rights as it fixed (entry 118).

**Is there a cheaper route than training?** `probes/objects_sam_deck.py`
re-cuts the 100 student cards in several arms. A cut that `objects.match`es
the stored one inherits the owner's answer. A cut that moves is rendered and
read by eye. The run used SAM 3 (`facebook/sam3`) in fp16, which scores
identically to fp32 and bf16 on these cards.

| arm | cuts as stored | of them right | empty | note |
|---|---|---|---|---|
| student mask >= 192 | 85 | 67 | 0 | moves 11 rights to fix at most 4 wrongs |
| student mask >= 240 | 68 | 56 | 0 | moves 22 rights |
| SAM 3, "character" + "object" | 17 | 16 | 49 | presence head gives "object" 0.09 |
| + the caption's nouns (71 of 100 have one) | 29 | 27 | 17 | |
| + 4 zero-shot nouns (stored vector x `pixel_nouns`, 2,000 words) | 29 | 28 | 10 | every image has one |
| + both | 31 | 29 | 6 | |
| SAM 3 only parting the student's pieces (`split`, share 0.2) | 96 | 78 | 0 | moves 4 merged, 0 right |

SAM 3 alone keeps at most 29 of the 78 rights. It drops text, props and
small figures, and comes back empty on 6 to 49 cards depending on the
prompts. So it cannot be the pass, and a student distilled from it would
learn the same losses.

The split hybrid breaks nothing. By eye it fixes 3 of the 4 cards it moves
(362911, 485372 and 517203; 586020's tools are still one piece), so the
student reaches **81/100 [0.719, 0.882]**. That is still short of 88. It
also costs 0.171 s of vision plus 0.069 s per prompt; at 4-6 prompts that
is 0.45-0.59 s/image, or **13-17 days of card** for the 2.6M student-mask
images. Lower share (0.1, 0.05) breaks 1 and 6 rights. Not adopted.

**The plan instead: a seam channel learned from exact labels.** The alpha
source is right on 98/100, so a single-piece alpha sprite is an exact
object. `objects.compose` lays 1-9 of them out as rows, grids, piles with
overlap, and framed panels, on a flat, checker or scene backdrop (`bg:scene`
head >= 0.9). A quarter of samples are instead one whole alpha file with its
own pieces, for real sheet spacing. The labels are exact by construction
(`tests/test_objects.py`). `probes/objects_student.py` adds a second output,
P(seam) = `objects.seams(inst)`, to `bg.student`'s SegFormer-b0. Half of
each batch is still `bg_distill`'s 20,000 ToonOut@1024 masks with the seam
loss off, so the subject channel is held to what `bg:subject` was measured
on. `objects.cut` decodes: the mask minus a dilated seam wall, then each
pixel to its nearest core.

Measured for the plan, no training (200 steps on the card):

* **Baseline on 500 held-out composites** (sprites and backdrops whose id
  hash is held out): bg.student's mask + `pieces(bridge=None)` matches the
  truth on **158/500 [0.275, 0.359]**. That is the number the seam channel
  has to move. bg.student's held-out real IoU against ToonOut is median
  0.941, and it keeps 200/216 of the owner's f:fg rights at IoU >= 0.9.
* After 200 steps (still in OneCycle warm-up), the subject channel reads
  0.923 real and 188/216 f:fg. The full run has to bring both back.
* **0.13 s/step** at batch 16 with 10 composite workers, so 20k steps is
  **about 45 min**. The card's utilisation was not read during that run; the
  step log prints it now. Inference is 339 img/s at batch 32 on the model
  alone, so a corpus pass is bound by decode, as `bg --mask` is (162 img/s
  wall, about 4.5 h for 2.6M).
