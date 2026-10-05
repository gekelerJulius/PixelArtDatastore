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

## The first seam run, and why its target could not work (2026-10-05)

`./gpu-job.sh obj-student .venv/bin/python probes/objects_student.py`,
stopped at step 8,800 of 20,000 (`logs/pad-job-obj-student.log`). The step
8,000 weights were scored on the decks with `--load=`
(`logs/pad-job-obj-student-8k.log`).

| step | composites, seams | composites, no seams | real median IoU | real >= 0.9 |
|---|---|---|---|---|
| bg.student | - | 191/500 | 0.941 | 60% |
| 2,000 | 219 | 225 | 0.924 | 57% |
| 4,000 | 246 | 255 | 0.923 | 55% |
| 6,000 | 240 | 257 | 0.904 | 51% |
| 8,000 | 244 | 256 | 0.913 | 54% |

It failed on both decks. It kept **182/216** f:fg rights, against bg.student's
200, gaining 3 and losing 21. It moved 17 of the 100 student cards: 12 the
owner had graded right, 3 merged and 2 mask. Decoding with its seams never
beat decoding its own mask without them.

The baseline read 158, 191 and 166 on three runs because `bank` took
`LIMIT` without an `ORDER BY`. It is ordered now: two runs of `--ceiling`
agree to the scene, and bg.student reads **180/500** on the fixed bank.

**`--ceiling` asks what a perfect head could score** on the same 500
held-out composites, on the CPU. It decodes the truth's own mask and
seams, both natively and after the model's output (`at_output`: 512
NEAREST, then each 4x4 cell's mean, read the way BCE with pos_weight 5
would answer it, then bilinear up and area back to the native grid).

| decode of the truth | matched | 95% CI |
|---|---|---|
| islands, `bridge=None` (the student path) | 312/500 | [0.580, 0.667] |
| islands, gap 0 | 354/500 | [0.666, 0.748] |
| `cut`, seams `near=1` (what was trained), native | 331/500 | [0.619, 0.703] |
| ...at output | 330/500 | [0.617, 0.701] |
| `cut`, seams `near=3`, at output | 376/500 | [0.712, 0.789] |
| **`cut`, seams `near=5`, at output** | **425/500** | **[0.816, 0.880]** |
| ...with the subject also at output | 410/500 | [0.783, 0.853] |
| per-instance depth, cores >= 0.2, at output | 224/500 | [0.404, 0.493] |

Output resolution was not the problem: it costs 1 to 4 scenes. The
problem was the target. `seams` marked only where two objects *touch*, so
objects 1-4 px apart had no seam between them, and `cut`'s `GAP` glue
merged them anyway. A perfect head on that target reaches 330, 18 scenes
over islands alone. `seams(inst, near=5)` marks every border that comes
within 5 px of another object, and lifts that ceiling to 425. A smooth
per-instance depth target (the Cellpose-style fix for thin borders) is worse
than both: a figure's waist or a sword's blade reads as shallow and splits
the object. It is dropped.

The second run trains `near=5` seams and keeps the subject loss on the real
half only. The f:fg loss came with composites in the subject loss: a pasted
sprite's edge is not a drawn one.

## The second seam run: the head cannot tell a seam from an outline (2026-10-05)

`near=5` seams, with the subject loss on the real half only
(`logs/pad-job-obj-student-near5.log`). It was stopped at step 4,900 of
10,000 because the trend was flat.

| step | composites, seams | composites, no seams | real median IoU | real >= 0.9 |
|---|---|---|---|---|
| bg.student | - | 180/500 | 0.941 | 60% |
| 2,000 | 140 | 179 | 0.928 | 59% |
| 4,000 | 136 | 190 | 0.924 | 58% |

The mask held better than in the first run (0.924 against 0.923, 58%
against 55%), but the seams made the cut *worse*. `--sweep` on the step
4,000 weights (CPU) explains why:

* **Seam pixels at P >= 0.5: precision 0.196, recall 0.748.** Four in five
  predicted seam pixels lie inside one object.
* Raising the threshold only climbs back toward the no-seam score. At 0.5,
  0.7, 0.8, 0.9 and 0.95 the cut matches 136, 170, 176, 183 and 189 of 500;
  the no-seam score is 190.
* Given the true mask, the predicted seams match 212/500. Islands alone
  match 312 on that same mask.

So the head learned "a drawn edge" and not "where one object ends and
another begins". That takes knowing what the objects are, which the 425
ceiling assumed for free. Neither run's seam channel got past the mask's
own islands. Raising the threshold to 0.95 throws away all of the seam's
own signal and does no better. **The seam head on bg.student is retired.**
The probe stays (`--ceiling` and `--sweep` are its yardsticks), and so do
`objects.compose` and the 500-scene bank: they are the yardstick for any
instance model that comes next.

## The alpha source is stored (2026-10-05)

`pad objects --store` (`logs/pad-job-obj-store.log`) cut every live alpha
`bg:subject` image with `objects.islands`. Each image gets a label PNG at
`objects.piece_path(id)` and an `obj:pieces` fact, `{"n", "frac"}`, with conf
n. The pass ran on the CPU in 12 processes, while the card trained the model
below.

* **2,996,592 rows in 98 min, 507 img/s**, 17 GB of label PNGs.
* 73.0% are one piece, 11.3% two to five, and 15.7% more than five. The p99
  is 117 pieces; the most is 58,080, on a dither field. 14 rows are n = 0.
  These match the 200-image probe (73 / 15 / 12%).
* The student source is not stored. Its pieces are 78/100, and no cut of
  them has passed yet.

## Mask2Former on the composites: learned them, not real sheets (2026-10-05)

The seam head failed because telling where one object ends takes knowing
what the objects are. A query-based instance model learns that directly.
`probes/objects_m2f.py` fine-tunes `facebook/mask2former-swin-tiny-coco-instance`
to one class, "object", on the same `objects_bank` composites. It runs at 512
input, bf16, batch 4 (8 ran out of the card), AdamW with the backbone at a
tenth of the rate, on a 40k-step OneCycle schedule. It takes **0.29 s/step at
76-100% GPU, 7.8 GB** (`logs/pad-job-obj-m2f.log`). The run was stopped at
20,000 steps.

Three decodes are scored. `m2f` is the model's own instances, kept at score
>= 0.5. `split` is the student's islands, parted by the model's instances.
`fill` is the student's subject with each pixel given to the query that
claims it most.

| step | islands | `m2f`@0.5 | `split`@0.5 | real union median IoU | real >= 0.9 |
|---|---|---|---|---|---|
| 4,000 | 181 | 303 | 195 | 0.841 | 40% |
| 8,000 | 181 | 353 | 201 | 0.831 | 38% |
| 12,000 | 181 | 371 | 202 | 0.843 | 39% |
| 16,000 | 181 | 371 | 202 | 0.854 | 43% |
| 20,000 | 181 | **382** | 202 | 0.827 | 40% |

On composites it is the first model to come near the 425 ceiling:
**382/500** against the student's islands 180. The step 12,000 weights were
scored on the CPU at thresholds 0.3 / 0.5 / 0.7:

* `m2f` matches 365 / 373 / 381.
* `split` matches 201 at every threshold.
* `fill` matches 238 / 241 / 243.

The real-image numbers below are for these step 12,000 weights. The union of
`m2f`'s instances scores a median IoU of 0.847 against ToonOut on held-out
real images; bg.student scores 0.941.

**On the owner's deck it fails.** The 100 student cards were re-cut with each
decode, and every card that moved was read by eye on a contact sheet:

| decode | cards moved | graded right | merged | split | mask |
|---|---|---|---|---|---|
| `m2f` | 47 | 33 | 10 | 2 | 2 |
| `fill` | 32 | 22 | 7 | 2 | 1 |
| `split` | 5 | 2 | 3 | 0 | 0 |

The cause is the same on most of the broken rights: a real sheet's flat
backdrop is claimed as an object.

* On 419495 (25 frames on light blue), the whole image, backdrop and all,
  is one piece.
* 4487218 and 3319322 lose their backdrops into objects in the same way.
* On 3208479 it drops small sprites and blobs an ad panel.
* `fill` inherits the backdrop query, so all of 419495's figures become one
  piece.
* `split` fixes 586020's tools and half of 362911's ships, and splits the
  winged body of 465858 from its wings.

No decode gets the student near 88. The composites never showed it a real
backdrop: they use flat, checker and `bg:scene` backdrops. More composite
steps only widened the gap (real 0.854 at step 16,000 to 0.827 at 20,000,
while composites rose 371 to 382).

### The real-image fine-tune: the mask improves, the deck does not

The 20k weights were fine-tuned for 8,000 steps (`--init=`, LR 5e-5). Two
changes go with it. A ToonOut union loss (weight 5) is applied on real images:
the noisy-or of class prob x mask sigmoid against the teacher at 128 px. And a
third of the composites go on a real backdrop: a ToonOut-backdrop crop of
>= 32 px taken from a real image, mostly flat or gradient.

| step | m2f /500 | split | fill | real median IoU | real >= 0.9 |
|---|---|---|---|---|---|
| 2000 | 380 | 203 | 242 | 0.880 | 46% |
| 4000 | 367 | 203 | 241 | 0.883 | 47% |
| 6000 | 374 | 202 | 240 | 0.891 | 49% |
| 8000 | 376 | 203 | 241 | 0.894 | 50% |

Real IoU went from 0.827 to 0.894, but bg.student stays at 0.941. The
inference rate is 46 img/s at batch 16 with the card at 100%, which is ~16h
for the 2.6M student images. Every decode and threshold below was read on the
deck, and every moved card was checked by eye:

* **`m2f`** at step 4000 moves 37 cards. It fixes ~6 (362911's ships,
  426855's panels, 511323's 9 figures, 485372, 586020, 371512) and breaks ~10
  rights. The breaks are sheets where it merges or drops small sprites
  (388251, 3176706, 3208479), plus a backdrop square (3291251).
* **`split`** (`--share=`) only parts stored pieces. At 0.2 it moves 7 and
  fixes 485372 and 586020, ~78. At 0.02 it moves 17, 9 of them rights, and
  it is capped at 86 even if every merged move were a fix.
* **`zoom`** re-runs the model per stored piece on its box crop at 512, then
  splits. At 0.2 it moves 11: it fixes 485372 and 586020 and splits off
  479288's backdrop circle, ~79.
* **A gate on `m2f`** accepts it only when its union keeps the student mask
  (IoU >= 0.95), loses no stored piece and adds pieces. That passes 362911,
  485372, 586020 and 479288, ~81. The gate was read off this same deck, so
  even that is optimistic.

Three CPU decodes were also read on the deck:

* **The student mask AND NOT `bg.detect`'s flat backdrop** (87 of the 100
  cards have one). As a full cut it moves 62 cards, 46 of them rights. Used
  only to part stored pieces, it moves 3 to 8 cards, all of them rights or
  mask cards. No merged card has a backdrop-colour gap between its objects:
  they touch, or sit within `GAP`.
* **A panel peel**: in each stored piece, its dominant colour where it touches
  the piece's rim is marked backdrop. It moves 19 to 22 cards, 3 of them
  merged and 16 rights.
* **qwen3-vl as referee** between the stored cut and `m2f`'s (one request with
  the original and both cuts painted, run in both orders). In one order it
  picks m2f on all 6 fixes and on 7 of 10 breaks, which is position bias.
  Requiring both orders to agree, it takes m2f on 11 cards: 362911, 426855,
  511323, 586020 and 3110136 are fixed by eye, 3176706 breaks, and the rest
  are unchanged. That is ~82/100, at a VLM call on every card where the cuts
  differ (~1M).

**Why none of these reach 88.** Of the 22 wrongs, about 9 are not a cut
problem:

* a framed panel, card or circle that the student keeps as the subject
  (422372, 466017, 467639, 543768, 367977, 477704, 3319322's coloured cells);
* screenshots (534536);
* `mask` cards.

The objects in the rest touch. The best combination found is ~82.

A web search (2026-10-05) offered nothing new for this level. CutLER/UnSAM
are MaskCut pseudo-masks, the same family as SAM 3's automatic masks, which
fail here. See-through (SIGGRAPH 2026) decomposes an anime character into
its parts, which is entry 119's level, not this one.

Scripts: `probes/objects_m2f.py --deck --share=` (`zoom` is its decode). The
AND, peel and referee decodes were one-off scratch runs, and their numbers are
the move lists above.

### The owner's training deck (2026-10-05)

`pad objects --train 400` dealt 400 more student cards. The owner graded them
**339 right (85%), 45 merged, 12 mask and 4 split**. Of the 61 wrongs, judged
by eye:

* **~26 are a backdrop shape kept as the subject**: a panel behind a sheet,
  tile grids, frames, UI or screenshots, a circle, a flag.
* **~19 are touching or overlapping neighbours** made into one piece.
* **7 of the 12 `mask` cards are full-bleed close-ups** whose subject runs
  off the frame.

This is the same split as the held-out deck's 22 wrongs.

`--cards` fine-tunes from the real-image weights for 8k steps (0.68 s/step,
GPU 76-99%). Each step trains on four samples from the right cards, two
composites and the ToonOut union loss. The cards are augmented four ways:

* 35% one card, cropped on its native grid;
* 35% a sheet of 2-9 cards laid out by `compose`, with panels round 30% of
  them, so each card's own backdrop is now a tile that has to be backdrop;
* 30% the cards' pieces cut out and laid touching or overlapping, on a real
  or flat backdrop;
* on all of them, flips, right-angle turns, channel permutation and
  inversion (10%).

`compose` also had to change: an opaque sprite laid over another now hides
the labels under its own backdrop.

An eighth of the rights (47) is held out:

| step | held rights m2f | fill | composites m2f /500 | real median IoU |
|---|---|---|---|---|
| start | 32 | 34 | 376 | 0.894 |
| 2000 | 33 | 35 | 355 | 0.898 |
| 4000 | 34 | 38 | 346 | 0.908 |
| 6000 (best) | 35 | 39 | 356 | 0.918 |
| 8000 | 35 | 38 | 354 | 0.911 |

On the held-out deck, `m2f` moves 42 cards: 19 of the 22 wrongs and 23
rights. Judged by eye:

* It fixes ~11: 362911, 422372, 426855, 439684, 466017, 485372, 511323,
  517203, 543768, 586020 and 3110136. Four of them are panel cards that
  no earlier decode fixed.
* It plainly breaks ~6: 374516, 388251, 479288, 493620, 3176706 and 3291251.
* The other moved rights are near-identical: a shadow, a watermark or a
  filled bubble is enough to fail `match`.

That puts `m2f` at **~83/100 by eye**. On the 61 training wrongs, which were
not trained on, it fixes ~20, mostly sheets on panels, lineups and touching
pairs. It fixes no full-bleed close-up, tile-grid UI or screenshot. `split`
and `zoom` move 9 deck cards each and stay at ~79-80.

Script: `probes/objects_m2f.py 8000 --cards --init=scratchpad/obj_m2f_real/best.pt`.
