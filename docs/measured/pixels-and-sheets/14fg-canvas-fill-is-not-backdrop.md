# § 14fg. The canvas fill is not the backdrop: a border rule gets 72%, a saliency model fixes its leaks and not its skies (2026-09-28)

`pad/bg.py`'s `detect` reads the canvas fill off the border ring (alpha / flat /
checker / none) and keeps it only where it is connected to the border or
encloses `HOLE_MIN` pixels. Dealt by `pad bg --deal` at 20 cards per kind and
flat colour family, judged right/wrong at `/label?q=bg`.

## The detector on 141 judged cards

**101 of 141 right, 72% [63%, 79%]**. White fills 10/10, yellow 6/14. The 39
non-alpha wrongs, read off contact sheets (one reading, so the counts are
approximate):

| Failure | ~n | Examples |
|---|---|---|
| A painted backdrop taken for a fill | 16 | skies, fields, a sunset, a starry night |
| The fill leaks into a line-art figure of the same colour | 7 | a girl in black, a line-drawn face |
| A frame or card border: only the frame struck, or it kept | 6 | |
| Dither or noise, partly caught | 4 | |

The labels are soft on the first row themselves: a figure on a sky with clouds
is marked right three times and wrong once. That is the ceiling on anything
trained from them until the deck names the case, so `scene` is now a third
answer (`f:bg`) and the 40 wrongs are asked again.

## Learned foreground models (`probes/bg_saliency.py`, `probes/bg_sam3.py`)

BiRefNet and ToonOut (BiRefNet fine-tuned on 1,228 anime images) on the 131
non-alpha cards, fp16 on the 4070, `caption.prepare` then the model's own 1024
bilinear resize:

* **Where the detector is right, both agree with it**: they keep a median 100%
  of its background (p10 98%), so `detect AND model` costs nothing there.
* **The line-art leaks are fixed** by that AND: the girl in black and the face
  get their insides back.
* **The skies are not.** On the wrong flat cards the models keep a median 100%
  of the detector's background too - to a saliency model the sky is behind the
  subject as well. ToonOut alone strikes whole painted scenes but the figure,
  which is a different definition of background, not a better detector.

SAM 3 (`facebook/sam3`; 3.1 changes only video tracking) with eight concept
prompts, each its own query. **"background" is ToonOut's answer at 15x the
cost**: a median 96% of the detector's background on right cards, and a median
28% of `none` images - everything behind the subject. **"sky" / "grass" /
"clouds" do not separate a painted sky from a flat fill**: flagging a card as
a scene when they cover >= 10% of the detector's background flags 9 of 35
wrong flat cards and 9 of 70 right ones, the same nine at every cutoff to 50%.
"sky" fires on plain pale blue or white (0.54-0.64); the sunset, the starry
night and the moon get no mask at all. A flat sky is a flat fill pixel for
pixel, and only context says otherwise.

Rates, fp16:

| Model | Input | img/s |
|---|---|---|
| BiRefNet / ToonOut | 1024 | 7.7 (0.13 s, `bg_saliency.py`'s log) |
| BiRefNet_lite | 512 | 80 (one-off timing loop, not kept) |
| SAM 3, image + 1 prompt | 1008 | 5.5 |
| SAM 3, image + 8 prompts | 1008 | 2.4 (0.19 s vision + 0.22 s prompts) |

ToonOut over the ~3.5M live images without alpha is ~5 days of card;
BiRefNet_lite at 512 is ~12 h but was not scored for quality at 512.

## What follows

Two definitions, two decks. The **fill** (meaningless, safe to make
transparent) stays the border rule, and whether an image has one or is a scene
is a whole-image question for a classifier on the stored vectors once
`f:bg` has ~1,000 answers. The **backdrop** behind a main subject is
ToonOut's, judged on its own terms at `/label?q=fg` (`pad bg --deal-fg`,
150 cards from P(pixel art) >= 0.5, masks in `STORE/fg/`) before a corpus pass
is booked. Line art the detector leaks into is left to the medium and reject
gates. TODO entry 106.

## The second deck read against the models (2026-09-30)

56 cards answered on the three-answer card (27 wrong, 12 scene, 17 right).
`probes/bg_models_cpu.py` ran ToonOut and BiRefNet over them on the CPU, and
`probes/bg_compare.py` drew each card six ways. The counts below come from one
reading of the sheets, so they are approximate.

| Failure of `detect` (~n of 27) | Pixel prototype (`bg_proto.py`) | ToonOut / BiRefNet |
|---|---|---|
| Frame: only the frame struck (5) | Fixed 4. A frame with nothing struck inside is peeled off and the inside read again. | Fixed 5: they strike the fill inside the frame |
| Dither or noise, partly struck (6) | About half. A palette of up to 4 border colours that cover >= 85% | Fixed most. On translucent sprites they strike the sprite as well |
| Bleed into same-colour content (8) | Only through 1-px gaps (opening). An enclosed region of the fill colour, like a black dress in red lines, looks exactly like the gap between two legs | Fixed nearly all: the dress, the line-art face, the hoodie, the olive shirt |
| Scene not seen (~5) | No. Whether the fill covers all four sides does not separate them | No. They strike skies like any fill |
| Sprite sheets, comics | No | No |

**On the 17 right cards ToonOut matches `detect`** and never made one worse.
The prototype's palette did: on 4 of them it also struck a second flat region
(green ground, a black floor, stars, a backpack). So its frame peel is safe and
its palette is not.

What follows: **scene is the one failure no mask fixes**, which is why the card
now asks it on the image alone before showing any strike (a strike across a sky
had drawn WRONG where SCENE was meant; the owner's two sky-over-ground-strip
cards had got one answer each). A canvas image's mask should come from ToonOut
(or BiRefNet_lite, if it scores the same at 512), not from widening the pixel
rule.

## A scene head with no human label, and what is cheaper than ToonOut (2026-09-30)

**Scene.** A logistic on the stored SigLIP2 vectors, fitted on wd-tagger's
weak labels alone (20k lines tagged `scenery|sky|outdoors|indoors` without
`simple background`, 20k the reverse), scores the owner's newest `f:bg`
answers at **AUC 0.939 [0.887, 0.978]**, scene (31) against right (71), and
0.918 [0.866, 0.962] with the 36 wrongs counted as canvas. The same
logistic cross-fitted on those 102 answers alone scores 0.868 [0.772, 0.947],
so the weak labels win by **+0.071 [+0.006, +0.149]**. `scenery` alone as the
positive scores 0.895 [0.815, 0.956]: the tagger's scenery is stricter than
the card's scene and misses the sprite-on-sky cards (17250063, 15206280 at
p = 0.00 and 0.05). The two positives were compared on the same test cards,
so the better one's AUC is mildly optimistic. At p >= 0.5 it catches 26/31
scenes and loses 7/71 right canvases. Only 10 of the 138 cards have a tagger
line, so the test label is not the fit label. (`probes/scene_head.py`)

**Cheaper masks.** Scored against ToonOut at 1024 on the 56 cards of the
earlier CPU run, and on the 21 `f:fg` cards the owner called right on
ToonOut's stored mask (`probes/bg_lite.py`, CPU):

| Model | f:bg IoU median | >= 0.9 | f:fg rights kept at IoU >= 0.9 | CPU s/img |
|---|---|---|---|---|
| BiRefNet_lite @ 512 | 0.862 | 45% | 10/21 | 2.3 |
| BiRefNet_lite @ 1024 | 0.963 | 62% | 11/21 | 8.5 |
| ToonOut @ 512 | **0.975** | **75%** | **15/21** | 3.7 |
| BiRefNet @ 1024 | 0.967 | 71% | - | - |

BiRefNet_lite at 512 is not a stand-in: it reproduces fewer than half of the
masks the owner called right. ToonOut at 512 stays as close to ToonOut at
1024 as full BiRefNet does. A quarter of the pixels suggests a pass of ~1.5 days
instead of ~5, but that is not measured on the card yet.
The owner on frames (same day): either is fine, and a decorative frame struck
with the fill is slightly better.

## P(scene) on every live image, and ToonOut distilled (2026-09-30)

**Scene, stored.** `pad bg --scene` fits the weak-label head (`bg.scene_data`,
`bg.scene_fit`) and writes P(scene) as a `bg:scene` fact on all 7,264,186 live
images with a vector: 52 minutes on cores 8-19, reading the stored vectors and
nothing else. On the owner's 102 answers the stored scores give AUC 0.944, the
probe's number. 23% of live images and 39% of those without alpha score >= 0.5.
The owner's answers do not help the fit. Added at weight 1 to 300 beside the
40k weak labels and cross-fitted, every weight ties the tagger alone: at 10 the
difference is -0.002 [-0.010, +0.004], against the +0.071 by which the weak
labels beat the answers alone (`probes/scene_weight.py`). So the answers stay
a test set, and ordering the deck by the head's uncertainty would buy no fit
and cost an unbiased test, so the deck is not ordered by it.

**Rates on the card** (fp16, `probes/bg_distill.py`, utilisation beside):

| Model | Input | batch 8 img/s | GPU |
|---|---|---|---|
| ToonOut | 1024 | 6.7 | 98% |
| ToonOut | 512 | 28.8 | 99% |
| ToonOut | 384 | 56.2 | 100% |
| BiRefNet_lite | 512 | 36.2 | 97% |
| SegFormer-b0 | 512 | 377 (batch 32; 195 wall, decode-bound) | 38% |

The "80 img/s" for BiRefNet_lite above was a one-off timing and is wrong by
2.2x: lite is 1.3x ToonOut@512, not 3x.

**Quality against ToonOut@1024.** 3,000 random live pixel-art images without
alpha, masked by ToonOut@1024, trained each student; 300 more are held out.
The f:fg yardstick has grown to 107 cards the owner called right on ToonOut's
mask (it was 21 on the CPU run).

| Model | held-out IoU median | >= 0.9 | f:fg rights at IoU >= 0.9 |
|---|---|---|---|
| ToonOut@512 | 0.982 | 77% | **87/107** |
| ToonOut@384 | 0.962 | 67% | 78/107 |
| BiRefNet_lite@512, zero-shot | 0.919 | 53% | 65/107 |
| BiRefNet_lite@512, distilled 4 epochs | 0.978 | 72% | 85/107 |
| SegFormer-b0@512, 3k masks, 20 epochs | 0.959 | 65% | 79/107 |
| SegFormer-b0@512, 20k masks, 20 epochs | 0.969 | 67% | **87/107** |

The 3k SegFormer stopped improving on held-out images while its training loss
kept falling, so it was short of data, not of capacity. On 20,300 teacher masks
(51 minutes of ToonOut@1024 at 7.6 img/s, GPU 99%) it keeps as many of the
owner's rights as ToonOut@512 does. Paired on the 107 cards
(`probes/bg_student_paired.py`), ToonOut@512 keeps 86 and SegFormer-b0 87, with
7 kept only by ToonOut and 8 only by SegFormer. The difference in share kept is
+0.009 [-0.065, +0.084]. So it is a tie, but a loose one: 107 cards cannot rule
out a 6.5-point loss. Against the teacher on 300 held-out random images it is a
step behind, median 0.969 against ToonOut@512's 0.982, with 37 below IoU 0.5
against 30. (The 20k run holds out a different 300 than the 3k run, so read
that comparison as approximate.) Its rate is 258 img/s on the model and 162 wall
at 31% GPU, bound by decode, so a pass is limited by `util.tmap`'s workers, not
by the card.

**Cost of the pass.** Over the ~1.6M non-alpha images with P(scene) < 0.5:
ToonOut@512 is ~15.5 h of card; distilled SegFormer-b0 is ~2.8 h at 162 wall,
plus the 51 minutes of teacher masks already spent. BiRefNet_lite distilled
(~12 h) is not worth it. The student is a probe checkpoint
(`scratchpad/bg_distill_20000/segformer_b0_512.pt`, untracked), so booking it
means moving the weights and the `Student` wrapper into `pad/bg.py` first.

## The mask pass, the student's deck, and the frame peel (2026-09-30)

**The pass** (`pad bg --mask`). It covers live images with P(scene) < 0.5,
which is 5,601,850 rows, not the ~1.6M quoted above. That figure was only the
non-alpha share. The transparent files are in the same set and are boxed from
their own alpha, without the model. It runs at 375 img/s with the GPU at 78%
on the first 51,200 rows, so ~4.1 h. Each image gets a `bg:subject` fact:
`{"bbox", "frac"}` with source `student`, `alpha`, or `unreadable`. The box is
on the grid of the file at `clean_path`. That is not `images.width` when clean
left an oversize original in place: 379134's row says 624 wide, and its file
and its box are 1040 wide. The weights are `STORE/models/bg_student.pt`,
copied from the probe's checkpoint.

**The deck.** 150 fg cards (75 `none`, 75 `flat`) were dealt on the student's
own masks, drawn the same way as ToonOut's first 150 (source `probe:student`
against `probe:toonout`). The two right shares are then directly comparable.

**The frame peel** is in `detect` now, and it is only the peel from
`probes/bg_proto.py`. On the 137 answered bg cards it changes no mask the owner
called right (0/71). It changes 4 of the 35 wrongs and 1 of the 31 scenes. On
the sheet, the fill inside a frame is now struck on the sprite-sheet and
ice-cream cards, which were both wrong before. Behind a frame, `kind` and
`colour` are the canvas's inside it.

## The student's deck, and how far a second labeller agrees (2026-09-30)

**The student ties ToonOut.** The two decks were dealt the same way, and the
owner answered 145 of each. The student's masks got 110/145 right and
ToonOut's got 109/145, a difference of +0.007 [-0.090, +0.103] (bootstrap over
cards). The right bound is a tenth of the deck. That is too wide to call the
two equal, but it rules out the student losing a quarter of ToonOut's rights.

**The fg rules are on the card now** (`label.js`, both the intro text and the
subline). The first 84 cards, labelled blind by a second labeller, agreed with
the owner at kappa 0.44, and 18 of them disagreed mostly on convention: one of
us answered scenes nosubject and the other graded them, and we split on kept
ground and on patterns. The written rules are:

* RIGHT when all that is kept is what the image is about and all that is
  struck is backdrop.
* Ground, floor, shadow or a burrow may stay.
* A stray bit of backdrop standing apart does not make a card wrong.
* On a pattern, every clear subject has to be kept.
* A scene is graded too.
* nosubject is only for when no mask could be right.

**Re-measured on the owner's next 206 cards** (`probes/fg_agreement.py` over
`probes/fg_blind_labels.txt`). The second labeller labelled all 206 blind
under those rules:

| | 3-class kappa | right-vs-not kappa | agree |
|---|---|---|---|
| all 206 | 0.492 | 0.615 | 158 [70%, 82%] |
| student masks (61) | 0.456 | | 45 |
| ToonOut masks (145) | 0.508 | | 113 |

The target was ~0.7, and the rules moved kappa from 0.44 only to 0.49. The
disagreements fall into two groups:

* **Owner right, second wrong (18).** The second labeller counts a drawn
  backdrop object as backdrop kept: a moon behind a figure (6755149), a window
  on the wall (15521423), a disc behind a head (16503836), a skyline
  (6062729). The owner reads those as part of what the picture is about. The
  card now says so: "a backdrop object drawn as part of the picture - a moon,
  a window, a halo - may stay". The clause has not been re-measured yet.
* **Owner nosubject, second wrong (13).** These are scenes and sprite sheets
  with a bad mask. Neither answer puts the card in the scoring set, so this
  group costs kappa and changes nothing that is scored.

**What it leaves:** the second labeller's labels are a flagger and not a
replacement for the owner's. The fg scoring set is the 129 cards both call
right, the 17 both call wrong count against the mask, and 48 are reported as
unclear rather than scored.

**Both labellers re-read the 18 owner-right, second-wrong cards** under the
moon/window/halo clause, each without seeing the other's re-read. The owner
kept 10 as right and moved 8: seven to wrong and 510290 to nosubject. Two of
the eight are the clause's own examples, the moon (6755149) and the skyline
(6062729), so the split was not only about convention. The second labeller's
re-read (`probes/fg_blind_labels_reread.txt`, not blind to the owner's first
answer) moved 15 the other way, and the two re-reads crossed over on seven of
them. So the number that counts is the second labeller's **blind** file against
the owner's current answers:

| second labeller's file | 3-class kappa | right-vs-not kappa | agree | both right |
|---|---|---|---|---|
| `fg_blind_labels.txt` (blind) | 0.595 | **0.730** | 166 [75%, 86%] | 129 |
| `fg_blind_labels_reread.txt` | 0.583 | 0.724 | 168 [76%, 87%] | 137 |

Right-vs-not reaches the ~0.7 target on the blind file. There is one caveat:
only one direction of disagreement was re-asked, so the gain from 0.615 is
partly selection. The re-read file adds nothing, so the scoring set stays the
blind file's 129 both-right cards.

**The deck comparison on the owner's current answers**, 150 cards a side, with
a bootstrap over cards that resamples each deck on its own: student 110/150
against ToonOut 106/150, **+0.027 [-0.073, +0.127]**. The tie holds and the
student's masks stand.
