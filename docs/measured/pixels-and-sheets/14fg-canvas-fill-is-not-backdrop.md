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
