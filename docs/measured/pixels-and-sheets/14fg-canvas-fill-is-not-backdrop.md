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
