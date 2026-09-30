# 106. Canvas fill and backdrop: two decks, then a scene head on stored vectors

* **Status quo** - `bg.detect` finds the canvas fill and is right on 101 of
  141 cards [63%, 79%]; ~16 of the 39 wrongs are painted skies that no pixel
  model separates from a flat fill, BiRefNet, ToonOut and SAM 3 included
  (§ 14fg). `/label?q=bg` now answers right / wrong / `scene` (`f:bg`), with
  ~98 fresh cards plus the 40 old wrongs asked again. `/label?q=fg` holds 150
  ToonOut backdrop cards (75 `none`, 75 `flat`, P(pixel art) >= 0.5), answered
  right / wrong / `nosubject` (`f:fg`). Both sit in the default deck after
  `again`. Nothing is stored corpus-wide.
* **Improvement** - (a) a fill-or-scene head (logistic or LightGBM on SigLIP2
  plus `detect`'s kind and fraction) once `f:bg` has ~1,000 answers; yardstick:
  held-out accuracy on `scene` against the rule's 72%, with a CI. (b) Book
  ToonOut's corpus pass (~5 days of card over ~3.5M non-alpha images, or
  BiRefNet_lite at 512 in ~12 h after scoring it on the same deck) only if
  `f:fg` says right on >= 80% of the 150; store the subject bbox and fraction
  as facts, not masks.
* **Code ready** - partial: both decks, `pad bg --deal` / `--deal-fg`,
  `bg.toonout` / `bg.subject`. No head, no corpus pass.
* **Time** - ~2 labelling sessions for the decks; the head is ~2h CPU once
  labels exist; `pad bg --deal PER` deals more bg cards on CPU.

**2026-09-30** - the card now asks scene *first*, as a property of the image:
a sky, ground, sea or room that would be lost if it went transparent is
`scene` whatever was struck, and right / wrong judge the strike only on the
rest. So a `scene` on a `none` card still counts as the detector right when
its accuracy is read.

**2026-09-30, later** (§ 14fg). The card asks SCENE / CANVAS on the image alone
and shows the strike only after CANVAS. On 56 answered cards ToonOut fixes the
frame, dither and bleed wrongs and breaks no right card, and fixes no scene.
So the plan is now: (a) the scene head, as before, then (b) ToonOut's mask for
what the head calls canvas, rather than a corpus pass over everything.
`probes/bg_proto.py`'s frame peel is safe to port into `detect`, but its palette
is not. **Next**: score BiRefNet_lite at 512 on these cards; if it matches
ToonOut, the pass is ~12 h instead of ~5 days.
