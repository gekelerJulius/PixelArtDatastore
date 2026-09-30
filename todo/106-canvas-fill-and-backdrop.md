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

**2026-09-30, measured on the CPU** (§ 14fg). *Scene head*: a logistic on the
stored SigLIP2 vectors, fitted only on wd-tagger's `scenery|sky|outdoors|indoors`
against `simple background`, scores the owner's answers at AUC 0.939 [0.887,
0.978]. That beats a fit on the 102 answers themselves by +0.071 [+0.006,
+0.149], so the head does not wait for 1,000 answers. *Masks*: BiRefNet_lite at
512 is ruled out (it keeps 10/21 of the ToonOut masks the owner called right,
median IoU 0.862). ToonOut at 512 keeps 15/21 and is as close to ToonOut at
1024 as BiRefNet is. *Frames* (owner): either is fine, and struck with the fill
is slightly better, so ToonOut keeping a frame is not a failure. The
checker-only fg cards were masks dealt before a re-clean moved `clean_path`
(3/150). `bg_png` now strikes the original, or resizes the mask with NEAREST.
**Left**, best first:
1. `bg.scene`: fit the weak-label head (plus the `f:bg` answers, weighted, as
   they arrive) and store P(scene) as an `image_facts` row corpus-wide. It is
   one matmul over stored vectors (`dupes.vectors` + a logistic), so minutes
   of CPU, not a card pass. Re-score on the two-step card's fresh answers,
   which are clean of the old sky-as-wrong confusion. Order `/label?q=bg` by
   uncertainty near p = 0.5.
2. Measure ToonOut at 512 on the card (img/s beside `nvidia-smi`), then book
   the mask pass only over live, non-alpha images with P(scene) < 0.5. Store
   the bbox and fraction as facts, not masks.
3. Fine-tune, only if 2 costs too much: distil ToonOut@1024 into BiRefNet_lite
   at 512 on ~20k teacher masks (~45 min of card to make). Augment inside the
   medium (flips, right angles, integer scales). Yardstick: the 21 fg rights
   at IoU >= 0.9, above lite's 10/21 and near ToonOut@512's 15/21.
4. Port `bg_proto.py`'s frame peel into `detect`, and only the peel.
