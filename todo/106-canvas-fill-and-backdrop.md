# 106. Canvas fill and backdrop: two decks, then a scene head on stored vectors

* **Status quo** - P(scene) is stored for every live image as a `bg:scene`
  fact (`pad bg --scene`; AUC 0.944 on the owner's answers). ToonOut@1024 has
  been distilled into SegFormer-b0 at 512, which keeps 87/107 of the owner's
  fg rights against ToonOut@512's 86 (+0.009 [-0.065, +0.084]) at 162 img/s wall
  against 28.8 (§ 14fg). No mask is stored corpus-wide.
* **Improvement** - store the subject bbox and fraction as facts for the ~1.6M
  non-alpha images with P(scene) < 0.5. Yardstick: the `f:fg` rights at IoU
  >= 0.9 (86/107 for ToonOut@512), read on a fresh fg deck of the student's own
  masks.
* **Code ready** - partial: the scene pass, both decks, `bg.subject`. The
  student is a probe checkpoint (`probes/bg_student.py`); no `pad bg --mask`
  pass, no fact names for bbox or fraction.
* **Time** - ~1h to move the student into `bg.py` with a pass; then ~2.8 h of
  card for the student (or ~15.5 h for ToonOut@512).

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
**2026-09-30, on the card** (§ 14fg). Item 1 of the list below is done:
`bg:scene` is stored on 7,264,186 live images in 52 minutes of CPU. Adding the
answers to the fit ties the tagger alone at every weight, so they stay the test
set and the deck is not ordered by uncertainty. The rates were measured:
ToonOut@512 runs at 28.8 img/s (GPU 99%), and BiRefNet_lite at 36, not the 80
that was quoted. Lite distilled keeps 85/107, but at 1.3x the speed that saves
little. SegFormer-b0 distilled from 20k ToonOut@1024 masks keeps 87/107 on its
own run (86 vs 87 paired) at ~5.6x the wall rate.
**Left**, best first:
1. Move the SegFormer student into `bg.py` (weights under `models/`) and write
   `pad bg --mask` over live, non-alpha images with P(scene) < 0.5. It stores
   the bbox and fraction as facts, not masks. ~2.8 h of card.
2. Deal ~150 fg cards on the student's own masks. With 107 paired cards the
   tie is only [-0.065, +0.084], and its held-out tail is a little worse than
   ToonOut@512's (37 against 30 below IoU 0.5), so the owner reads its misses.
3. Port `bg_proto.py`'s frame peel into `detect`, and only the peel.
