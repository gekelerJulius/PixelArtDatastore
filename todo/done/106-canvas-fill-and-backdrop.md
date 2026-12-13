# 106. Canvas fill and backdrop: two decks, then a scene head on stored vectors

* **Status quo** - `bg:scene` (P(scene), AUC 0.944) is stored on every live
  image. `bg:subject` (the subject's bbox and fraction) is being written for
  the 5.6M images with P(scene) < 0.5 by `pad bg --mask`, which uses
  SegFormer-b0 distilled from ToonOut, or the file's own alpha. `detect` peels
  frames. 150 fg cards are dealt on the student's masks (§ 14fg).
* **Improvement** - know whether the student's masks are as good as ToonOut's.
  Yardstick: the student deck's right share against the ToonOut deck's
  107/150, drawn the same way.
* **Code ready** - yes: the decks, the pass, and the student in `bg.py`.
* **Time** - 150 cards of the owner's time; nothing of the card.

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
**2026-09-30, the pass** (§ 14fg). The student and its weights are in
`bg.py` and `STORE/models/bg_student.pt`. `pad bg --mask` covers 5.6M rows,
not 1.6M, because the alpha files are boxed too, at 375 img/s (~4.1 h). The
frame peel is in `detect`: it changes 0 of 71 right bg cards and 4 of 35
wrongs, fixing frames. **Left**: read the new fg deck
(`source = 'probe:student'`) against the ToonOut deck. If it holds, the entry
is done. If it does not, rerun `--mask` on ToonOut@512 for the rows the owner's
misses point at, not for the corpus.
**2026-09-30, the student's deck** (§ 14fg). It ties ToonOut: 110/145 right
against 109/145 (+0.007 [-0.090, +0.103]), so the student's masks stand. The
fg rules are written on the card. A second labeller labelled the owner's 206
newest cards blind and agrees at kappa 0.49 (right-vs-not 0.615, up from 0.44):
a flagger, not a replacement. Scoring set = both right (129), unclear = the 48
disagreements. The owner's "drawn moon/window/halo may stay" clause was added
after that measurement. **Left, to continue**: (1) re-read the 18 owner-right,
second-wrong cards under the new clause (`probes/fg_agreement.py` lists them)
and see whether kappa reaches ~0.7; (2) if the entry closes, move it to
`todo/done/`.

**2026-09-30, the 18 re-read under the moon/window/halo clause.** The second
labeller re-read them and moved 15 to right, leaving 3 wrong: 8314651 keeps a
flat yellow half of the backdrop, 12616996 cuts off the snowman's base, and
14844888 keeps the red backdrop. Scored against `probes/fg_blind_labels_reread.txt`,
right-vs-not kappa is **0.772** (3-class 0.615), agreement 173/206 [78%, 89%],
and both-right is 144. This is an **upper bound**. The re-read was not blind:
the second labeller knew the owner had called all 18 right. The owner's own
re-read is dealt at the head of `/label?q=fg`. **Left**: once the owner has
answered those 18, rerun `fg_agreement.py` on the re-read file. If kappa holds
at ~0.7, the entry is done.

**2026-09-30, closed.** The owner re-read the 18 as well: 10 stayed right and
8 moved (seven to wrong, 510290 to nosubject), among them the moon and the
skyline that the clause names as examples. The second labeller's blind file
against the owner's current answers gives right-vs-not **0.730** (3-class
0.595), which meets the target, and the non-blind re-read file adds nothing
(0.724). Scoring set: the 129 cards both call right. On the owner's current
answers the student's deck is 110/150 against ToonOut's 106/150
(+0.027 [-0.073, +0.127]), so the student's masks stand (§ 14fg).
