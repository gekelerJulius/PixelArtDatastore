## 14fp. A model labelling the medium card: right when it says pixel art, and the owner's older "pixel art" meant something looser

*2026-09-29, blind samples in the session scratchpad (not a probe: the labels
are a model's, written in the conversation before the owner's were opened),
`probes/wd_medium.py --read`. Entries 100, 76.*

**The protocol.** Cards with an owner's `human_medium` answer were drawn by
`md5(id || seed)`, and their answers were sealed to a file the labeller could
not see. The labeller read 4-per-sheet contact sheets: each image whole, plus
its central 120 native pixels, integer-NEAREST enlarged on grey 128. It
committed to one of the four answers per card. Scoring folds TRUE into pixel
art and the kinds into not (`medium.fold`).

| sample | labeller | pixel vs rest | 3-way | precision on pixel | recall on pixel |
|---|---|---|---|---|---|
| 1 (40, uniform) | Opus 5.5 | 35/40 [0.732, 0.958] | 28/40 | - | 2/7 |
| 2 (40, uniform) | Opus 5.5 | 35/40 [0.732, 0.958] | 26/40 | - | 4/9 |
| 1+2 | Opus 5.5 | **70/80 [0.782, 0.938]** | | **6/6 [0.541, 1.0]** | 6/16 |
| 3 (96, 48 owner-pixel + 48 rest) | Opus 5.5 | 61/96 [0.531, 0.731] | 50/96 | 18/23 [0.563, 0.925] | 18/48 [0.240, 0.526] |
| 3 | Sonnet 5 | 64/96 [0.563, 0.760] | 56/96 | 24/32 [0.566, 0.885] | 24/48 [0.352, 0.648] |

The two models agree on 79/96 [0.732, 0.893] of sample 3.

**Sample 3's drop is the labels, not the labeller.** Its owner-pixel half
includes images that are not pixel art on any reading of the pixels. There
are 3D renders, Plants vs Zombies paintings, Paper Mario, Danganronpa art, a
painted gacha icon, blurry 64px item icons and a UI banner. Most of these
answers were given 2026-09-21 and 09-14/15, with no deck. Asked, the owner
confirmed that the older "pixel art" was partly a looser definition, closer to
"a raster game asset". The uniform samples 1 and 2 held few of these images,
so they read high. Sonnet's higher recall comes from sharing that loose
reading (it called PvZ and Paper Mario pixel art). It also calls clear cases
erratically: a clean pixel-art vase it called not, and a blurry circle it
called *true* pixel art. It is not the better labeller of the two.

**What follows.** A model's "pixel art" is trustworthy where it says it: 6/6
and 18/23. Its recall is a third to a half, so it cannot write labels alone,
and nothing is scored against old owner labels until those labels mean one
thing. The owner's resolution:

* **The four answers are one axis.** `medium.SCORE` places true pixel art at
  1, pixel art at 2/3, borderline at 1/3 and everything else at 0.
  `medium.pixelness` is the recency-weighted mean over an image's answers,
  with the newest counting twice the oldest, as `answers.share` weighs them.
  An old "pixel art" is therefore 2/3 rather than 1, with no rewrite of the
  log.
* **Every plain "pixel art" from before `TRUE_SINCE` is re-asked.**
  `pad reask --deal medium --split` dealt 717 cards to the front of
  `/label?q=again`; they are 747 resolved labels less those whose file is gone
  or which were answered today. A "true pixel art" answer then lifts the image
  toward 1. A "borderline" answer retires it, as `answers.RETIRE` already does.

Nothing trains on `pixelness` yet. `medium.fit` still reads `labels`, and
`labels` drops borderline. Whether the head should regress on the score is
measured after the split deck is answered.

**The WD tagger is no second opinion.** WD EVA02-L v3's `selected_tags.csv` has
no `pixel_art` tag, so the probe's first read was 0.0 on all 4,260 images. The
tags it does have are near chance against the folded label over all cards:
`pixelated` **0.550 [0.525, 0.574]**, `oekaki` 0.558 [0.533, 0.582],
`dithering` 0.493 [0.471, 0.515]. On the 71 re-asks that flipped between pixel
art and not, it sides with the newer answer 32/71. Its 6/6 on the ranked band
is flips *to* not, where a tag that is almost always under 0.35 agrees by
default.
