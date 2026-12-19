# What the corpus is, measured

part of [The student's training recipe, reviewed before the 48-hour corpus run
(2026-10-24)](../student-recipe-review.md) · next: [What changed](02-what-changed.md)

* **Size mix** (the 1,117,925 rows up to 512 px, longest side): 16-64 px is 5.7% of images, 64-128 is 44.6%, 128-256 is
  22.0%
  and 256-512 is 27.6%. By pixels the 256-512 band is **75.5%**. The bucket draw is proportional to image count,
  so every image gets about equal compute, and about half the steps fall on images of 128 px and up. Scenes, which
  are the owner's priority (owner's 5s are p50 400 px), get the most tokens per step without any reweighting.
  Kept.
* **Where each band is decided.** For each size band, the native-grid band table gives the median logit-t at
  which each radial frequency band's SNR crosses 1, so each column is the point where the noise has erased that band:

  | side band | med side | DC | 1-2 | 2-4 | 4-8 | 8-16 | 16-32 | 32-64 | 64-128 |
  |---|---|---|---|---|---|---|---|---|---|
  | 16-32 | 24 | 2.09 | 0.93 | 0.02 | -0.71 | -1.17 | -1.36 | | |
  | 32-64 | 40 | 2.66 | 1.38 | 0.49 | -0.38 | -1.05 | -1.44 | -1.63 | |
  | 64-128 | 100 | 3.61 | 2.25 | 1.36 | 0.41 | -0.46 | -1.21 | -1.69 | -2.00 |
  | 128-256 | 157 | 4.09 | 2.41 | 1.61 | 0.77 | -0.11 | -0.88 | -1.58 | -1.97 |
  | 256-512 | 300 | 4.80 | 2.97 | 2.17 | 1.33 | 0.46 | -0.38 | -1.21 | -1.85 |

  The layout bands (DC to 4-8 cycles) climb about 0.7-0.9 in logit per e-fold of side. The pixel bands (32+ cycles)
  barely move, because a pixel is a pixel at any canvas size. The middle of the table rises about 0.3 per e-fold.
* **Captions naming left or right: 2.5%.** Horizontal flip is the medium's free augmentation (CLAUDE.md, "Augment
  inside the medium"), but on these rows it teaches the wrong side.
* **Caption truncation at N_TXT 128: under 0.24%** of corpus captions exceed it. A non-issue, so it was not changed.
* **Held-out leak: 15 of scene128's 128 scenes** had a `dupe_edges` row (a suspected copy, recolour or frame) to a
  corpus training row. The id filter in `rows()` cannot see these.
