# § 14ho. The stacking weight is one half: no w in [0.3, 0.7] beats it on a second author sample (2026-10-09)


Entry 98's cheap extra. "Stacked" is `[unit(siglip2), unit(visreg)] / sqrt(2)`,
which is w = 1/2 of `[w * siglip2, (1 - w) * visreg]`, and that weight was
never tuned: entry 98's table is the score at that one point.

w is picked on authors the scored sample is not: `visreg_eval.authors` under
seed 1, skipping the 1,500 it draws first, so 1,500 other held-out pixilart
authors (12,267 images). Frames and proved variants are read at each w and do
not vote. mAP@10, each w paired against w = 1/2 on the same rows, 95% label
bootstrap (`probes/visreg_stack_w.py`, `step-0070600.pt`):

| w (SigLIP2's share) | authors2, 12,267 / 1,500 | variants, 3,931 / 1,728 | frames, 3,667 / 1,000 |
|---|---|---|---|
| 0.3 | -.0072 [-.0103, -.0039] | -.0625 [-.0692, -.0557] | -.0041 [-.0075, -.0009] |
| 0.4 | -.0004 [-.0024, +.0017] | -.0358 [-.0402, -.0312] | -.0012 [-.0033, +.0007] |
| **0.5** | **.2750** | **.7717** | **.8998** |
| 0.6 | -.0061 [-.0083, -.0038] | +.0393 [+.0338, +.0451] | -.0008 [-.0035, +.0018] |
| 0.7 | -.0196 [-.0230, -.0164] | +.0688 [+.0606, +.0779] | -.0031 [-.0067, +.0004] |

Against SigLIP2 alone, w = 1/2 is +.0370 [+.0327, +.0414] on the second author
sample - the first sample's +.037 [+.033, +.041] again, on authors it never
saw - then -.0853 [-.0958, -.0758] on variants and +.0118 [+.0070, +.0166] on
frames.

**Read with the bounds.**

* **Nothing beats 1/2 where it is tuned.** 0.4 is the same within ±.0024,
  which is a fifteenth of what stacking is worth over SigLIP2 (+.037); 0.3,
  0.6 and 0.7 are each below it with an interval clear of zero. The untuned
  weight was the right one, and the author gain replicates.
* **The variants loss can be bought back, at the author gain's expense.**
  w = 0.7 takes variants from -.085 to -.0165 [-.0205, -.0130] against
  SigLIP2 and costs authors -.0196, half of what stacking earns there. That
  is a trade and not a tuning, and entry 98 already declines it the cheap
  way: suspicion takes the union of the SigLIP2 and stacked top-k, and
  recolours are proved by hash.
* **Frames are flat**: every w from 0.4 to 0.7 is within .0035 of 1/2.

The variants set is 3,931 rows where entry 98's table had 4,929: only rows
with a cache row and a stored SigLIP2 vector today.

**Rate.** The visreg forward pass on cores 8-19 with the card left alone
(`PAD_DEVICE=cpu`, 12 threads): 38.9 img/s on the authors' cached rows, 20.2
on the variants', 9.7 on frames encoded from files - 15 minutes in all. The
first attempt read 14.7 img/s on the same author rows two hours earlier, so
the figure moves 2.6x with what else is on the machine and is not a rate to
plan a corpus pass on; the card's 2,208 img/s is.
