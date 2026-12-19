# § 14ju. A dithered GIF is a lossy file in a lossless container: a near-mode grid with an edge test finds 9.0% of reddit/itch's 200+ colour GIFs on their real grid and none of pixeljoint's (2026-10-20)

TODO 159. `clean._lossy` calls every GIF lossless, so a GIF gets the exact
grid detector. 6VCR's two Reddit GIFs (534897, 537759) were drawn on a clean
4× grid and saved by a video-style encoder:
* a full 252–255 colour palette;
* off-grid pixels within Linf 8 of their block's colour on every frame.

The exact detector read k = 1, and medium:v4 retired both at P 0.44.
`probes/gif_dither.py`.

**Sample.** 400 + 400 live animated GIFs at exact `pixel_scale` 1:
* **suspects:** reddit or itch, ≥ 200 colours;
* **controls:** pixeljoint, which is curated pixel art saved by pixel tools.
  A grid found there is invented on a lossless file.

**Candidates, read on frame 0.**

| rule | suspects k > 1 | controls k > 1 |
|---|---|---|
| clean's tolerant `_detect` (tol 8, FLAT_Q 0.9) | 19 (0.048) | 11 (0.028) |
| near-mode: block medians reproduce ≥ 97% within Linf 16, offset (0, 0) | 112 (0.280) | 18 (0.045) |
| + grid phase from the strong (> 48) changes | 136 (0.340) | 19 (0.048) |
| + ≥ 0.8 of strong changes on the boundaries | 62 (0.155) | 4 (0.010) |
| **+ ≥ 0.9** | **49 (0.122 [0.092, 0.159])** | **4 (0.010 [0.003, 0.025])** |
| + ≥ 0.95 | 45 (0.113) | 3 (0.007) |

The tolerant test is blind to the case that raised this. It needs 90% of
blocks within tol 8, and 6VCR's GIFs have 86% and 78%.

Near-mode alone was carried by flat canvases. The matryoshka vector drawing
(614648) passed with an edge share of 0.087. So did textures, smooth frames,
and sprites on a flat canvas at k = 11 and 14. The edge test removes them.
Testing it inside the k loop lets twice the true k fall through to the true
k.

Two other tests were rejected:
* an exact-agreement floor, because heavily dithered real pixel art sits as
  low as 0.19;
* a busy share over non-constant blocks, on which the matryoshka still
  scored 0.972.

At edge 0.9, all 48 rescues on the sheet are pixel art by eye. Their exact
agreement is p10 0.58 and p50 0.96. 6VCR's two pass at k = 4, with edge
shares 0.99 and 1.0. The 4 control hits have 5–117 colours and 0.96–1.00
agreement. They look like real grids that `features.grid` misses over a few
stray pixels, and none of them has ≥ 200 colours.

**As shipped.** `clean.dither_grid` runs in `restore` on a GIF that the exact
grid leaves at k = 1 and that has ≥ 200 colours. A hit is cleaned as lossy:
block medians at the found phase, then the palette rebuild at WEBP_MERGE 18.
`restore` reads a montage of keyframes rather than frame 0, and through it
the rule finds:
* **36/400 suspects (0.090 [0.064, 0.122])**;
* **0/400 controls (0.000 [0.000, 0.009])**.

Eleven of the 13 frame-0 rescues lost on the montage path have a frame width
or height that is not a multiple of k. Each montage column then holds the
grid at a different phase, and no single phase passes the edge test. A
per-cell phase in `montage` would recover them, and the exact path has the
same limit.

**What it is worth.** Each of the 38 rescued live rows was cleaned both
ways, embedded by SigLIP2 on the CPU, and read by medium v4 and the pref
ridge.

| | k = 1 | real grid | paired diff [95% CI] |
|---|---|---|---|
| P(pixel art) | 0.960 | 0.959 | −0.001 [−0.010, +0.008] |
| pref (1–5) | 2.993 | 3.001 | +0.007 [−0.025, +0.039] |

All 38 rows are over both cuts (0.05 and 0.5) either way. That is expected,
because they are live, so they had already survived the gate. Neither gate
nor taste moves by more than a hundredth of P, a fortieth of a pref point.
The gain is the native grid itself:
* a 4× smaller derived image with its own palette;
* `was_lossy` set, so the generator's `was_lossy = false` tables stop
  drawing a noisy 4× upscale as clean pixel art.

**The retired half is not worth a re-download.** 300 purged rows of each
retiring gate were fetched back by url, and 598 of 600 still served the
same bytes:

| retired by | rescued | P ≥ 0.5, k = 1 → grid |
|---|---|---|
| medium:v4:gate (8,825 in the population) | 1/300 (0.003 [0.000, 0.018]) | 0 → 1 of 1 (P 0.47 → 0.74) |
| reject_gate (9,607) | 7/298 (0.023 [0.009, 0.048]) | 3 → 4 of 7 |

That projects to about 30 rows back from each gate for an 18,400-url pass.
The gates mostly retired GIFs that are not dithered upscales. 6VCR's two
were the exception, and the owner's 5 had already restored them.
