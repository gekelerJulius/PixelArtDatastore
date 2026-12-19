# § 14et. Snow: a canvas of random pixels is the one thing whose neighbours are strangers - 0 of 18,273 random live rows wrongly caught, 3,129 canvases among the outliers (2026-09-23)

Pixilart's "EVERYBODY ADD A PIXEL! WE CAN DO THIS!!" and "ANYONE WHO READS
MUST ADD A DOT" chains are a canvas of uniform random colour, usually under a
text banner, sometimes with a doodle on it. The owner was rejecting them from
`/outliers` by hand. They score high on `noise`, `edge_density` and
`colorfulness`, but so do grain overlays, dithered gradients and busy
paintings, so no cut on an outlier axis separates them.

**The rule** (`pad/snow.py`). Per 16px tile of the native grid, take the mean
L1 distance between neighbouring pixels over the mean distance between the
tile's pixels and a shuffle of themselves. In a drawing, neighbours are more
alike than strangers (< 1). In noise they are exactly as alike (1). A
two-colour checker is about 2. A tile counts as static when the ratio is in
[0.9, 1.15], >= 95% of its neighbour pairs differ, the shuffle distance
is > 80, and no shift of 2-4 pixels in x or y brings a pixel closer than 0.7x
the shuffle distance (the lag veto, below). Only fully opaque tiles count. An image is static at >= 60% of its
tiles, or at 100% when it has fewer than 16.

| Set (`probes/snow.py`) | measurable | static >= 0.6 |
|---|---|---|
| the owner's 160 latest manual rejects | 142 | 58, all noise canvases (the misses are below) |
| random live, 20,000 rows | 18,273 | **10, all canvases (0 false positives; 95% ub 1.6e-4)** |
| live, edge_density > 0.75 and noise > 20 | 4,033 | 3,129 |

Looking at the images:

* **The first loose rule was wrong in a way the rejects could not show.**
  Ratio > 0.8 and busy > 0.9, over tiles with any opaque pixel, flagged 25
  random live rows at >= 70%. The extras were a Ragnarok-style isometric map
  sheet (2626303-14), textured sprites on grey (2752399-405) and fire sprites.
  All of them are small textured shapes on transparency, scored on their
  partly-clear edge tiles at a ratio of 0.85-0.9 and a shuffle distance of
  55-66. Counting only whole opaque tiles and tightening the ratio to >= 0.9
  removed every one.
* **The 60-80% band was read card by card** (48 random of its 929 in the hot
  set). All 48 were canvases, including doodles and "slay" lettering drawn on
  static.
* **The 25-60% band is mixed and stays with a person.** It has Super Mario
  Bros title screens behind a CRT filter, a painting of a guitarist with a
  grain overlay and a grey photo with a cat, next to more canvases.
* **Misses.** Three JPEG'd pencil sketches over grey noise (9090640/15/41,
  reddit-authors) have a ratio of 0.84, because the noise was smoothed before
  upload. A 20x20 canvas has no whole 16px tile. A few chains are mostly
  doodle. All of these remain in `/outliers`.
* **Grid.** The rule reads `clean`'s native grid. Noise enlarged 2x with no
  grid restored has equal neighbours and reads as art (`tests/test_snow.py`
  pins this).

**Cost.** `snow.of` is 7.05ms an image on one P-core, over 400 random live
files. That is +6% on `pixels.of_image`'s 118.6ms. The first version was
10.5ms, and most of that was `.sum(-1)` over the 3-wide channel axis, which is
the same finding as `outliers.measure`'s edges. It samples at most 1,024
tiles (a share within about 1.5%).

**Deployment.** `measure` writes `image_stats.snow` and retires at the cut
(`snow: ...`, purge tier deterministic) from both of its call sites, the
stage and `clean._derive`. Rows measured before the column existed are
backfilled by `pad snow` over `edge_density >= 0.5`. Every static image in
these sets was >= 0.79, and the backfill covers 150,369 live rows, not 6.5M
re-decodes.

**Revision: the floor and the lag veto (2026-09-24).** The first rule had
retired 151 live rows. Three of them were art: 14454657, 14490449 and
14464654. They were caught on periodic texture (CRT masks and dither with a
period of 2-4 px) and on ±30 grain. The distance between a pixel and its
neighbour one step away matches a shuffle on both kinds. Two changes fix
this. The shuffle-distance floor goes from 40 to 80. The lag veto keeps a
tile when any shift of 2, 3 or 4 pixels matches it better than 0.7x the
shuffle distance, because noise matches no shift. The revised rule loses 22
of the first rule's 3,126 hot-set canvases and flags none of the three. It
re-scored the 151: the 3 are restored and 148 stay retired
(`tests/test_snow.py::test_filters_and_grain_are_not` pins the CRT mask and
the grain). Stale scores were cleared (74,347 live rows) and re-backfilled.

**Backfill result.** 3,179 live rows score >= 0.6, and 3,167 of them are
pixilart. Another 150 score 0.5-0.6. 53,890 rows are -1, mostly spriters
(46,902); these are sheets with no whole opaque 16px tile
(`of` returns None). About 130 of the flags were read on contact sheets. Most
were canvases: the 0.60-0.65 band (728 rows) is almost all "ANYONE WHO READS
MUST ADD A DOT", and 0.85+ (2,019) is static. **Seven were real images.**
Three are grain or dither illustrations from sources other than pixilart:
487193 (0.79), 541118 (0.65) and 8384957 (Sonic on a dithered field, 0.72).
Those are 3 of the 12 non-pixilart flags. Four are character drawings on
static: 11371540, 11371623, 13238628 and 12365137 (all 0.60). No cut
separates them, because the canvases start at 0.60, below the art. So
**`pad snow --apply` is not run**. The live rule keeps retiring arrivals (252
`snow:` rejects on 2026-09-24), and TODO 97 re-scores them once the rule
spares art.
