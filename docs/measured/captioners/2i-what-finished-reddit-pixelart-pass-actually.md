# § 2i. What the finished `reddit:PixelArt` pass actually bought (2026-09-04)


The slice is done — 253,260 rows, 0 pending, finished 09:55. Entry 0 predicted
the win from a 529-label ruler; here it is measured on all 868, per source,
which is the yardstick that entry named and is now `pad bench caption
qwen3-vl,florence2 --set opus -n 1000 --by-source`.

| source | n | qwen3-vl | florence2 | delta |
|---|---|---|---|---|
| `hf:lpc-4view` | 40 | 0.800 | 0.375 | **+0.425** |
| `pxart` | 41 | 0.439 | 0.171 | +0.268 |
| `reddit:gamedevscreens` | 51 | 0.340 | 0.180 | +0.160 |
| `reddit:IndieDev` | 78 | 0.380 | 0.225 | +0.155 |
| `searx:pixel art` | 53 | 0.359 | 0.205 | +0.154 |
| `freepixel` | 80 | 0.468 | 0.342 | +0.126 |
| `reddit:PixelArt` | 79 | 0.451 | 0.338 | +0.113 |
| `itch` | 78 | 0.314 | 0.229 | +0.085 |
| `hf:opengameart` | 36 | 0.095 | 0.048 | +0.047 |
| `sprites-5class` | 78 | 0.295 | 0.269 | +0.026 |
| `pixelgpt` | 78 | 0.244 | 0.256 | **-0.012** |
| `reddit:AnimatedPixelArt` | 58 | 0.309 | 0.327 | **-0.018** |
| `reddit:PixelArtNSFW` | 55 | 0.321 | 0.358 | **-0.037** |
| `searx:things` | 56 | 0.691 | 0.745 | **-0.054** |
| **pooled** | **861** | **0.387** | **0.296** | **+0.091** |

Three things this changes.

**The pooled gain is +0.091, not +0.131.** Both are the same measurement on
different rulers - § 2c's set has grown from 529 labels to 868 - and +0.091 is
inside the old CI [+0.086, +0.177], at its bottom. The entry is still the best
buy on the list; it is worth about two thirds of what the list said, and the
number to quote from now on is this one, because it rests on 861 scored rows
rather than 529.

**Four slices go the other way, and averaging hid them.** `searx:things` is a
clear loss (0.691 against 0.745) and NSFW, AnimatedPixelArt and pixelgpt are
small ones. Entry 0's original table called pixelgpt and NSFW "tie" from the
smaller ruler; they are not ties, they are places to leave florence2 alone.
This is the whole argument for scoring per source: the pooled +0.091 is an
instruction to recaption everything, and that instruction is wrong for 7,052
images.

**The best remaining buy is `reddit:IndieDev`, not `hf:opengameart`.**
opengameart is 350,816 images - 41% of the corpus and by far the largest
un-recaptioned slice - and it is still not worth running, because at 0.095
against 0.048 both captioners are failing on it and the *absolute* level is
what a downstream stage consumes. Ranking by rows x delta puts IndieDev
(42,028 x 0.155) first and the five winning slices together at **7.2h of card**
at § 14f's 200 img/min. The whole of entry 0's remaining backlog is now
smaller than the slice that just finished.

**Coverage caveat.** `--by-source` reads stored captions and does not caption
what is missing, unlike `bench.captioners`. Coverage was >= 0.94 on every row
of this table except `hf:opengameart` (0.86), whose 0.095 is therefore ~14% low
and changes no conclusion. Read that column before trusting a row.
