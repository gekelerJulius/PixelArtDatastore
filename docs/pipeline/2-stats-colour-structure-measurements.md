# 2. `stats` — colour and structure measurements


Records plain per-image statistics (brightness, contrast, saturation spread,
colour cast, colourfulness, hue concentration, edge density, entropy, …). These
feed the outlier view, which turns each axis into a robust z-score
(median/MAD — a corpus full of oddities would otherwise widen its own yardstick
until nothing looks odd) and sums the deviation past `MILD`. Deliberately not a
max: mildly weird on eight axes deserves review as much as extreme on one.

`noise` is the axis added last and the one that is not about the drawing: the
median distance from a pixel to its own 3x3 median, which is **0 at the corpus
p95 and 1 at the p99** because pixel art is flat between its edges. A grain or
noise overlay reads 8 to 18, and until this existed those images landed in the
outlier list on `n_colors` and `entropy` — which is what an ordinary painting
scores too, so there was no way to tell "not pixel art" from "pixel art with
something sprayed over it". Nine 192x192 windows rather than the frame: a
single centre window misses an overlay that covers only part of a wide image.

Note the pending predicate in the table above. `stats` is the one stage whose
"done" is a *column* and not the existence of a row, because a new axis leaves
every already-measured row pending until it is refilled; the all-NULL row that
marks an unreadable image still counts as done, or it would starve every
cheaper stage forever.
