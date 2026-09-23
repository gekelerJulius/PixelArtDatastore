"""Is this image dithered? A 2x2 checkerboard count on the native grid.

`stats.dither` exists for one reason: `dither` is 10% prevalence, so a uniform
label deck buys about one positive per ten cards and the answer key had **9 of
them** - every AUC on it +-0.19 wide (TODO entry 32). Ordering a sub-deck by
this score fills the minority class in tens of cards instead of hundreds.

**AUC 0.785 [0.602, 0.968]**, and five richer features were tried and lost
(docs/measured/attributes.md § 14ab): multi-scale lattice steps 1-4 (0.777), quarter-tone
Bayer windows (0.746), isolated specks (0.712), autocorrelation of the high-pass
residual (0.573), and peak-to-median of the high-frequency power spectrum
(0.404 - worse than chance). The spectral failure is the instructive one: pixel
art is *already* periodic, so peakiness separates nothing, and the constraint
that does work - the two alternating colours being close - is thrown away before
a spectrum starts. "Try more scales" was the wrong axis.

Two traps this cost. `clean_path` is **already** at the native grid, so dividing
by `pixel_scale` again takes the AUC to 0.632. And `351173` is stipple, not a
lattice: it scores exactly 0.0000 here, `specks` sees it, and `specks` is 0.86
on photographs, so that footprint is only reachable behind the notpix gate.
"""
import numpy as np
from PIL import Image

from .features import small

# |dRGB|_1 between the two alternating colours. A checkerboard of two *unrelated*
# colours is a chequered floor tile, not dithering; the whole point of dithering
# is that the eye is meant to average the pair into one tone.
NEAR = 120
# a failed decode, so the row leaves the pending set rather than starving every
# stage below it (CLAUDE.md: a row that fails permanently has to be healed or
# retired). Negative, not 0.0, because 0.0 is a real answer - stipple scores it.
FAILED = -1.0
# 116 img/s corpus-wide is measured at this cap; the lattice is a local property,
# so a 12000px sheet costs nothing extra by being read small.
MAX_SIDE = 1200


def of(a):
    """Fraction of 2x2 windows that are a near-colour checkerboard, over an
    int16 RGB array (`features.small`). The array form is what lets one decode
    answer this and `aa` together - see pad/pixels.py."""
    if min(a.shape[:2]) < 2:
        return 0.0
    tl, tr, bl, br = a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]
    return float(((tl == br).all(-1) & (tr == bl).all(-1) & (tl != tr).any(-1)
                  & (np.abs(tl - tr).sum(-1) <= NEAR)).mean())


def score(path):
    """`of` over one file, for a probe or a test with no stage around it."""
    return of(small(Image.open(path).convert("RGB"), MAX_SIDE))
