"""Split `aa`'s blend pixels by run length: an edge is isolated, a ramp is not.

The ambiguity the blind test found is one distinction: a boundary between two
flat regions puts *one or two* blend pixels between them, and a gradient puts a
long unbroken run of them. Same predicate as aa.score, counted by run instead
of by pixel, so it is the same forward pass and no new decode.
"""
import numpy as np
from PIL import Image
from pad.aa import LO, HI, STEP, OFF, MAX_SIDE


def blend_mask(x):
    """aa.score's predicate, as a mask over the interior of each scanline."""
    l, c, r = x[:, :-2], x[:, 1:-1], x[:, 2:]
    d = (r - l).astype(np.float32)
    n = (d * d).sum(-1)
    t = np.where(n > 0, ((c - l) * d).sum(-1) / np.maximum(n, 1e-6), 0.0)
    off = np.abs(c - (l + t[..., None] * d)).sum(-1)
    return (t > LO) & (t < HI) & (n > STEP) & (off < OFF)


def runs(m, maxrun):
    """Fraction of pixels in a blend run of length <= maxrun, per scanline."""
    p = np.zeros((m.shape[0], m.shape[1] + 2), bool)
    p[:, 1:-1] = m
    d = np.diff(p.astype(np.int8), axis=1)
    out = 0
    for row, dr in zip(m, d):
        s = np.flatnonzero(dr == 1)
        e = np.flatnonzero(dr == -1)
        if len(s):
            out += (e - s)[(e - s) <= maxrun].sum()
    return out / m.size


def score(path, maxrun=2):
    im = Image.open(path).convert("RGB")
    if max(im.size) > MAX_SIDE:
        f = MAX_SIDE / max(im.size)
        im = im.resize((max(4, int(im.width * f)), max(4, int(im.height * f))),
                       Image.NEAREST)
    a = np.asarray(im, np.int16)
    if min(a.shape[:2]) < 3:
        return 0.0, 0.0
    iso = ramp = 0.0
    for x in (a, a.transpose(1, 0, 2)):
        if x.shape[1] < 3:
            continue
        m = blend_mask(x)
        i = runs(m, maxrun)
        iso, ramp = max(iso, i), max(ramp, m.mean() - i)
    return iso, ramp
