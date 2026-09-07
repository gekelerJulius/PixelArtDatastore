"""Is this image anti-aliased? Deterministic candidates, scored on the key.

The free columns are weak (n_colors AUC 0.681, true_colors 0.583), so the
question is whether a purpose-built feature beats them. Two footprints:

  `blend`  - an AA pixel is a *mix*: its colour sits on the segment between two
             of its own neighbours' colours and equals neither. Dithering fakes
             the same tone with alternating pure pixels, so this is the
             complement of dither.py's checkerboard, not a variant of it.
  `tail`   - AA needs one blend colour per edge slope per colour pair, so the
             palette grows a long tail of colours holding a few pixels each.
"""
import sys
import numpy as np
from PIL import Image

MAX_SIDE = 512   # a local property; a 4000px sheet is read small like dither.py


def arr(path):
    im = Image.open(path).convert("RGB")
    if max(im.size) > MAX_SIDE:
        f = MAX_SIDE / max(im.size)
        im = im.resize((max(4, int(im.width * f)), max(4, int(im.height * f))),
                       Image.NEAREST)
    return np.asarray(im, np.int16)


def blend(a):
    """Fraction of pixels lying between their left/right or top/bottom neighbour."""
    out = 0.0
    for x in (a, a.transpose(1, 0, 2)):
        l, c, r = x[:, :-2], x[:, 1:-1], x[:, 2:]
        d = (r - l).astype(np.float32)
        n = (d * d).sum(-1)
        t = np.where(n > 0, ((c - l) * d).sum(-1) / np.maximum(n, 1e-6), 0.0)
        proj = l + t[..., None] * d
        off = np.abs(c - proj).sum(-1)
        mid = (t > 0.15) & (t < 0.85) & (n > 400)   # a real colour step, not noise; off<15 beats off<30 at every
        # other setting of the grid (0.763-0.807 AUC over 54 combinations)
        out = max(out, float((mid & (off < 15)).mean()))
    return out


def tail(a):
    """Share of pixels in colours that are rarer than 1 in 400."""
    q = (a[..., 0].astype(np.int32) << 16) | (a[..., 1] << 8) | a[..., 2]
    _, c = np.unique(q, return_counts=True)
    return float(c[c < max(2, q.size // 400)].sum() / q.size)


def ncol(a):
    q = (a[..., 0].astype(np.int32) << 16) | (a[..., 1] << 8) | a[..., 2]
    return float(len(np.unique(q)))


FEATS = [blend, tail, ncol]

if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score
    from pad import db as dbmod
    d = dbmod.connect()
    rows = d.execute(
        "SELECT a.value, i.clean_path FROM attributes a JOIN images i ON i.id=a.image_id"
        " WHERE a.attr='edges' AND a.value!='unclear' AND i.clean_path IS NOT NULL"
    ).fetchall()
    y = np.array([r["value"] == "anti-aliased" for r in rows])
    X = np.array([[f(arr(r["clean_path"])) for f in FEATS] for r in rows], np.float32)
    print(f"n={len(y)}  {y.sum()} anti-aliased")
    for k, f in enumerate(FEATS):
        auc = roc_auc_score(y, X[:, k])
        print(f"  {f.__name__:8s} AUC {max(auc, 1 - auc):.3f}"
              f"{'  (inverted)' if auc < 0.5 else ''}")
    np.savez("scratchpad/aa.npz", X=X, y=y)
