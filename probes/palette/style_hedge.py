"""Does A hedge on drawing style (part 30, the style token)? Per stroke feature over the read's windows: the drawn
spread over the real spread, the drawn-real Spearman on the same window (how much of the style A reads from its
inputs), and the slope of drawn on real. A spread ratio and slope well under 1 with a real mean gap is a hedge, which
a style token could remove; a full spread with a shifted mean is not.
Usage: python -m probes.palette.style_hedge 'DIR_GLOB' ..."""
import glob
import sys

import numpy as np
from scipy.stats import spearmanr

from pad.gen.judges import STROKE, stroke_feats_links

for pat in sys.argv[1:]:
    d, r = [], []
    for f in sorted(glob.glob(pat.rstrip("/") + "/links.npz")):
        z = np.load(f)
        d += [stroke_feats_links(a, v) for a, v in zip(z["drawn"], z["valid"])]
        r += [stroke_feats_links(a, v) for a, v in zip(z["real"], z["valid"])]
    d, r = np.array(d), np.array(r)
    print(pat, len(d), "windows")
    for k, a, b in zip(STROKE, d.T, r.T):
        sl = np.polyfit(b, a, 1)[0] if b.std() > 0 else float("nan")
        print(f"  {k:10s} gap {(a.mean() - b.mean()) / max(b.std(), 1e-9):+.2f}  spread {a.std() / max(b.std(), 1e-9):.2f}"
              f"  rho {spearmanr(a, b)[0]:.2f}  slope {sl:.2f}")
