"""Border-shape gap per read dir (part 29): each stroke feature's drawn-minus-real mean over the real windows' spread,
from the links each read saved (links.npz). Says whether A's too-few turns survive when half the links are given.
Usage: python -m probes.palette.turn_gap 'DIR_GLOB' ..."""
import glob
import sys

import numpy as np

from pad.gen.judges import STROKE, stroke_feats_links

for pat in sys.argv[1:]:
    d, r = [], []
    for f in sorted(glob.glob(pat.rstrip("/") + "/links.npz")):
        z = np.load(f)
        d += [stroke_feats_links(a, v) for a, v in zip(z["drawn"], z["valid"])]
        r += [stroke_feats_links(a, v) for a, v in zip(z["real"], z["valid"])]
    d, r = np.array(d), np.array(r)
    gap = (d.mean(0) - r.mean(0)) / r.std(0).clip(1e-9)
    print(pat, len(d), "windows:", "  ".join(f"{k} {g:+.2f}" for k, g in zip(STROKE, gap)))
