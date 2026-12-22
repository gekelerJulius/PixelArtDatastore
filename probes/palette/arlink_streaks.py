# Where do an AR A's drawn links differ from the real ones (part 31)? From an eval dir's links.npz: each link kind's
# join share, drawn vs real; the mean length of horizontal and vertical runs of joins; and the join share by row of
# the window (does the draw drift down the raster?). usage: python probes/palette/arlink_streaks.py EVAL_DIR [...]
import sys

import numpy as np

KINDS = ("right", "down", "down-right", "down-left")


def runs(x, v):
    """mean length of runs of True along the last axis, over valid cells"""
    x = x & v
    d = np.diff(np.pad(x.astype(np.int8), [(0, 0)] * (x.ndim - 1) + [(1, 1)]), axis=-1)
    n = (d == 1).sum()
    return x.sum() / max(n, 1)


for path in sys.argv[1:]:
    z = np.load(f"{path}/links.npz")
    dr, re, v = z["drawn"], z["real"], z["valid"]
    print(path)
    for k, name in enumerate(KINDS):
        print(f"  {name:10s} drawn {dr[..., k][v[..., k]].mean():.3f} real {re[..., k][v[..., k]].mean():.3f}")
    for name, ax in (("horizontal", 0), ("vertical", 1)):
        f = (lambda a: a[..., 0]) if ax == 0 else (lambda a: a[..., 1].transpose(0, 2, 1))
        print(f"  {name} run of joins: drawn {runs(f(dr), f(v)):.2f} real {runs(f(re), f(v)):.2f}")
    for lo, hi in ((0, 16), (16, 32), (32, 48), (48, 64)):
        s = np.s_[:, lo:hi]
        print(f"  rows {lo:2d}-{hi:2d}: join share drawn {dr[s][v[s]].mean():.3f} real {re[s][v[s]].mean():.3f}")
