# Per window: does A's over-joining track the window's real join share? (docs .../8-any-vs-raster/17-the-link-ladder.md)
# If A's drawn share barely follows the real one, a join-share input (sampled at deploy) has room to help.
# usage: join_share_probe.py links_<step>.npz  (a dump from links_mdm6's evaluate)
import sys

import numpy as np

z = np.load(sys.argv[1])
d, r, v = z["drawn"], z["real"], z["valid"]
ax = tuple(range(1, d.ndim))
n = v.sum(ax)
ds, rs = (d & v).sum(ax) / n, (r & v).sum(ax) / n
print(f"windows {len(n)}: real share mean {rs.mean():.3f} sd {rs.std():.3f}, drawn mean {ds.mean():.3f} sd {ds.std():.3f}")
print(f"corr(real, drawn) {np.corrcoef(rs, ds)[0, 1]:.3f}; slope {np.polyfit(rs, ds, 1)[0]:.3f}; "
      f"|drawn-real| mean {np.abs(ds - rs).mean():.3f}; drawn > real in {(ds > rs).mean():.2f} of windows")
for lo, hi in ((0, .55), (.55, .7), (.7, .8), (.8, 1.01)):
    s = (rs >= lo) & (rs < hi)
    if s.any():
        print(f"  real share {lo:.2f}-{hi:.2f}: {s.sum():3d} windows, drawn - real {np.mean(ds[s] - rs[s]):+.3f}")
for k in range(d.shape[-1]):  # per link kind
    print(f"  kind {k}: real {r[..., k][v[..., k]].mean():.3f} drawn {d[..., k][v[..., k]].mean():.3f}")
