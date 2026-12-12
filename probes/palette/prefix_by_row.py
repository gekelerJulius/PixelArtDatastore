# Colour changes along each row, per row of the window, for the reals, whole draws and draws below the real top
# half (l4_ar.py pfx). The first rows drawn below a real half read the real rows above, so their shortfall against
# the reals is the model's own under-drawing with real context; a shortfall that grows row by row is drift.
#   .venv/bin/python probes/palette/prefix_by_row.py scratchpad/s64r9C/prefix_ema_<step>.pkl
import pickle, sys
import numpy as np

sys.path[:0] = [".", "scratchpad"]
import tok as T

d = pickle.load(open(sys.argv[1], "rb"))
H = d["real"][0].shape[0]
for name in ("real", "whole", "prefix"):
    s, n = np.zeros(H), np.zeros(H)
    for m, r in zip(d[name], d["real"]):
        k = (r[:, 1:] != T.NT) & (r[:, :-1] != T.NT)
        s += ((m[:, 1:] != m[:, :-1]) & k).sum(1); n += k.sum(1)
    d[name + "_r"] = s / np.maximum(n, 1)
print("rows  real   whole/real  prefix/real   (8-row bands of the 64-px window; prefix is real above row 32)")
for b in range(0, H, 8):
    sl = slice(b, b + 8)
    r_ = d["real_r"][sl].mean()
    print(f"{b:2d}-{b + 7:2d}  {r_:.3f}  {d['whole_r'][sl].mean() / r_:.3f}       {d['prefix_r'][sl].mean() / r_:.3f}")
