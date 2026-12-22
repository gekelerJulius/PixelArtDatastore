# Exposure bias, read from the trainer's prefix arm (l4_ar.py pfx, SELF run 2026-11-17): token changes per pixel along
# each row, per quarter of the scene's height, for the real windows, whole draws and draws given the real top half.
# If the prefix draws' bottom half matches the reals where the whole draws flatten, the drift comes from the model's
# own top half (exposure bias), not from the bottom being harder.
#   .venv/bin/python probes/palette/prefix_rows.py scratchpad/s64r4/prefix_ema_<step>.pkl
import pickle, sys
import numpy as np

sys.path[:0] = [".", "scratchpad"]
import tok as T

OUTT = T.NT  # l4_ar.py's outside token


def quarters(maps):
    q, n = np.zeros(4), np.zeros(4)
    for m in maps:
        ins = m != OUTT
        rows = np.nonzero(ins.any(1))[0]
        if len(rows) < 4:
            continue
        y0, h = rows[0], rows[-1] + 1 - rows[0]
        for r in rows:
            k = ins[r, 1:] & ins[r, :-1]
            if k.any():
                q[min(3, 4 * (r - y0) // h)] += (m[r, 1:] != m[r, :-1])[k].mean()
                n[min(3, 4 * (r - y0) // h)] += 1
    return q / np.maximum(n, 1)


d = pickle.load(open(sys.argv[1], "rb"))
for k in ("real", "whole", "prefix"):
    print(f"{k:7s} n {len(d[k])}  changes/px q1-q4 " + " ".join(f"{v:.3f}" for v in quarters(d[k])))
