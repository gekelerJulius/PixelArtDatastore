"""Does B paint each colour in the amount the real window has it? (owner 2026-11-26: pink in the boat's sea.) Per read
dir: the share of pixels in colours that cover under 0.5% of the real window, real against drawn, and the mean L1
between the drawn and the real colour histograms of a window (0 = the same amounts, 2 = disjoint).

taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.palette.rare_colours 'GLOB' ..."""
import glob
import pickle
import sys

import numpy as np


def read(pat):
    key = lambda a: (a[:, 0].astype(np.int64) << 16) | (a[:, 1].astype(np.int64) << 8) | a[:, 2]  # noqa: E731
    rare_r, rare_d, l1 = [], [], []
    for d in sorted(glob.glob(pat)):
        z = pickle.load(open(f"{d}/draws.pkl", "rb"))
        for r, g in zip(z["real"], z["draw"]):
            kr, kg = key(r.reshape(-1, 3)), key(g.reshape(-1, 3))
            cols, cnt = np.unique(kr, return_counts=True)
            rare = cols[cnt / len(kr) < 0.005]
            rare_r.append(np.isin(kr, rare).mean()), rare_d.append(np.isin(kg, rare).mean())
            u = np.union1d(cols, kg)
            l1.append(np.abs((kr[:, None] == u).mean(0) - (kg[:, None] == u).mean(0)).sum())
    return np.mean(rare_r), np.mean(rare_d), np.mean(l1), len(l1)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        rr, rd, l1, n = read(p)
        print(f"{p}: rare colours real {rr:.4f} drawn {rd:.4f} (x{rd / max(rr, 1e-9):.1f}), histogram L1 {l1:.3f}, n {n}")
