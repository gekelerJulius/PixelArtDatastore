"""Are the 1-px contour worms what bench.py's scene critic reads? The surest fakes in tmu1's and STEP's critic
strips show them, and the 3-colour transition share (a pixel differing from both row or both column neighbours,
which differ from each other) is 0.137 on STEP's fakes against the reals' 0.073, which Potts (removes isolated
pixels) and a merge to 6 colours (kills the palette) did not separate. `unworm` hands such a pixel its nearer
neighbour's colour, either only when it lies between them in Oklab (slack 1.15) or always (slack 99), keeping the palette.

    env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/unworm.py scratchpad/iris_palsample/s128_k2_step scratchpad/unworm
    BENCH=scratchpad/scene128 PAD_DEVICE=cpu .venv/bin/python probes/bench.py scratchpad/unworm uw115
"""
import os
import sys

import numpy as np
import torch

from probes.pixcolor import oklab


def pack(a):
    a = a.astype(np.int64)
    return (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]


def shares(a):
    """(isolated, 3-colour transition) shares of interior pixels, plus the colour count."""
    c = pack(a)
    m, l, r, u, d = c[1:-1, 1:-1], c[1:-1, :-2], c[1:-1, 2:], c[:-2, 1:-1], c[2:, 1:-1]
    iso = (l != m) & (r != m) & (u != m) & (d != m)
    tri = ((l != r) & (l != m) & (r != m)) | ((u != d) & (u != m) & (d != m))
    return iso.mean(), tri.mean(), len(np.unique(c))


def unworm(a, slack=1.15, passes=2):
    for _ in range(passes):
        lab = oklab(torch.from_numpy(a.astype(np.float32) / 127.5 - 1)).numpy()
        c, out = pack(a), a.copy()
        H, W = c.shape
        for ax in (1, 0):
            def sl(o):
                return (slice(1, -1), slice(1 + o, W - 1 + o)) if ax == 1 else (slice(1 + o, H - 1 + o), slice(1, -1))
            P, N, M = c[sl(-1)], c[sl(1)], c[sl(0)]
            dp, dn = np.linalg.norm(lab[sl(0)] - lab[sl(-1)], axis=-1), np.linalg.norm(lab[sl(0)] - lab[sl(1)], axis=-1)
            w = (P != N) & (P != M) & (N != M) & (dp + dn <= slack * np.linalg.norm(lab[sl(-1)] - lab[sl(1)], axis=-1))
            out[1:-1, 1:-1][w] = np.where((dp <= dn)[..., None], a[sl(-1)], a[sl(1)])[w]
        a = out
    return a


def main(src, out):
    z = np.load(f"{src}/samples.npz", allow_pickle=True)
    res = {"jobs": z["jobs"], "cfg": z["cfg"], "pal": z["pal"]}
    for s, k in ((1.15, 2), (99, 4)):
        o = np.empty(len(z["pal"]), object)
        o[:] = [unworm(x, s, k) for x in z["pal"]]
        res[f"uw{round(s * 100)}"] = o
        print(f"uw{round(s * 100)}", np.round(np.median([shares(x) for x in o], 0), 4), flush=True)
    print("pal", np.round(np.median([shares(x) for x in z["pal"]], 0), 4))
    os.makedirs(out, exist_ok=True)
    np.savez(f"{out}/samples.npz", **res)


if __name__ == "__main__":
    main(*sys.argv[1:3])
