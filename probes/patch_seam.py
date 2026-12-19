"""Do the fakes change colour more often across Iris's 16-px patch borders than inside a patch?

  .venv/bin/python probes/patch_seam.py scratchpad/iris_palsample/s128_k2:2 ...

Iris-3B's own report (arXiv 2610.09450, Tab. 5) finds a patch grid in its outputs: curvature next to a
16x16 border is 1.6-2.2x that elsewhere, since each patch is decoded largely from its own token. Our
scene fakes carry 1.6x the reals' edges and 2x their isolated pixels. If that excess is seam disagreement,
it sits on native columns/rows x % (16 / K) == 0 (the canvas starts on a patch border), and the fix is
in the head (a conv refiner, arXiv 2610.23854 / 2511.18822), not in the noise schedule. Reals are read
at the same phase as a control: tile-built scenes have 8/16 px seams of their own.
"""
import glob
import pickle
import sys

import numpy as np
from PIL import Image


def phase_rates(a, period):
    """-> colour-change rate per border phase (x % period), horizontal and vertical borders pooled."""
    q = a[..., :3].astype(np.int64) @ np.array([65536, 256, 1])
    hit = np.zeros(period)
    tot = np.zeros(period)
    for m in (q, q.T):
        c = (m[:, 1:] != m[:, :-1]).mean(0)  # border between column x-1 and x, x = 1..W-1
        ph = np.arange(1, m.shape[1]) % period
        np.add.at(hit, ph, c)
        np.add.at(tot, ph, 1)
    return hit / np.maximum(tot, 1)


def seam_ratio(imgs, period):
    """-> (pooled ratio of the change rate on patch borders to the rate off them, per-phase profile)."""
    r = np.array([phase_rates(a, period) for a in imgs])
    prof = r.mean(0)
    return float(prof[0] / prof[1:].mean()), prof


def main():
    reals = [a for _, a, _ in pickle.load(open("scratchpad/scene128/data.pkl", "rb"))]
    for arg in sys.argv[1:]:
        d, k = arg.rsplit(":", 1)
        period = 16 // int(k)
        fakes = [np.asarray(Image.open(f).convert("RGB")) for f in sorted(glob.glob(f"{d}/pal_*.png"))]
        for name, imgs in ((d, fakes), (f"reals at period {period}", reals)):
            ratio, prof = seam_ratio(imgs, period)
            print(f"{name:45s} n={len(imgs):3d} seam/off {ratio:5.2f}  profile " + " ".join(f"{p:.3f}" for p in prof))


if __name__ == "__main__":
    main()
