"""How much of the flow loss does a big scene's layout get, under plain MSE and under a multiscale loss?

  taskset -c 8-19 .venv/bin/python probes/loss_bands.py

Simple Diffusion (arXiv 2301.11093 § 3.2) found the loss on large images "dominated by high frequency
details" and added the same MSE on box-downsampled residuals, weighted 1/s per resolution s. Downsampling
is linear, so the minimiser is still the posterior mean: only where the gradient is spent moves. A box
filter is right here though CLAUDE.md bans it for measurements: this reads no colours, and it is the
linearity that keeps the objective proper.

The ideal denoiser's residual per DFT coefficient of power S at x_t = (1-t) x + t e is the posterior
variance S t^2 / ((1-t)^2 S + t^2) (CSFlow's r, arXiv 2606.08833 eq. 2), and the v residual is that x0
residual over t at every frequency, so shares are the same in both. That residual is what a batch-1
step's gradient carries whatever the model has learned, so a band's share of it is how loud that band
is in each step. Images are read on the model's input, enlarged K x with NEAREST.
"""
import math
import os
import pickle
import random

import numpy as np

N = int(os.environ.get("N", "60"))
LOW = 4  # cycles per image: DC plus the 1-2 and 2-4 octaves, where band_t puts a big scene's layout
BASE = 32  # Simple Diffusion's coarsest level, in display px
TS = (0.5, 0.8, 0.9, 0.95)


def spectrum(rgb, k):
    """-> (radius in cycles per image on the shorter side's scale, power) per DFT coefficient."""
    x = np.repeat(np.repeat(rgb.astype(np.float32) / 127.5 - 1, k, 0), k, 1)
    p = (np.abs(np.fft.fft2(x, axes=(0, 1), norm="ortho")) ** 2).mean(2)
    h, w = p.shape
    fy = np.abs(np.fft.fftfreq(h) * h)[:, None] * min(h, w) / h
    fx = np.abs(np.fft.fftfreq(w) * w)[None, :] * min(h, w) / w
    return np.hypot(fy, fx).ravel(), p.ravel(), min(h, w)


def ms_weight(r, side):
    """Multiscale weight per coefficient: level l pools 2^l and keeps radii under its Nyquist, side / 2^(l+1).
    A mean over a pooled image counts a kept coefficient once more per level, so its weight is the sum of
    the 2^l (Simple Diffusion's 1/s, normalised to 1 at full size) over the levels that keep it."""
    w = np.ones_like(r)  # full size keeps every coefficient, the corners past the side's Nyquist too
    for l in range(1, int(math.log2(max(side // BASE, 1))) + 1):
        w += 2.0 ** l * (r < side / 2 ** (l + 1))
    return w


def shares(rgb, k):
    """-> {t: (plain share, multiscale share)} of the ideal residual in radii < LOW."""
    r, p, side = spectrum(rgb, k)
    # the expected power per coefficient, radially smoothed: one image's own |c|^2 is one draw of it
    o = np.floor(np.log2(np.maximum(r, 0.5))).astype(int)
    s = np.zeros_like(p)
    for b in np.unique(o):
        s[o == b] = p[o == b].mean()
    s[0] = p[0]
    w = ms_weight(r, side)
    low = r < LOW
    out = {}
    for t in TS:
        e = s * t * t / ((1 - t) ** 2 * s + t * t)
        out[t] = (e[low].sum() / e.sum(), (w * e)[low].sum() / (w * e).sum())
    return out


def main():
    random.seed(0)
    groups = {}
    with open("scratchpad/iris_caption/data_128_512_4.pkl", "rb") as fh:
        rows = pickle.load(fh)
    random.shuffle(rows)
    for lo, hi in ((0, 200), (200, 300), (300, 10_000)):
        groups[f"scenes K2 {lo}-{hi}"] = [shares(a, 2) for a in [a for _, a, _ in rows if lo <= max(a.shape[:2]) < hi][:N]]
    del rows
    print(f"share of the ideal residual in radii < {LOW} cycles (DC included), median over images: plain / multiscale")
    print(f"{'group':22s} {'n':>3s} " + " ".join(f"{'t ' + str(t):>15s}" for t in TS))
    for g, v in groups.items():
        cells = [f"{np.median([d[t][0] for d in v]):6.3f} / {np.median([d[t][1] for d in v]):5.3f}" for t in TS]
        print(f"{g:22s} {len(v):3d} " + " ".join(f"{c:>15s}" for c in cells))


if __name__ == "__main__":
    main()
