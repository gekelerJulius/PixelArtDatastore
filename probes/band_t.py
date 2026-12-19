"""At which t is each frequency band of our training images decided, and does the trainer's t reach it?

  taskset -c 8-19 .venv/bin/python probes/band_t.py

CSFlow (arXiv 2606.08833, eq. 2) gives the share of a band's power that is signal at x_t = (1-t) x + t e
in closed form: r = (1-t)^2 S / ((1-t)^2 S + t^2), S the band's mean power under an orthonormal DFT (so
the noise's power is 1 per coefficient). r = 1/2 at logit(t*) = ln(S) / 2, and r runs 0.1-0.9 over
logit t* -+ 1.1. So a band is being decided where the trainer's logit t, N(T_MU, 1), puts little mass if
ln(S)/2 sits far right of T_MU. SD3's and Simple Diffusion's resolution shift is the DC band of this:
S_0 = n * mean^2 grows with the pixel count n.

Bands are octaves in cycles per image, read on the model's input: the trainer's cached native arrays,
[-1, 1], enlarged K x with NEAREST (iris_caption.up). Sprites are K 4, scenes K 2 split by native long
side as in current-recipe.md's flatness table.
"""
import math
import os
import pickle
import random

import numpy as np

N = int(os.environ.get("N", "200"))  # images per group
SETS = (("sprites K4", "scratchpad/iris_caption/data.pkl", 4),
        ("scenes K2", "scratchpad/iris_caption/data_128_512_4.pkl", 2))
BINS = ((0, 200), (200, 300), (300, 10_000))
OCT = 8  # DC, then [1,2), [2,4) ... [64,128) cycles per image


def bands(rgb, k):
    """-> ln of the mean power per band (DC first), averaged over the three channels."""
    x = np.repeat(np.repeat(rgb.astype(np.float32) / 127.5 - 1, k, 0), k, 1)
    p = (np.abs(np.fft.fft2(x, axes=(0, 1), norm="ortho")) ** 2).mean(2)
    h, w = p.shape
    # cycles per image along each axis; the radius uses the shorter side's scale so a band means the
    # same feature size relative to the canvas whatever its aspect
    fy = np.abs(np.fft.fftfreq(h) * h)[:, None] * min(h, w) / h
    fx = np.abs(np.fft.fftfreq(w) * w)[None, :] * min(h, w) / w
    r = np.hypot(fy, fx)
    out = [math.log(p[0, 0])]
    for o in range(OCT - 1):
        m = (r >= 2 ** o) & (r < 2 ** (o + 1))
        out.append(float(np.log(p[m].mean() + 1e-12)) if m.any() else float("nan"))
    return out


def mass(lt, mu):
    """Share of the trainer's steps, logit t ~ N(mu, 1), inside the band's r 0.1-0.9 window."""
    phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))  # noqa: E731
    return phi(lt + 1.1 - mu) - phi(lt - 1.1 - mu)


def main():
    random.seed(0)
    groups = {}
    for name, path, k in SETS:
        with open(path, "rb") as fh:
            rows = pickle.load(fh)
        random.shuffle(rows)
        if name.startswith("sprites"):
            groups[name] = [bands(a, k) for _, a, _ in rows[:N]]
        else:
            for lo, hi in BINS:
                sel = [a for _, a, _ in rows if lo <= max(a.shape[:2]) < hi][:N]
                groups[f"{name} {lo}-{hi}"] = [bands(a, k) for a in sel]
        del rows
    head = ["DC"] + [f"{2 ** o}-{2 ** (o + 1)}" for o in range(OCT - 1)]
    print("logit t* (r = 1/2) per band, median over images; sampler SHIFT 4 is +1.39 on this scale")
    print(f"{'group':26s} {'n':>4s} " + " ".join(f"{h:>7s}" for h in head))
    for g, v in groups.items():
        lt = np.nanmedian(np.array(v), 0) / 2
        print(f"{g:26s} {len(v):4d} " + " ".join(f"{x:7.2f}" for x in lt))
    for mu in (0.0, 1.0):
        print(f"\nshare of trainer steps inside each band's r 0.1-0.9 window at T_MU {mu:g}")
        for g, v in groups.items():
            lt = np.nanmedian(np.array(v), 0) / 2
            print(f"{g:26s} {len(v):4d} " + " ".join(f"{mass(x, mu):7.3f}" for x in lt))


if __name__ == "__main__":
    main()
