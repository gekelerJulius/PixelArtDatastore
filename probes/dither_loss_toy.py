"""Which renderings of a two-colour ramp does each candidate loss prefer?

docs/generation/dithering.md argues that a per-pixel loss cannot tell an
ordered dither from noise, and that a tone loss read at coarser scales on
*sampled* palette pixels can. This checks the argument on a synthetic 64x64
ramp whose palette is {0, 1}, with no model and no data. The target tone runs
0 -> 1 left to right. Each rendering is scored by:

* `px`     - per-pixel MSE against the tone (what x-prediction minimises);
* `box k`  - MSE after a k x k box average of both (tone at a coarser scale);
* `gauss`  - MSE after a sigma=1 Gaussian, DBS's HVS stand-in;
* `ph`     - per-pixel MSE against a Bayer-dithered *truth* shifted one
             pixel: what a loss sees when the truth's dither phase is
             arbitrary, as it is in data.

Renderings: the mean (off the palette), argmax (banding), independent
Bernoulli(t) samples (what a factorised categorical head draws), Bayer 4x4
and Floyd-Steinberg.

    .venv/bin/python probes/dither_loss_toy.py
"""
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

N = 64
rng = np.random.default_rng(0)
tone = np.tile(np.linspace(0, 1, N), (N, 1))
B4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16


def bayer(t, dy=0, dx=0):
    m = np.tile(np.roll(B4, (dy, dx), (0, 1)), (N // 4, N // 4))
    return (t > m).astype(float)


def floyd(t):
    a, out = t.copy(), np.zeros_like(t)
    for y in range(N):
        for x in range(N):
            out[y, x] = a[y, x] > 0.5
            e = a[y, x] - out[y, x]
            if x + 1 < N: a[y, x + 1] += e * 7 / 16
            if y + 1 < N:
                if x: a[y + 1, x - 1] += e * 3 / 16
                a[y + 1, x] += e * 5 / 16
                if x + 1 < N: a[y + 1, x + 1] += e / 16
    return out


def main():
    truth = bayer(tone, 1, 1)
    rend = {
        "mean (off-palette)": tone,
        "argmax (banding)": (tone > 0.5).astype(float),
        "independent sample": None,
        "bayer 4x4": bayer(tone),
        "floyd-steinberg": floyd(tone),
    }
    cols = ["px", "box2", "box4", "box8", "gauss1", "ph"]
    print(f"{'':22}" + "".join(f"{c:>9}" for c in cols))
    for name, r in rend.items():
        draws = [(rng.random(tone.shape) < tone).astype(float) for _ in range(20)] if r is None else [r]
        row = []
        for f in (lambda a: a, lambda a: uniform_filter(a, 2, mode="wrap"),
                  lambda a: uniform_filter(a, 4, mode="wrap"),
                  lambda a: uniform_filter(a, 8, mode="wrap"),
                  lambda a: gaussian_filter(a, 1, mode="wrap")):
            row.append(np.mean([np.mean((f(d) - f(tone)) ** 2) for d in draws]))
        row.append(np.mean([np.mean((d - truth) ** 2) for d in draws]))
        print(f"{name:22}" + "".join(f"{v:9.4f}" for v in row))


if __name__ == "__main__":
    main()
