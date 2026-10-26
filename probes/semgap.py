"""KID of an arm's SigLIP vectors against the bench's 2,048 reference reals: a continuous semantic gap.

bench.py's siglip column is a cross-validated linear probe on 128 fakes against 128 reals in 1,152 dims, and it
sits at 0.996-1.000 for every student arm, so it cannot say whether a release moved: a stall read off it may be
the probe saturated. KID (polynomial-kernel MMD, unbiased) against prdc_ref has no ceiling and works at n=128;
the floor is the bench's own 128 reals against the same reference.

    .venv/bin/python probes/semgap.py DIR...     # DIR/vecs.npz from bench.py; BENCH as bench.py
"""
import os
import sys

import numpy as np

BENCH = os.environ.get("BENCH", "scratchpad/scene128")


def _k(a, b):
    return (a @ b.T / a.shape[1] + 1) ** 3


def _yy(Y):
    kyy, n = _k(Y, Y), len(Y)
    return (kyy.sum() - np.trace(kyy)) / (n * (n - 1))


def kid(X, Y, yy=None):
    """Unbiased MMD^2 with the cubic polynomial kernel KID uses, x1000. yy: _yy(Y), which a bootstrap reuses."""
    kxx, m = _k(X, X), len(X)
    yy = _yy(Y) if yy is None else yy
    return 1000 * ((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + yy - 2 * _k(X, Y).mean())


def boot(X, Y, n=200, seed=0):
    """Resamples the fakes only: the 2,048 reference reals are the same for every arm."""
    r, yy = np.random.default_rng(seed), _yy(Y)
    v = [kid(X[i], Y, yy) for i in (r.integers(0, len(X), len(X)) for _ in range(n))]
    return np.percentile(v, [2.5, 97.5])


def unit(X):
    X = np.asarray(X, np.float64)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def paired(Xa, Xb, Y, n=200, seed=0):
    """KID(b) - KID(a) and its 95% interval, the two arms' fakes resampled by the same draw (they share prompts and
    noise, so what they have in common cancels)."""
    r, yy = np.random.default_rng(seed), _yy(Y)
    got = [kid(Xb[i], Y, yy) - kid(Xa[i], Y, yy) for i in (r.integers(0, len(Xa), len(Xa)) for _ in range(n))]
    return kid(Xb, Y, yy) - kid(Xa, Y, yy), *np.percentile(got, [2.5, 97.5])


def main(dirs):
    c = np.load(f"{BENCH}/bench_cache.npz")
    ref = c["prdc_ref"].astype(np.float64)
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    fl = c["prdc_bench"].astype(np.float64)
    print(f"{'reals (floor)':40s} {kid(fl, ref):8.2f}")
    for d in dirs:
        z = np.load(f"{d}/vecs.npz")
        for arm in z.files:
            X = z[arm].astype(np.float64)
            X /= np.linalg.norm(X, axis=1, keepdims=True)
            lo, hi = boot(X, ref)
            print(f"{os.path.basename(d.rstrip('/')) + ':' + arm:40s} {kid(X, ref):8.2f} [{lo:.2f}, {hi:.2f}]", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
