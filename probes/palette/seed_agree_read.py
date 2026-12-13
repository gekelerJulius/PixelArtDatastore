# Does the carried soft map lock A onto one layout? (docs .../8-any-vs-raster/22-a-drifts-on-its-own-draws.md)
# Two seeds draw the same bench windows. A sampler that settles one hypothesis per window early makes the two draws
# agree beyond what their join shares alone predict; one that commits from mixed marginals agrees less. Prints per
# arm: link agreement between the seeds, Cohen's kappa (agreement beyond chance), and each seed's agreement with real.
#   .venv/bin/python probes/palette/seed_agree_read.py scratchpad/calgate1/links_45852_{none,sample,both}_s0.npz
# (the s100 file is found by name)
import sys

import numpy as np


def kappa(a, b):
    po = (a == b).mean()
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, (po - pe) / (1 - pe)


if __name__ == "__main__":
    x = np.array([1, 1, 0, 0], bool)
    assert kappa(x, x)[1] == 1 and abs(kappa(x, ~x)[1] + 1) < 1e-9
    # A perfect sampler's real window is one more sample of the same posterior, so seed-seed kappa = seed-real kappa
    # in expectation. excess > 0: draws are more alike than reality (mode-seeking); < 0: noisier than reality.
    print("arm | seeds agree, kappa | each seed vs real: agree, kappa | excess = kappa(seeds) - kappa(real) +- SE")
    for f in sys.argv[1:]:
        z0, z1 = np.load(f), np.load(f.replace("_s0.npz", "_s100.npz"))
        v = z0["valid"] & z1["valid"]
        assert (z0["real"][v] == z1["real"][v]).all(), "seeds drew different windows"

        def excess(i):
            vv = v[i]
            a, b, r = z0["drawn"][i][vv], z1["drawn"][i][vv], z0["real"][i][vv]
            return kappa(a, b)[1] - (kappa(a, r)[1] + kappa(b, r)[1]) / 2
        n = len(v)
        boot = [excess(np.random.default_rng(s).integers(0, n, n)) for s in range(200)]
        a, b, r = z0["drawn"][v], z1["drawn"][v], z0["real"][v]
        po, k = kappa(a, b)
        ra, rb = kappa(a, r), kappa(b, r)
        print(f"{f.split('/')[-1][6:-7]:30s} | {po:.3f}, {k:.3f} | {ra[0]:.3f}/{rb[0]:.3f}, {ra[1]:.3f}/{rb[1]:.3f} | "
              f"{excess(np.arange(n)):+.3f} +- {np.std(boot):.3f}")
