"""Do two sampler settings draw the same image from the same noise? A C2ST against the reals cannot
say (its CI at n = 128 is +-0.05), so this pairs them: SigLIP cos between the two outputs of each
(prompt, seed), against the cos between two seeds of one prompt under the first setting - the
distance a change of noise alone moves an image. The ratio of the two distances is the bound.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/steps_pair.py \\
        scratchpad/iris_palsample/d128_r1_style6_pc scratchpad/iris_palsample/d128_st25_pc \\
        scratchpad/iris_palsample/d128_r1_s4_pc
"""
import sys

import numpy as np

from pad import util

ARM, N = "pal_p0006_d80", 128


def main():
    a, b, multi = (np.load(f"{d}/vecs.npz")[ARM].astype(np.float32) for d in sys.argv[1:4])
    a, b, multi = (v / np.linalg.norm(v, axis=1, keepdims=True) for v in (a, b, multi))
    same = (a[:N] * b[:N]).sum(1)
    seed = (multi[:N] * multi[N:2 * N]).sum(1)  # seed-major rows: seed 0 against seed 1, same prompt
    for name, c in (("same noise, A vs B", same), ("seed 0 vs 1, A", seed)):
        lo, hi = util.boot(np.mean, c)
        print(f"{name:20s} cos {c.mean():.4f} [{lo:.4f}, {hi:.4f}]  p10 {np.percentile(c, 10):.4f}")
    r = (1 - same) / (1 - seed.mean())
    lo, hi = util.boot(np.mean, r)
    print(f"distance A->B as a share of a reseed: {r.mean():.3f} [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
