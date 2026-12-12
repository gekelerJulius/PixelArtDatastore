# Paired chain read (part 25): two e2e_read.py configurations on the same seeds. A seed fixes the eval windows and the
# draws, and a single read swings about 1 DINO FD by seed, so a difference is read per seed and the mean of the
# differences gets a t interval.
#   .venv/bin/python probes/palette/chain_paired.py ARM_A LOG_A[,LOG_A2] ARM_B LOG_B[,LOG_B2] [METRIC=dino_fd32]
import re
import sys

import numpy as np
from scipy import stats


def reads(arm, logs, metric):
    out = {}
    for f in logs.split(","):
        for line in open(f):
            m = re.match(rf"{arm}\s+seed (\d+): .*?\b{metric} ([\d.]+)", line)
            if m:
                out[int(m[1])] = float(m[2])
    return out


def main():
    arm_a, logs_a, arm_b, logs_b = sys.argv[1:5]
    metric = sys.argv[5] if len(sys.argv) > 5 else "dino_fd32"
    a, b = reads(arm_a, logs_a, metric), reads(arm_b, logs_b, metric)
    seeds = sorted(a.keys() & b.keys())
    d = np.array([a[s] - b[s] for s in seeds])
    for s, x in zip(seeds, d):
        print(f"seed {s}: {a[s]:.3f} - {b[s]:.3f} = {x:+.3f}")
    lo, hi = stats.t.interval(0.95, len(d) - 1, d.mean(), stats.sem(d))
    print(f"{metric}: {len(d)} seeds, A {np.mean([a[s] for s in seeds]):.3f}, B {np.mean([b[s] for s in seeds]):.3f}, "
          f"A - B {d.mean():+.3f} (95% CI {lo:+.3f} to {hi:+.3f}), A lower on {(d < 0).sum()} of {len(d)}")


if __name__ == "__main__":
    main()
