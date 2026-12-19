"""Two oracle ladders (one3_ladder.py's rungs.jsonl) of different checkpoints on the same bench rows, paired by row:
each rung's follow top5 and MRR of B minus A, with a bootstrap 95% interval over rows. The ranks are 0-based ranks
of each draw's own caption among the bench's (top5 = rank < 5). Used for run3 against run2 (todo 222).
Usage: ladder_pair.py A/rungs.jsonl B/rungs.jsonl"""
import json, sys
import numpy as np


def load(p):
    return {(d := json.loads(l))["rung"]: np.asarray(d["ranks"]) for l in open(p)}


def ci(d, rng, n=5000):
    m = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main(a, b):
    A, B, rng = load(a), load(b), np.random.default_rng(0)
    for r in [r for r in A if r in B]:
        if len(A[r]) != len(B[r]):
            print(r, "skipped: not the same rows"); continue
        t = ci((B[r] < 5).astype(float) - (A[r] < 5), rng)
        m = ci(1 / (B[r] + 1) - 1 / (A[r] + 1), rng)
        print(f"{r}: top5 {(A[r] < 5).mean():.3f} -> {(B[r] < 5).mean():.3f}  d {t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
              f"  d_mrr {m[0]:+.3f} [{m[1]:+.3f}, {m[2]:+.3f}]")


if __name__ == "__main__":
    main(*sys.argv[1:3])
