"""Are an arm's draws crisp and clean across the whole set, not just on the sheets looked at? (2026-10-28)

Per image, critic_why's `soft` (neighbour steps under pixcolor.SOFT: anti-aliasing, ramps, blur) and
`isolated` (pixels unlike all four neighbours: speckle). A draw is "unclean" on a stat when it is past
the bench reals' 95th percentile, so the reals themselves score 5% by construction; prompts that ask
for softness are counted apart, since being soft is then the answer.

    taskset -c 8-19 env BENCH=scratchpad/scene128 PAD_DEVICE=cpu OMP_NUM_THREADS=12 PYTHONPATH=. .venv/bin/python probes/crisp.py DIR [ARM]
"""
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

SOFTWORD = re.compile(r"\b(soft|blur\w*|painterly|smooth\w*|gradient\w*|anti-?alias\w*|hazy|glow\w*)\b", re.I)


def main(d, arm=None):
    from pad import util
    from probes import bench, critic_why
    z = np.load(f"{d}/samples.npz", allow_pickle=True)
    arm = arm or next(k for k in z.files if k not in ("jobs", "cfg", "resid") and not k.startswith("raw_"))
    fake = list(z[arm])
    jobs = z["jobs"][:, 0] if "jobs" in z.files else np.arange(len(fake))
    prompts = [p[0].split("\n\n")[0] for p in json.loads(Path(f"{bench.BENCH}/prompts.json").read_text())]
    want = json.loads(Path(f"{bench.BENCH}/real_ids.json").read_text())
    with open(f"{bench.BENCH}/data.pkl", "rb") as fh:
        by = {i: im for i, im, _ in pickle.load(fh)}
    ks = [critic_why.STATS.index(k) for k in ("soft", "isolated")]
    F = np.array([critic_why.stats(im) for im in fake])[:, ks]
    R = np.array([critic_why.stats(by[i]) for i in want])[:, ks]
    asks = np.array([bool(SOFTWORD.search(prompts[j])) for j in jobs])
    cut = np.percentile(R, 95, axis=0)
    print(f"{d} {arm}: {len(fake)} draws, {asks.sum()} on prompts asking for softness; real p95 soft "
          f"{cut[0]:.3f} isolated {cut[1]:.4f}")
    for name, m in (("crisp prompts", ~asks), ("soft prompts", asks)):
        if not m.any():
            continue
        for k, stat in enumerate(("soft", "isolated")):
            over = int((F[m, k] > cut[k]).sum())
            lo, hi = util.ci(over, int(m.sum()))
            print(f"  {name:13s} {stat:8s} over real p95: {over}/{m.sum()} = {over / m.sum():.3f} [{lo:.3f}, {hi:.3f}]"
                  f"   median {np.median(F[m, k]):.4f} (reals {np.median(R[:, k]):.4f})")
    for k, stat in enumerate(("soft", "isolated")):
        bad = np.argsort(-F[:, k])[:8]
        critic_why.sheet([fake[i] for i in bad], f"{d}/crisp_{stat}_{arm}.png")
        print(f"  most {stat}: {[(int(jobs[i]), round(float(F[i, k]), 3)) for i in bad]} -> {d}/crisp_{stat}_{arm}.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
