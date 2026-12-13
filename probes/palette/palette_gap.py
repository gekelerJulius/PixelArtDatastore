"""Where the full chain's colour gap is: the prior's palette (chain2, `both` arm) against the real palette (hold1 +
ddo_b2), each draw against its own real window, on the gate seeds 100-400. Per window: colour count, Oklab L mean and
spread, chroma mean and p90; W1 of drawn against real, and the drawn - real mean. CPU, from the saved draws.

taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.palette.palette_gap"""
import glob
import json
import pickle

import numpy as np

SEEDS = (100, 200, 300, 400)
RUNS = {"prior palette (chain2)": ["scratchpad/chain2"], "real palette (base)": ["scratchpad/lsd1/read",
                                                                              "scratchpad/base2/read"]}


def stats(im):
    import torch
    from pad.gen.colour import oklab
    lab = oklab(torch.from_numpy(im.reshape(-1, 3)).float() / 127.5 - 1).numpy()
    c = np.hypot(lab[:, 1], lab[:, 2])
    return [len(np.unique(im.reshape(-1, 3), axis=0)), lab[:, 0].mean(), lab[:, 0].std(), c.mean(), np.quantile(c, 0.9)]


def main():
    names = ["colours", "L_mean", "L_std", "chroma_mean", "chroma_p90"]
    q = np.linspace(0, 1, 201)
    for run, dirs in RUNS.items():
        seen, rows = set(), []
        for d in sorted(sum((glob.glob(f"{r}/*/") for r in dirs), [])):
            sp = json.load(open(f"{d}spec.json"))
            s = sp.get("spec", sp).get("seed")
            if s not in SEEDS or s in seen or ("chain2" in d and "both" not in d):
                continue
            seen.add(s)
            z = pickle.load(open(f"{d}draws.pkl", "rb"))
            dr, re = np.array([stats(x) for x in z["draw"]]), np.array([stats(x) for x in z["real"]])
            rows.append([(np.abs(np.quantile(dr[:, j], q) - np.quantile(re[:, j], q)).mean(),
                          dr[:, j].mean() - re[:, j].mean(), re[:, j].mean()) for j in range(len(names))])
        r = np.mean(rows, 0)
        print(f"{run} (seeds {sorted(seen)}):")
        for j, n in enumerate(names):
            print(f"  {n:12s} W1 {r[j, 0]:.4f}  drawn-real {r[j, 1]:+.4f}  real mean {r[j, 2]:.4f}")


if __name__ == "__main__":
    main()
