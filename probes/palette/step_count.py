"""Can evals draw A with fewer steps? (owner 2026-11-26) hold1 and malis3 drawn at 32-256 A steps against their
512-step gate reads, seeds 100-400, ddo_b2, revise 0.3: each metric's 4-seed mean and A's draw seconds per seed.

python3 -m probes.palette.step_count"""
import glob
import json

import numpy as np

SEEDS = (100, 200, 300, 400)
KEYS = ("dino_fd32", "clip_fd32", "struct_auc", "stroke_auc", "pixel_auc", "colour_auc", "stat_gap", "lone1",
        "link_draw_s")
RUNS = {"hold1": {512: ["scratchpad/lsd1/read/0_*/", "scratchpad/base2/read/7666_*/"]},
        "malis3": {512: ["scratchpad/malis3/read/14122_*/"]}}
for run in RUNS:
    for s in (32, 64, 128, 256):
        RUNS[run][s] = [f"scratchpad/fewsteps/{run}_{s}/*/"]


def main():
    print("run    steps " + " ".join(f"{k[:10]:>10s}" for k in KEYS))
    for run, by in RUNS.items():
        for steps in sorted(by):
            got = {}
            for d in sorted(sum((glob.glob(p) for p in by[steps]), [])):
                sp = json.load(open(f"{d}spec.json"))
                s = sp.get("spec", sp).get("seed")
                if s in SEEDS and s not in got:
                    got[s] = json.load(open(f"{d}metrics.json"))
            assert sorted(got) == list(SEEDS), (run, steps, sorted(got))
            print(f"{run:6s} {steps:5d} " + " ".join(f"{np.mean([got[s][k] for s in SEEDS]):10.3f}" for k in KEYS))


if __name__ == "__main__":
    main()
