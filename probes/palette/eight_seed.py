"""Do the MALIS arms beat hold1 on 8 seeds? (part 29: seeds 100-400 picked the arms and flattered them.) Paired per
seed over seeds 100-800 (gate read + fresh reread, ddo_b2, revise 0.3, 512 A steps): arm minus hold1, mean +- SE.

python3 -m probes.palette.eight_seed"""
import glob
import json

import numpy as np

SEEDS = range(100, 900, 100)
KEYS = ("dino_fd32", "clip_fd32", "struct_auc", "stroke_auc", "pixel_auc", "colour_auc", "stat_gap", "lone1")
RUNS = {"hold1": ["scratchpad/lsd1/read/0_*/", "scratchpad/base2/read/7666_*/", "scratchpad/hold1/read2/*/"],
        "malis3": ["scratchpad/malis3/read/14122_*/", "scratchpad/malis3/read2/*/"],
        "malis3s": ["scratchpad/malis3s/read/28353_*/", "scratchpad/malis3s/read2/*/"],
        "malis3l": ["scratchpad/malis3l/read/14200_*/", "scratchpad/malis3l/read2/*/"],
        "malis6": ["scratchpad/malis6/read/*/"], "pal1": ["scratchpad/pal1/read/*/"],
        "hold1last": ["scratchpad/hold1/read_last8/*/"],
        "bmh1": ["scratchpad/bmerge1/read_h1/*/"], "malis7": ["scratchpad/malis7/read/*/"],
        "soup5": ["scratchpad/soup/read_0.5/*/"], "soup3": ["scratchpad/soup/read_0.3/*/"]}


def main():
    v = {}
    for run, pats in RUNS.items():
        got = {}
        for d in sorted(sum((glob.glob(p) for p in pats), [])):
            sp = json.load(open(f"{d}spec.json"))
            s = sp.get("spec", sp).get("seed")
            if s in SEEDS and s not in got:
                got[s] = json.load(open(f"{d}metrics.json"))
        assert sorted(got) == list(SEEDS), (run, sorted(got))
        v[run] = {k: np.array([got[s][k] for s in SEEDS]) for k in KEYS}
        print(f"{run:8s} 8-seed mean " + "  ".join(f"{k[:6]} {v[run][k].mean():.3f}" for k in KEYS))
    for run in list(RUNS)[1:]:
        d = {k: v[run][k] - v["hold1"][k] for k in KEYS}
        print(f"{run:8s} - hold1  " + "  ".join(f"{k[:6]} {d[k].mean():+.3f}+-{d[k].std(ddof=1) / 8 ** 0.5:.3f}"
                                               for k in KEYS))


if __name__ == "__main__":
    main()
