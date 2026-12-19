"""Post-process arms on one deploy sample, for bench.py: is the scene critic's "noisy, low contrast"
(§ 14ke) in the colours or in the drawing? Each arm forces one named statistic to the reals' level -
stronger Potts (isolated pixels), a lightness stretch (Lrange), shades within g Oklab merged into their
most-used member (palette spacing) - and the bench says whether SigLIP follows.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/scene_post.py \
        scratchpad/iris_palsample/s128_k2_tmu1 scratchpad/scene_post
    BENCH=scratchpad/scene128 .venv/bin/python probes/bench.py scratchpad/scene_post p0024
"""
import json
import os
import sys

import numpy as np
import torch

from probes.pixcolor import from_oklab, oklab
from probes.potts_offline import run

PROMPTS = "scratchpad/scene128/prompts.json"


def stretch(a, k=1.2):
    lab = oklab(torch.from_numpy(a.astype(np.float32) / 127.5 - 1))
    lab[..., 0] = lab[..., 0].mean() + (lab[..., 0] - lab[..., 0].mean()) * k
    return ((from_oklab(lab).clamp(-1, 1) + 1) * 127.5).round().numpy().astype(np.uint8)


def merge(a, g):
    """Colours within g Oklab of each other (complete linkage) become their most-used member."""
    from scipy.cluster.hierarchy import fcluster, linkage
    uniq, inv, cnt = np.unique(a.reshape(-1, 3), axis=0, return_inverse=True, return_counts=True)
    if len(uniq) < 2:
        return a
    cl = fcluster(linkage(oklab(torch.from_numpy(uniq.astype(np.float32) / 127.5 - 1)).numpy(), "complete"), g, "distance")
    rep = {c: np.flatnonzero(cl == c)[np.argmax(cnt[cl == c])] for c in np.unique(cl)}
    return uniq[[rep[c] for c in cl]][inv.ravel()].reshape(a.shape)


def steps(a, bins=(0.06, 0.1, 0.15, 0.25, 0.4, 9)):
    """Shares of all 4-neighbour pairs whose Oklab step falls in each bin, then the median lightness
    step of the pairs past the first edge."""
    lab = oklab(torch.from_numpy(a[..., :3].astype(np.float32) / 127.5 - 1)).numpy()
    d = np.concatenate([np.diff(lab, axis=0).reshape(-1, 3), np.diff(lab, axis=1).reshape(-1, 3)])
    e = np.linalg.norm(d, axis=1)
    on = e >= bins[0]
    return [((e >= lo) & (e < hi)).mean() for lo, hi in zip(bins, bins[1:])] + [
        float(np.median(np.abs(d[on, 0]))) if on.any() else 0.0]


def main(src, out):
    z = np.load(f"{src}/samples.npz", allow_pickle=True)
    caps = [p[0] for p in json.load(open(PROMPTS))]
    held = ["dither" in caps[int(j[0])].lower() for j in z["jobs"]]

    def arm(f):
        o = np.empty(len(z["pal"]), object)
        o[:] = [f(a, d) for a, d in zip(z["pal"], held)]
        return o
    res = {"jobs": z["jobs"], "cfg": z["cfg"], "pal": z["pal"]}
    for lam in (0.012, 0.024, 0.048):  # deploy is 0.006 / 0.0015
        res[f"p{lam:g}".replace(".", "")] = arm(lambda a, d: run(a, lam, lam / 4, d))
    res["ls12"] = arm(lambda a, d: stretch(a))
    res["p0024_ls12"] = arm(lambda a, d: stretch(run(a, 0.024, 0.006, d)))
    for g in (0.08, 0.12, 0.16):
        res[f"m{round(g * 100):03d}"] = arm(lambda a, d: merge(a, g))
    os.makedirs(out, exist_ok=True)
    np.savez(f"{out}/samples.npz", **res)
    print("step bins 0.06/0.1/0.15/0.25/0.4 + median |dL|:", np.round(np.mean([steps(a) for a in z["pal"]], 0), 4))


if __name__ == "__main__":
    main(*sys.argv[1:3])
