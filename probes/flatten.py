"""Deploy's last finish on scenes: flat regions drawn as meandering contours between two near-equal shades.
DDO r1's fakes have 5x the reals' 0.06-0.1 Oklab neighbour steps (0.114 against 0.023, medians) - the
quantised level sets of a low-amplitude field the reals draw flat. A global merge of close shades (§ 14ke,
scene_post.merge) collapses ramps with them and cost SigLIP. Here each pixel takes the most common colour in
its 5x5 window among those within tau of its own, so a ramp's wide bands, an edge and the palette survive.

    env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/flatten.py scratchpad/iris_palsample/s128_k2_ddo scratchpad/flatten
    BENCH=scratchpad/scene128 PAD_DEVICE=cpu .venv/bin/python probes/bench.py scratchpad/flatten fl10
"""
import os
import sys

import numpy as np
import torch
from scipy.ndimage import uniform_filter

from probes.pixcolor import oklab


def flatten(a, tau=0.1, win=5, passes=2):
    for _ in range(passes):
        uniq, lab = np.unique(a.reshape(-1, 3), axis=0, return_inverse=True)
        lab = lab.reshape(a.shape[:2])
        ok = oklab(torch.from_numpy(uniq.astype(np.float32) / 127.5 - 1)).numpy()
        near = np.linalg.norm(ok[:, None] - ok[None], axis=-1) < tau
        score = np.stack([uniform_filter((lab == k).astype(np.float32), win, mode="nearest") for k in range(len(uniq))])
        score *= near[:, lab]
        score[lab, *np.indices(lab.shape)] += 1e-4  # a tie keeps the pixel's own colour
        a = uniq[score.argmax(0)]
    return a


def main(src, out):
    from probes.scene_post import steps
    from probes.unworm import shares
    z = np.load(f"{src}/samples.npz", allow_pickle=True)
    res = {"jobs": z["jobs"], "cfg": z["cfg"], "pal": z["pal"]}
    for t in (0.06, 0.1, 0.14):
        o = np.empty(len(z["pal"]), object)
        o[:] = [flatten(x, t) for x in z["pal"]]
        res[f"fl{round(t * 100)}"] = o
        print(t, np.round(np.median([steps(x) for x in o], 0), 3), np.round(np.median([shares(x) for x in o], 0), 3), flush=True)
    os.makedirs(out, exist_ok=True)
    np.savez(f"{out}/samples.npz", **res)


if __name__ == "__main__":
    main(*sys.argv[1:3])
