"""A student's finished samples put on a palette after the fact: k-means in Oklab at the prompt's colour budget, then
Iris's deploy Potts (0.006, 0.0015). It asks how much of the student's gap is colour noise alone, since its raw x0
repeats no colour exactly (run_px 1.00 against the reals' 5.3, 2026-10-24). Iris fits its palette inside the
trajectory, so this is a lower bound on what a palette does for the student, not the same treatment.

    env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu .venv/bin/python probes/student_snap.py SRC OUT
"""
import json
import os
import re
import sys

import numpy as np

POTTS = (0.006, 0.0015)  # iris_palsample's PRESET=deploy


def budget(prompt):
    """iris_palsample.budget's rule, copied: importing that module reads a dozen sampler settings at import."""
    m = re.search(r"at most (\d+) colours", prompt)
    return int(m[1]) if m else 64 if "rich palette" in prompt else 16


def snap(a, n):
    import torch

    from probes.pixcolor import from_oklab, kmeans, nearest, oklab, potts
    lab = oklab(torch.from_numpy(a[..., :3].astype(np.float32) / 127.5 - 1))
    flat = lab.reshape(1, -1, 3)
    lab = nearest(flat, kmeans(flat, n)).reshape(lab.shape)
    out = from_oklab(potts(lab, *POTTS))
    return ((out.clamp(-1, 1) + 1) * 127.5).round().numpy().astype(np.uint8)


def main(src, out, bench="scratchpad/scene128"):
    z = np.load(f"{src}/samples.npz", allow_pickle=True)
    with open(f"{bench}/prompts.json") as fh:
        prompts = json.load(fh)
    ims = [snap(a, budget(p[0])) for a, p in zip(z["student"], prompts)]
    os.makedirs(out, exist_ok=True)
    np.savez(f"{out}/samples.npz", snap=np.array(ims, dtype=object), jobs=z["jobs"],
             cfg=json.dumps({**json.loads(str(z["cfg"])), "snap": "kmeans+potts"}))


if __name__ == "__main__":
    main(*sys.argv[1:3])
