"""Iris deploy's palette finish applied after the fact to a student's samples.npz. It runs k-means in Oklab at the
prompt's colour budget, then nearest, then Potts 0.006/0.0015, then chroma x0.8, and writes OUT/samples.npz arm
'pal'. Deploy fits the palette inside the sampler at t 0.2, so this is the cheap lower bound of that.
    student_pal.py SRC OUT
"""
import json
import os
import pickle
import sys

import numpy as np
import torch

from probes.chroma_scale import scale
from probes.iris_palsample import budget
from probes.pixcolor import from_oklab, kmeans, nearest, oklab
from probes.potts_offline import run

CHROMA = float(os.environ.get("CHROMA", "0.8"))  # deploy's factor, fitted to Iris's CFG 3 oversaturation (TODO 168)
# deploy's Potts weight was fitted to Iris. On w2_r it leaves 7.9% of pixels matching none of their four neighbours
# against 4.7% in scene128's reals (quartiles 0.026/0.037/0.071 vs 0.007/0.017/0.032); 0.024 matches the real mean
# and ties the pixel critic, -0.013 [-0.051, +0.025] against 0.006 (student-recipe-review.md), so it is the default
POTTS = float(os.environ.get("POTTS", "0.024"))
# PAL_FROM=real: k-means of the bench real at the same index, unscaled - the oracle a palette predictor is bounded by
REAL = os.environ.get("PAL_FROM") == "real"


def main(src, out, prompts="scratchpad/scene128/prompts.json"):
    z = np.load(f"{src}/samples.npz", allow_pickle=True)
    prompts = [p[0] for p in json.load(open(prompts))]
    res = []
    arm = "student" if "student" in z.files else z.files[0]  # layout_gate's raw draws are "ims"
    reals = [r[1][..., :3] for r in pickle.load(open("scratchpad/scene128/data.pkl", "rb"))] if REAL else None
    for i, (a, p) in enumerate(zip(z[arm], prompts)):
        lab = oklab(torch.from_numpy(a.astype(np.float32) / 127.5 - 1)).reshape(1, -1, 3)
        src = oklab(torch.from_numpy(reals[i].astype(np.float32) / 127.5 - 1)).reshape(1, -1, 3) if REAL else lab
        q = from_oklab(nearest(lab, kmeans(src, budget(p)))).reshape(a.shape)
        q = ((q.clamp(-1, 1) + 1) * 127.5).round().numpy().astype(np.uint8)
        res.append(scale(run(q, POTTS, POTTS / 4, "dither" in p.lower()), 1.0 if REAL else CHROMA))
        if i % 16 == 0:
            print(i, flush=True)
    os.makedirs(out, exist_ok=True)
    o = np.empty(len(res), object)
    o[:] = res
    np.savez(f"{out}/samples.npz", pal=o, cfg=str(z["cfg"]) if "cfg" in z.files else "{}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
