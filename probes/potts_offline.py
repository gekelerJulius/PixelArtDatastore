"""Potts re-assignment (iris_palsample.potts) of finished fakes on their own palette, offline,
so a lambda sweep costs seconds on the CPU instead of a sampling pass. Writes OUT/samples.npz
with arm <arm>_p<lam> (dot dropped: 0.006 -> p0006); ANY is lam_any / lam. DITHER=all holds
the drawing's checkers everywhere, DITHER=<prompts.json> only on prompts that say "dither".

  env -u PYTHONPATH PYTHONPATH=$PWD ANY=0.5 .venv/bin/python probes/potts_offline.py \\
      scratchpad/iris_palsample/ddo_cfg1 pal scratchpad/iris_palsample/potts_cfg1_a0.5 0.006
"""
import json
import os
import sys

import numpy as np
import torch

from probes.iris_palsample import from_oklab, oklab, potts


def run(a, lam, lam_any, dither=False):
    lab = oklab(torch.from_numpy(a[..., :3].astype(np.float32) / 127.5 - 1))
    out = from_oklab(potts(lab, lam, lam_any, dither=dither))
    return ((out.clamp(-1, 1) + 1) * 127.5).round().numpy().astype(np.uint8)


if __name__ == "__main__":
    src, arm, out = sys.argv[1], sys.argv[2], sys.argv[3]
    z = np.load(f"{src}/samples.npz", allow_pickle=True)
    os.makedirs(out, exist_ok=True)
    res = {"jobs": z["jobs"]} if "jobs" in z.files else {}  # chroma_scale's output carries none
    dz = os.environ.get("DITHER")
    if dz and dz != "all":
        caps = [p[0] for p in json.load(open(dz))]
        held = ["dither" in caps[int(j[0])].lower() for j in z["jobs"]]
    else:
        held = [dz == "all"] * len(z[arm])
    for lam in map(float, sys.argv[4:]):
        o = np.empty(len(z[arm]), object)
        o[:] = [run(a, lam, lam * float(os.environ.get("ANY", "0.1")), d) for a, d in zip(z[arm], held)]
        res[f"{arm}_p{lam:g}".replace(".", "")] = o
    np.savez(f"{out}/samples.npz", **res)
    print(list(res))
