"""64 training reals (not the bench's), raw and re-quantized the way the sampler projects:
16 colours (PALFIT=resid, Oklab k-means, nearest) and their own style line's budget. Against
the bench's reals, raw is the real-vs-real floor and q16 is what the fixed count alone costs.

  MINCOL=32 OUT=scratchpad/quantreal32 python probes/quantreal.py   # the many-colour half, where 16 is a cut
"""
import os
import random

import numpy as np
import torch

os.environ.setdefault("PALFIT", "resid")
from probes import iris_caption as ic
from probes import iris_palsample as ip

ds = ic.tagged([r for r in ic.data() if r[1].shape[0] * r[1].shape[1] <= ic.AREA])[ic.N_EVAL:]
pick = random.Random(1).sample([r for r in ds if len(np.unique(r[1].reshape(-1, 3), axis=0)) > int(os.environ.get("MINCOL", "0"))], 64)


def quant(a, n):
    lab = ip.oklab(torch.from_numpy(a.astype(np.float32) / 127.5 - 1))[None]
    pal = ip.fit(lab, n)
    q = ip.from_oklab(ip.nearest(lab.reshape(1, -1, 3), pal)).reshape(a.shape)
    return ((q.clamp(-1, 1) + 1) * 127.5).round().byte().numpy()


arms = {"raw": [a for _, a, _ in pick], "q16": [quant(a, 16) for _, a, _ in pick],
        "qbud": [quant(a, ip.budget(c)) for _, a, c in pick]}
out = os.environ.get("OUT", "scratchpad/quantreal")
np.savez_compressed(f"{out}/samples.npz", **{k: np.array(v, dtype=object) for k, v in arms.items()})
from PIL import Image
from pad import embed
vecs = {}
for k, v in arms.items():
    paths = []
    for j, a in enumerate(v):
        paths.append(f"{out}/{k}_{j:03d}.png")
        Image.fromarray(a).save(paths[-1])
    vecs[k] = embed.images(paths)
np.savez(f"{out}/vecs.npz", **vecs)
print({k: float(np.median([len(np.unique(a.reshape(-1, 3), axis=0)) for a in v])) for k, v in arms.items()})
