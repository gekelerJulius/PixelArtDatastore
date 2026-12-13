"""How close is each draw to something the generator was trained on? (2026-10-29, moonshots.md)

bench.py cannot tell generation from lookup: the nearest training-pool real per prompt, cropped to the canvas,
scores pixel 0.544 / SigLIP 0.538 / R@1 0.938, past every generator. So every arm also reports its nearest
training-pool image by SigLIP cosine (median, and the share at >= 0.9, plan_prompts' near-copy line). The bench's
own reals against the same pool are the natural level: what a new image from the same population looks like.

    taskset -c 8-19 env PAD_DEVICE=cpu MIN_SIDE=128 MAX_SIDE=512 IRIS_K=2 BENCH=scratchpad/scene128 PYTHONPATH=. \
        .venv/bin/python probes/novelty.py ARM_DIR...   (run bench.py on each first: it writes vecs.npz)
"""
import json
import os
import sys

import numpy as np


def pool():
    from pad import db, dupes
    from probes import iris_caption as ic
    bench = os.environ.get("BENCH", "scratchpad/scene128")
    want = set(json.load(open(f"{bench}/real_ids.json")))
    ids = sorted({i for i, _, _ in ic.data()} - want)
    _, V = dupes.vectors(db.connect(), device="cpu", where=f"image_id IN ({','.join(map(str, ids))})", live=False)
    V = V.float().numpy()
    return V / np.linalg.norm(V, axis=1, keepdims=True), bench


def nearest(F, V):
    F = F / np.linalg.norm(F, axis=1, keepdims=True)
    return (F @ V.T).max(1)


def row(name, m):
    print(f"{name:28s} nn cos p50 {np.median(m):.3f}  p90 {np.quantile(m, 0.9):.3f}  >=0.9 {np.mean(m >= 0.9):.3f}",
          flush=True)


if __name__ == "__main__":
    from probes import bench as b
    V, bench = pool()
    row("reals (bench)", nearest(b.cache()["R"], V))
    for d in sys.argv[1:]:
        z = np.load(f"{d}/vecs.npz")
        row(os.path.basename(d.rstrip("/")), nearest(z[[k for k in z.files if not k.endswith("__key")][0]], V))
