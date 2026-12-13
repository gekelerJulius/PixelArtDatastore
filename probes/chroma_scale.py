"""A sample set's chroma scaled in Oklab after the fact, written as new arms beside it so
c2st.py (both critics) and prompt_follow.py read it unchanged. This is how
docs/generation/past-ddo.md's x0.9 / x0.8 rows were made. L and hue stay, and so does the
colour count. The sampler's own `CHROMA` does the same thing inside iris_palsample.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu .venv/bin/python \
        probes/chroma_scale.py scratchpad/iris_palsample/matched_x0_ddo pal OUTDIR 0.9 0.8

writes OUTDIR/{samples,vecs}.npz with arms <arm>_d90, <arm>_d80 (SigLIP2 on the CPU, ~1 min each).
"""
import os
import sys

import numpy as np


def scale(a, f):
    import torch

    from probes.pixcolor import from_oklab, oklab
    from pad.gen.finish import colours
    cols, inv, _ = colours(a)  # per colour, not per pixel: see colours()
    lab = oklab(torch.from_numpy(cols.astype(np.float32) / 127.5 - 1))
    lab[..., 1:] *= f
    return (((from_oklab(lab).clamp(-1, 1).numpy() + 1) * 127.5).round().astype(np.uint8))[inv].reshape(a.shape)


def main():
    from PIL import Image

    from pad import embed
    src, arm, out, fs = sys.argv[1], sys.argv[2], sys.argv[3], [float(f) for f in sys.argv[4:]]
    os.makedirs(out, exist_ok=True)
    z = np.load(f"{src}/samples.npz", allow_pickle=True)
    S, V = {}, {}
    for f in fs:
        name = f"{arm}_d{round(f * 100)}"
        S[name] = np.array([scale(a, f) for a in z[arm]], dtype=object)
        paths = [f"{out}/{name}_{j:03d}.png" for j in range(len(S[name]))]
        for p, a in zip(paths, S[name]):
            Image.fromarray(a).save(p)
        V[name] = embed.images(paths)
        print(name, "embedded", flush=True)
    keep = {k: z[k] for k in ("jobs", "cfg") if k in z.files}  # bench.py --diff pairs arms by their jobs
    np.savez(f"{out}/samples.npz", **S, **keep)
    np.savez(f"{out}/vecs.npz", **V)


if __name__ == "__main__":
    main()
