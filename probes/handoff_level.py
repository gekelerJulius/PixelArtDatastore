"""At what level of abstraction do the deploy draws stop being distinguishable from the reals? (2026-10-28)

A stage trained on reals transfers to generated inputs only if its inputs look alike in both cases. Abstract the
draws and their prompts' reals the same way, and a level where SigLIP reads chance is a hand-off where a stage
trained purely on abstract(real) -> real sees no train/test gap. Both sides go through the fakes' embed path, a
draw and its prompt's real share a fold (GroupKFold), so an identical pair reads 0.5.

    pool k  Oklab mean of each k x k block, NEAREST back up: the layout and tone with fine detail removed
    km k    each image's own k-means palette at full size: planes and shapes with shading and dither removed

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 PYTHONPATH=. .venv/bin/python probes/handoff_level.py [ARM_DIR|IDS.json [LEVEL,...]]
"""
import json
import os
import sys

import numpy as np

from probes.siglip_why import gauc, lab, reals, rgb

OUT = "scratchpad/handoff_level"


def pool(a, k):
    import torch.nn.functional as F
    h, w = a.shape[:2]
    x = F.avg_pool2d(lab(a).permute(2, 0, 1)[None], k, ceil_mode=True)[0].permute(1, 2, 0)
    return rgb(x.repeat_interleave(k, 0).repeat_interleave(k, 1)[:h, :w])


def km(a, k):
    from probes.pixcolor import kmeans, nearest
    x = lab(a).reshape(1, -1, 3)
    return rgb(nearest(x, kmeans(x, k)).reshape(a.shape))


def fit(a, h, w):
    """Centre-crop to h:w, then NEAREST to h x w."""
    from PIL import Image
    ch, cw = min(a.shape[0], a.shape[1] * h // w), min(a.shape[1], a.shape[0] * w // h)
    y0, x0 = (a.shape[0] - ch) // 2, (a.shape[1] - cw) // 2
    return np.asarray(Image.fromarray(a[y0:y0 + ch, x0:x0 + cw]).resize((w, h), Image.NEAREST))


LEVELS = {"ident": lambda a: a, "pool2": lambda a: pool(a, 2), "pool4": lambda a: pool(a, 4),
          "pool8": lambda a: pool(a, 8), "km8": lambda a: km(a, 8), "km4": lambda a: km(a, 4)}


def load(arm_dir):
    """(draws, jobs, name): an arm directory, a samples.npz:key cache (SANA's layouts carry no jobs), or a json of
    corpus ids, one per prompt (plan_prompts' picks: a real in place of each draw)."""
    from probes import bench
    if arm_dir.endswith(".json"):
        from PIL import Image

        from pad import db
        ids = json.loads(open(arm_dir).read())
        path = dict(db.connect().execute(f"SELECT id, coalesce(clean_path, path) FROM images WHERE id IN "
                                         f"({','.join(map(str, ids))})").fetchall())
        # each pick at its target's canvas (aspect crop, NEAREST), as iris_palsample's image plan uses it: at its own
        # size a 512 px pick's pool8 is four times finer than a 128 px target's, and the ladder read the size
        sizes = [p[1:3] for p in json.loads(open(f"{bench.BENCH}/prompts.json").read())]
        return [fit(np.asarray(Image.open(path[i]).convert("RGBA"))[..., :3], *hw) for i, hw in zip(ids, sizes)], \
            np.arange(len(ids)), os.path.basename(os.path.dirname(arm_dir))
    path, _, key = arm_dir.partition(":")
    path = path if path.endswith(".npz") else f"{path}/samples.npz"
    z = np.load(path, allow_pickle=True)
    key = key or next(k for k in z.files if k not in ("jobs", "cfg", "resid") and not k.startswith("raw_"))
    jobs = z["jobs"][:, 0] if "jobs" in z.files else np.arange(len(z[key]))
    name = os.path.basename(os.path.dirname(path)) + ("" if key in ("pal", "student", "ims") else f"_{key}")
    return [a[..., :3] for a in z[key]], jobs, name


def main(arm_dir="scratchpad/iris_palsample/s128_ddo_cfg4.5", levels=",".join(LEVELS)):
    fake, jobs, name = load(arm_dir)
    real = [r[..., :3] for r in reals()[0]]
    real = [real[j] for j in jobs]  # the real drawn from the same prompt, so the pair shares a fold
    d = f"{OUT}/{name}"
    os.makedirs(d, exist_ok=True)
    print(f"{arm_dir}: {len(fake)} draws; AUC of abstract(draw) vs abstract(real), 0.5 = indistinguishable")
    from pad import util
    y = np.r_[np.ones(len(fake)), np.zeros(len(fake))]
    out = dict(np.load(f"{d}/scores.npz")) if os.path.exists(f"{d}/scores.npz") else {}
    for name in levels.split(","):
        f = LEVELS[name]
        F = bench.fake_vecs(d, f"fake_{name}", [f(a) for a in fake])
        R = bench.fake_vecs(d, f"real_{name}", [f(a) for a in real])
        auc, _, out[name] = gauc(F, R, scores=True)
        from sklearn.metrics import roc_auc_score
        lo, hi = util.boot(roc_auc_score, y, out[name])
        print(f"  {name:6s} {auc:.3f} [{lo:.3f}, {hi:.3f}]", flush=True)
        np.savez(f"{d}/scores.npz", **out)  # out-of-fold scores, draws first then reals, for a paired diff


if __name__ == "__main__":
    main(*sys.argv[1:])
