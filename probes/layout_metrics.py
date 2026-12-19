"""How good is a draw set's layout, with rendering taken out? Four readings on a coarse grid (2026-11-01).

The hybrid's finisher keeps its start's layout nearly pixel for pixel (student-duo.md, sstart1 hour 1), so the
layout source caps the result, and full-resolution scores mix layout with rendering. Every image here is first
reduced to its layout: Oklab block means on a grid 16 blocks across the long side, so a 128 px and a 512 px
canvas are compared at the same scale (handoff_level's fixed pool8 is kept beside it for the earlier numbers).

    auc8 / auc16  SigLIP two-sample AUC, draw vs its own prompt's real (paired folds; 0.5 = indistinguishable)
    lr1           R@1 of the grid image against the 128 prompts: does the layout alone carry the prompt?
    kid           KID x1000 of grid images against 1,024 grid reals from the training pool (not the bench's)
    comp          AUC of six model-free composition statistics (below), draw vs real, paired folds
    then each statistic's median gap to the reals in units of the reals' spread: bg (share of the canvas in the
    modal colour, the flat field), edge (contrast between neighbouring blocks), centre (share of the saliency mass
    in the central ninth), spread, lstd (tonal range), parts (connected regions of a 6-colour quantisation)

    taskset -c 8-19 env PAD_DEVICE=cpu BENCH=scratchpad/scene128 PYTHONPATH=. .venv/bin/python probes/layout_metrics.py ARM...

An ARM is anything handoff_level.load takes: an arm directory, file.npz:key, or a json of corpus ids.
"""
import json
import os
import pickle
import sys

import numpy as np

from probes.handoff_level import fit, load, pool
from probes.siglip_why import gauc, lab, reals, rgb

OUT = "scratchpad/layout_metrics"
N = 16
STATS = ("bg", "edge", "centre", "spread", "lstd", "parts")


def grid(a):
    import torch.nn.functional as F
    h, w = a.shape[:2]
    gh, gw = max(1, round(N * h / max(h, w))), max(1, round(N * w / max(h, w)))
    return F.adaptive_avg_pool2d(lab(a).permute(2, 0, 1)[None], (gh, gw))[0].permute(1, 2, 0).numpy()


def show(g):
    """The grid as an image SigLIP can read: 8 px blocks, NEAREST."""
    import torch
    return rgb(torch.from_numpy(g).repeat_interleave(8, 0).repeat_interleave(8, 1))


def stats(g):
    from scipy import ndimage
    from scipy.cluster.vq import kmeans2
    X = g.reshape(-1, 3)
    near = (np.linalg.norm(X[:, None] - X[None], axis=-1) < 0.05).sum(1)
    bg = float((np.linalg.norm(X - X[near.argmax()], axis=1) < 0.05).mean())
    edge = float(np.r_[np.linalg.norm(g[1:] - g[:-1], axis=-1).ravel(), np.linalg.norm(g[:, 1:] - g[:, :-1], axis=-1).ravel()].mean())
    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    sal = np.linalg.norm(g - np.median(border, 0), axis=-1) + 1e-6
    m = sal / sal.sum()
    yy, xx = np.meshgrid(np.linspace(-1, 1, g.shape[0]), np.linspace(-1, 1, g.shape[1]), indexing="ij")
    centre = float(m[(abs(yy) < 1 / 3) & (abs(xx) < 1 / 3)].sum())
    spread = float(np.sqrt((m * ((yy - (m * yy).sum()) ** 2 + (xx - (m * xx).sum()) ** 2)).sum()))
    _, lab_ = kmeans2(X.astype(np.float64), min(6, len(np.unique(X.round(3), axis=0))), seed=0, minit="++")
    lab_ = lab_.reshape(g.shape[:2])
    parts = sum(int((np.bincount(ndimage.label(lab_ == k)[0].ravel())[1:] >= 2).sum()) for k in np.unique(lab_))
    return [bg, edge, centre, spread, float(X[:, 0].std()), parts]


def ref_grids(n=1024):
    """Grid images of n training-pool reals outside the bench: KID needs a reference larger than 128."""
    path = f"{OUT}/_ref/grids.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    from PIL import Image

    from pad import db
    from probes import bench
    from probes import iris_caption as ic
    want = set(json.load(open(f"{bench.BENCH}/real_ids.json")))
    with open(ic.DATA, "rb") as fh:
        pool_ = sorted({i for i, _, _ in pickle.load(fh)} - want)
    ids = [int(i) for i in np.random.default_rng(0).choice(pool_, n, replace=False)]
    rows = db.connect().execute(f"SELECT coalesce(clean_path, path) FROM images WHERE id IN ({','.join(map(str, ids))})").fetchall()
    gs = [grid(np.asarray(Image.open(r[0]).convert("RGBA"))[..., :3]) for r in rows]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pickle.dump(gs, open(path, "wb"))
    return gs


def main(*arms):
    from probes import bench, prompt_follow, semgap
    real, _ = reals()
    T = bench.cache()["T"]
    rd = f"{OUT}/_reals"
    os.makedirs(rd, exist_ok=True)
    rg = [grid(a) for a in real]
    R16 = bench.fake_vecs(rd, "g16", [show(g) for g in rg])
    R8 = bench.fake_vecs(rd, "pool8", [pool(a, 8) for a in real])
    Xr = np.array([stats(g) for g in rg])
    mu, sd = Xr.mean(0), Xr.std(0) + 1e-9
    ref = semgap.unit(bench.fake_vecs(f"{OUT}/_ref", "g16", [show(g) for g in ref_grids()]))
    lr1_real = float(np.mean(prompt_follow.ranks(semgap.unit(R16), T) == 1))
    print(f"reals: lr1 {lr1_real:.3f}, kid {semgap.kid(semgap.unit(R16), ref):.4f}; medians "
          + " ".join(f"{k} {v:.3f}" for k, v in zip(STATS, np.median(Xr, 0))), flush=True)
    print(f"{'arm':34s} {'auc8':>6s} {'auc16':>6s} {'lr1':>6s} {'kid':>6s} {'comp':>6s} " + " ".join(f"{k:>7s}" for k in STATS))
    for arm in arms:
        fake, jobs, name = load(arm)
        fake = [fit(a, *real[j].shape[:2]) for a, j in zip(fake, jobs)]  # a no-op at the bench's sizes
        d = f"{OUT}/{name}"
        os.makedirs(d, exist_ok=True)
        fg = [grid(a) for a in fake]
        F16 = bench.fake_vecs(d, "g16", [show(g) for g in fg])
        F8 = bench.fake_vecs(d, "pool8", [pool(a, 8) for a in fake])
        a8, _, s8 = gauc(F8, R8[jobs], scores=True)
        a16, _, s16 = gauc(F16, R16[jobs], scores=True)
        r1 = prompt_follow.ranks(semgap.unit(F16), T[jobs]) == 1
        kid = semgap.kid(semgap.unit(F16), ref)
        Xf = np.array([stats(g) for g in fg])
        ac, _, sc = gauc((Xf - mu) / sd, (Xr[jobs] - mu) / sd, scores=True)
        gap = (np.median(Xf, 0) - np.median(Xr[jobs], 0)) / sd
        print(f"{name:34s} {a8:6.3f} {a16:6.3f} {r1.mean():6.3f} {kid:6.4f} {ac:6.3f} " + " ".join(f"{v:+7.2f}" for v in gap), flush=True)
        # per draw, for a paired difference between two arms: out-of-fold scores (draws first, then reals)
        np.savez(f"{d}/scores.npz", auc8=s8, auc16=s16, comp=sc, r1=r1, stats=Xf, jobs=jobs)


if __name__ == "__main__":
    main(*sys.argv[1:])
