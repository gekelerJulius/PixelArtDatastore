"""Ghost contours: does deploy's Potts finish draw them, and does a penalty that never charges a near pair more than
a far one stop it? (2026-10-31, DUO hour 5: the raw draws have smooth skies, the finished ones 1 px wavy outlines.)

pixcolor.potts charges a pair closer than SOFT `soft + any` and a farther pair only `any`. A pixel on a soft A|B
boundary keeping A pays 2 (soft + any) = 0.015; turning into a colour >= SOFT away pays 4 any + SOFT^2 ~ 0.0096, so
the ramp's cheapest state is a seam of a third colour. "mono" charges every differing pair at least what a soft pair
costs, so a seam is never cheaper than one of the two sides.

thin = a pixel unlike both of its opposite neighbours on an axis (left and right, or up and down) that is not an
orphan: a 1 px line. Native grid, exact colours. CPU, seconds:

    env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/potts_seam.py [samples dir] [OUT dir]
"""
import os
import pickle
import sys

import numpy as np

from probes.pix_orphan_sense import orphan_mask

SRC = sys.argv[1] if len(sys.argv) > 1 else "scratchpad/iris_palsample/s128_duo_5h_retr_c3s6"
OUT = sys.argv[2] if len(sys.argv) > 2 else None


def stats(a):
    a = np.asarray(a)[..., :3].astype(int)
    p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge")
    d = lambda b: np.abs(b - a).max(-1) > 0  # noqa: E731
    u, dn, le, ri = d(p[:-2, 1:-1]), d(p[2:, 1:-1]), d(p[1:-1, :-2]), d(p[1:-1, 2:])
    orph = u & dn & le & ri
    thin = ((le & ri) | (u & dn)) & ~orph
    return thin.mean(), orph.mean(), (le | u).mean()


def potts(lab, soft, any_, mono, iters=8, local=False):
    """pixcolor.potts without the dither hold, with the far-pair charge as the variable. local: a pixel may only
    keep its colour or take one of its 4 neighbours', so no third colour can appear on a boundary at any price."""
    import torch
    import torch.nn.functional as F

    from probes.pixcolor import SOFT
    h, w, _ = lab.shape
    pal, lbl = torch.unique(lab.reshape(-1, 3), dim=0, return_inverse=True)
    lbl = lbl.reshape(h, w)
    data = ((lab[:, :, None] - pal) ** 2).sum(-1)
    pd = torch.cdist(pal, pal)
    near = ((pd < SOFT) & (pd > 0)).float()
    pen = (soft + any_) * (pd > 0).float() if mono else soft * near + any_ * (pd > 0).float()
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    for _ in range(iters):
        for par in (0, 1):
            p = F.pad(lbl[None, None].float(), (1, 1, 1, 1), mode="replicate")[0, 0].long()
            nb = torch.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]], -1)
            cost = data + pen[:, nb].permute(1, 2, 3, 0).sum(2)
            if local:
                ok = torch.zeros_like(cost, dtype=torch.bool).scatter_(-1, torch.cat([lbl[..., None], nb], -1), True)
                cost = cost.masked_fill(~ok, float("inf"))
            new = cost.argmin(-1)
            lbl = torch.where((yy + xx) % 2 == par, new, lbl)
    return pal[lbl]


def run(a, soft, any_, mono, local=False):
    import torch

    from probes.pixcolor import from_oklab, oklab
    lab = oklab(torch.from_numpy(np.asarray(a)[..., :3].astype(np.float32) / 127.5 - 1))
    out = from_oklab(potts(lab, soft, any_, mono, local=local))
    return ((out.clamp(-1, 1) + 1) * 127.5).round().numpy().astype(np.uint8)


def main():
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "12")))
    z = np.load(f"{SRC}/samples.npz", allow_pickle=True)
    real = [r[1] for r in pickle.load(open("scratchpad/scene128/data.pkl", "rb"))]
    row = lambda name, xs: print(f"{name:28s} " + "  ".join(  # noqa: E731
        f"{k} {v:.4f}" for k, v in zip(("thin", "orphan", "edge"), np.median([stats(a) for a in xs], 0))), flush=True)
    row("reals", real)
    row("raw (no finish)", z["raw_pal"])
    row("deploy finish (pal)", z["pal"])
    arms = {}
    # ARMS=local: only the deploy control and the neighbour-only arm (2026-10-31, hour 7: seams read as garbage, not
    # outlines, on flat greys and flame gradients)
    # local at deploy strength leaves too little 1 px detail (orphan 0.011, thin 0.074 against the reals' 0.031,
    # 0.102) and costs SigLIP +0.037 [+0.016, +0.058] on hour 7, so the weaker ones ask whether detail density was it
    arms_ = (("potts 0.006,0.0015", 0.006, 0.0015, False, False), ("local 0.006,0.0015", 0.006, 0.0015, False, True))
    if os.environ.get("ARMS") == "localweak":
        arms_ = (("local 0.002,0.0005", 0.002, 0.0005, False, True), ("local 0.0008,0.0002", 0.0008, 0.0002, False, True))
    elif os.environ.get("ARMS") != "local":
        arms_ += (("mono 0.0075", 0.006, 0.0015, True, False),
                  ("mono 0.004", 0.003, 0.001, True, False),
                  ("mono 0.002", 0.0015, 0.0005, True, False),
                  # deploy's near charge (0.0075), far raised just past the seam threshold:
                  # 4 far + SOFT^2 >= 2 near needs far >= 0.00285
                  ("potts 0.0045,0.003", 0.0045, 0.003, False, False))
    for name, soft, any_, mono, local in arms_:
        arms[name] = [run(a, soft, any_, mono, local) for a in z["raw_pal"]]
        row(name, arms[name])
    if OUT:  # chroma x0.8 as deploy's finish does after Potts, so the bench compares like with like
        from probes.chroma_scale import scale
        os.makedirs(OUT, exist_ok=True)
        res = {"jobs": z["jobs"]}
        for name, xs in arms.items():
            o = np.empty(len(xs), object)
            o[:] = [scale(a, 0.8) for a in xs]
            res[name.split()[0] + name.split()[1].replace(".", "").replace(",", "_")] = o
        np.savez(f"{OUT}/samples.npz", **res)
        print(list(res))


if __name__ == "__main__":
    main()
