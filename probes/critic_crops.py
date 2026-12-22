"""What in a 64px crop makes the pix critic call it fake? Many crops per draw and per held-out real, each scored by
the live pix critic and described by what is in it: colours, share of pixels that differ from their right/down
neighbour (edge density), share of checkerboard 2x2 cells (dither), share of the crop's modal colour (flat area).
Prints the mean of each feature for reals and draws, and the least-squares weight of each (standardised) feature on
the crop logit within the draws, so a feature the critic leans on shows up as a large weight, and one where the sets
differ AND the critic leans shows up in both.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu .venv/bin/python probes/critic_crops.py CRIT.pt DRAWDIR"""
import json
import sys

import numpy as np

CROPS = 12
NAMES = ("colours", "edge", "checker", "modal", "dark")


def feats(q):
    """q (3, c, c) in [-1, 1] -> the five numbers in NAMES."""
    a = np.round((q.permute(1, 2, 0).numpy() + 1) * 127.5).astype(np.int32)
    k = a[..., 0] * 65536 + a[..., 1] * 256 + a[..., 2]
    _, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
    ne = np.r_[(k[:, 1:] != k[:, :-1]).ravel(), (k[1:] != k[:-1]).ravel()].mean()
    cell = (k[:-1, :-1] == k[1:, 1:]) & (k[:-1, 1:] == k[1:, :-1]) & (k[:-1, :-1] != k[:-1, 1:])
    return len(cnt), ne, cell.mean(), cnt.max() / k.size, a.mean() / 255


def main(crit, drawdir, n=128):
    import torch
    torch.set_num_threads(12)
    real_autocast = torch.autocast
    torch.autocast = lambda *a, **k: real_autocast("cpu", torch.bfloat16)
    torch.nn.Module.cuda = lambda self, *a: self
    import pad.gen.critics as C
    from pad.gen import config, data
    from pad.gen.reals import snap
    from pad.gen.siglip import Sig
    C.Sig = lambda dev: Sig("cpu")
    t = config.load("pad/gen/recipes/duo6.toml", config.Train)
    ck = torch.load(crit, weights_only=False)
    cr = C.Critics(t, ck["state"])
    cr.disc.load_state_dict(ck["disc"])
    hold = set(json.load(open(t.hold)))
    held = [r[1] for r in data.load(t.min_side, t.max_side, t.pref) if r[0] in hold][:n]
    z = np.load(f"{drawdir}/samples.npz", allow_pickle=True)
    draws = [np.asarray(a)[..., :3].copy() for a in z["pal"]][:n]

    def x(a):
        v = torch.from_numpy(np.ascontiguousarray(a[..., :3])).permute(2, 0, 1).float() / 127.5 - 1
        return snap(v[None], t.ncol_cap)[0] if len(np.unique(a[..., :3].reshape(-1, 3), axis=0)) > t.ncol_cap else v

    def run(arrs):
        rng, F_, L = np.random.default_rng(3), [], []
        for a in arrs:
            v = x(a)
            cs = cr.pix_crops([v], rng, CROPS)
            with torch.no_grad():
                L += cr.pix_logit(cs).tolist()
            F_ += [feats(q) for q in cs]
        return np.array(F_), np.array(L)
    fr, lr = run(held)
    fd, ld = run(draws)
    print(f"crops: {len(lr)} real, {len(ld)} draw; mean logit real {lr.mean():+.2f} draw {ld.mean():+.2f}")
    mu, sd = np.r_[fr, fd].mean(0), np.r_[fr, fd].std(0) + 1e-9
    for name, f in (("real", fr), ("draw", fd)):
        print(f"{name:5s} mean " + "  ".join(f"{k} {v:.3f}" for k, v in zip(NAMES, f.mean(0))))
    for name, f, l in (("draw", fd, ld), ("real", fr, lr)):
        w = np.linalg.lstsq(np.c_[(f - mu) / sd, np.ones(len(l))], l, rcond=None)[0]
        print(f"{name:5s} crop-logit weight per SD: " + "  ".join(f"{k} {v:+.2f}" for k, v in zip(NAMES, w)))
    # the draws' worst tenth against their best tenth
    o = np.argsort(ld)
    lo, hi = fd[o[:len(o) // 10]], fd[o[-len(o) // 10:]]
    print("draw crops, most-fake tenth: " + "  ".join(f"{k} {v:.3f}" for k, v in zip(NAMES, lo.mean(0))))
    print("draw crops, most-real tenth: " + "  ".join(f"{k} {v:.3f}" for k, v in zip(NAMES, hi.mean(0))))


if __name__ == "__main__":
    main(*sys.argv[1:3])
