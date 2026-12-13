"""The coarse code's cheap read (todo/215): no draws, seconds. For an arch.cq A, on the bench's held batches:

* held link BCE at 50 / 90 % hidden with the real window's code cut to its first k channels, k = 0 (none) .. cq: how
  much each bit budget tells A, where it counts (90 % hidden is the start of a draw, where the layout is chosen);
* the same with another window's full code (shuf): above k = 0 means A trusts the code over its own reading, which
  zseed1's seed never earned (todo/212);
* the code's use: each channel's level entropy (bits, of log2 cql) and the distinct codes per cell over the bench;
* the detail level inside the code (owner): held R^2 of a ridge from each window's per-channel level mean and std to
  its log real region count (2-fold over the bench). Near 1: the code already carries the detail scalar, no token needed.

    python probes/palette/code_ladder.py A.pt [--out DIR]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path[:0] = ["."]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a")
    ap.add_argument("--out")
    args = ap.parse_args()
    import torch
    from pad.gen.edgecol import eval as E, nets as N
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bench = E.load_bench(dev)
    A, step = E.load_net(args.a, dev)
    a = A.arch
    assert a.cq, "an arch.cq A"
    pvs = [pv.to(dev) for _, _, pv in bench["held_raw"]]

    def bce(rate, keep, shuf=False):
        g, out = torch.Generator(dev).manual_seed(1), []
        for (m, pl), pv in zip(bench["held"], pvs):
            with torch.no_grad(), torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
                z = A.code(m.roll(1, 0) if shuf else m, torch.full((len(m),), keep, device=dev))
                out.append(float(N.a_loss(A, m, pl, g, rate, pv=pv, z=z)))
        return float(np.mean(out))

    res = {"a": args.a, "step": step, "cq": a.cq, "cqs": a.cqs, "cql": a.cql,
           "bits_per_channel_cell": float(np.log2(a.cql)), "cells": (64 // a.cqs) ** 2}
    for r in (0.5, 0.9):
        res[f"bce{int(r * 100)}"] = [bce(r, k) for k in range(a.cq + 1)]
        res[f"bce{int(r * 100)}_shuf"] = bce(r, a.cq, shuf=True)
    with torch.no_grad():
        m = bench["btk"]
        q = torch.cat([A.code(m[i:i + 64], torch.full((len(m[i:i + 64]),), a.cq, device=dev))[..., :a.cq]
                       for i in range(0, len(m), 64)])
    lv = ((q + 1) * (a.cql - 1) / 2).round().long()  # (n, c, c, cq) levels 0..cql-1
    ent = []
    for ch in range(a.cq):
        p = torch.bincount(lv[..., ch].flatten(), minlength=a.cql).float()
        p = p[p > 0] / p.sum()
        ent.append(float(-(p * p.log2()).sum()))
    res["level_entropy_bits"] = ent
    flat = (lv * a.cql ** torch.arange(a.cq, device=dev)).sum(-1).flatten(1)  # (n, cells) one id a cell
    reg = torch.cat([N.regions(N.alinks(m[i:i + 64], a.nl).float(), bench["bins"][i:i + 64], torch.Generator(dev).manual_seed(0))
                     ["isreg"].view(len(m[i:i + 64]), N.GG).sum(1).float() for i in range(0, len(m), 64)])
    X = torch.cat([q.mean((1, 2)), q.std((1, 2))], 1).double().cpu().numpy()
    y = np.log(reg.double().cpu().numpy())
    h, r2 = len(y) // 2, []
    for tr, te in ((slice(0, h), slice(h, None)), (slice(h, None), slice(0, h))):
        A1 = np.c_[X[tr], np.ones(len(X[tr]))]
        w = np.linalg.solve(A1.T @ A1 + 1e-2 * np.eye(A1.shape[1]), A1.T @ y[tr])
        r2.append(1 - ((np.c_[X[te], np.ones(len(X[te]))] @ w - y[te]) ** 2).mean() / y[te].var())
    res["detail_r2"] = float(np.mean(r2))
    res["distinct_codes_per_cell"] = float(np.mean([len(torch.unique(flat[:, j])) for j in range(flat.shape[1])]))
    for r in (50, 90):
        print(f"bce{r} by channels kept 0..{a.cq}: " + " ".join(f"{x:.4f}" for x in res[f"bce{r}"])
              + f"   shuf {res[f'bce{r}_shuf']:.4f}")
    print("level entropy (bits, of %.2f): " % np.log2(a.cql) + " ".join(f"{x:.2f}" for x in ent)
          + f"   distinct codes a cell: {res['distinct_codes_per_cell']:.0f} of {len(m)} windows")
    print(f"detail: held R^2 of log regions from the code's window stats {res['detail_r2']:.3f}")
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        json.dump(res, open(f"{args.out}/code_ladder.json", "w"), indent=1)


if __name__ == "__main__":
    main()
