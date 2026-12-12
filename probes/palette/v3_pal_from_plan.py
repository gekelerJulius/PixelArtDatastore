"""How much of an image's palette does its plan pyramid (and its image vector) say? (one3_pyr's palette window)

For held queries, the reference images whose plan, up to each pyramid level, shares the most codes with the query's
(bag of codes, cosine on counts), and how far their palettes are from the query's: symmetric chamfer over used slots
in RGB / 255. Read against random references (nothing known) and the image vector's neighbours (SigLIP, what
the draw is given). Where the gain stops with depth is where the palette has what it needs from the plan.

    taskset -c 8-19 .venv/bin/python probes/palette/v3_pal_from_plan.py [--refs 200000] [--queries 2000] [--k 10]
"""
import argparse

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from pad.gen.one3 import pyramid

R = "scratchpad/v3"


def chamfer(a, na, b, nb):
    """palettes (n, 64, 3) uint8 with their used counts -> symmetric chamfer, mean of both directions, RGB / 255"""
    a, b = torch.from_numpy(a).float() / 255, torch.from_numpy(b).float() / 255
    d = torch.cdist(a, b)
    ia = torch.arange(64)[None] < torch.from_numpy(na)[:, None]
    ib = torch.arange(64)[None] < torch.from_numpy(nb)[:, None]
    d = d.masked_fill(~ib[:, None, :], 9).min(2).values, d.masked_fill(~ia[:, :, None], 9).min(1).values
    return ((d[0] * ia).sum(1) / ia.sum(1) + (d[1] * ib).sum(1) / ib.sum(1)).numpy() / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", type=int, default=200000)
    ap.add_argument("--queries", type=int, default=2000)
    ap.add_argument("--k", type=int, default=10)
    o = ap.parse_args()
    torch.set_num_threads(12)
    done = int(np.load(f"{R}/plan_done.npy"))
    held, npal = np.load(f"{R}/held.npy", mmap_mode="r")[:done], np.load(f"{R}/npal.npy")[:done]
    ok = npal > 0
    rng = np.random.default_rng(0)
    qs = np.sort(rng.choice(np.flatnonzero(held & ok), o.queries, replace=False))
    rs = np.sort(rng.choice(np.flatnonzero(~held & ok), o.refs, replace=False))
    rows = np.concatenate([qs, rs])
    pals, plan = np.load(f"{R}/pals.npy", mmap_mode="r")[rows], np.load(f"{R}/plan.npy", mmap_mode="r")[rows]
    n = npal[rows]
    cen = F.normalize(torch.from_numpy(np.load(f"{R}/plan_k1024.npy")), dim=-1)
    lv = [F.normalize(torch.from_numpy(np.load(f"{R}/pyr_k1024_s{2 ** i}.npy")), dim=-1) for i in range(4)]
    pl = torch.from_numpy(plan.astype(np.int64))
    codes = [torch.cat(c) for c in zip(*(pyramid(pl[i:i + 8192], cen, lv, 1024) for i in range(0, len(pl), 8192)))]
    codes.append(pl)
    nq = len(qs)
    score = lambda d: float(d.mean())
    rand = chamfer(pals[:nq], n[:nq], pals[nq + rng.integers(0, len(rs), nq)], n[nq + rng.integers(0, len(rs), nq)])
    print(f"{nq} queries, {len(rs)} refs, k {o.k}: palette chamfer (RGB / 255), lower is closer")
    print(f"random reference      {score(rand):.4f}")

    def knn(sim, name):
        top = np.argsort(-sim, 1)[:, :o.k]
        d = np.stack([chamfer(pals[:nq], n[:nq], pals[nq + top[:, j]], n[nq + top[:, j]]) for j in range(o.k)], 1)
        v = score(d)
        print(f"{name:<21} {v:.4f}  ({1 - v / score(rand):+.1%} of random's distance closed)")

    sig = F.normalize(torch.from_numpy(np.load(f"{R}/sig.npy", mmap_mode="r")[rows].astype(np.float32)), dim=-1)
    knn((sig[:nq] @ sig[nq:].T).numpy(), "image vector")
    acc, off = None, 0
    for c, side in zip(codes, (1, 2, 4, 8, 16)):
        K = 1026
        flat = c.flatten(1).numpy()
        m = sp.csr_matrix((np.ones(flat.size), (np.repeat(np.arange(len(flat)), flat.shape[1]), flat.ravel() + off)),
                          shape=(len(flat), 5 * K))
        off += K
        acc = m if acc is None else acc + m
        nrm = sp.diags(1 / np.sqrt(acc.multiply(acc).sum(1).A.ravel()))
        a = nrm @ acc
        knn((a[:nq] @ a[nq:].T).toarray(), f"plan to {side} x {side}")
        if side == 2:
            s2 = (a[:nq] @ a[nq:].T).toarray()
    sim = s2 + (sig[:nq] @ sig[nq:].T).numpy()
    knn(sim, "image vector + 2 x 2")


if __name__ == "__main__":
    main()
