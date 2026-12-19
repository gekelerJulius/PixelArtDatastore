# Train A on its own carried soft map (2026-11-22, docs .../8-any-vs-raster/21-a-s-carried-soft-map.md). soft1: the map
# carried through the 512-step draw is worth DINO FD 15.0 -> 6.5 over a first guess at the same mask, but training only
# ever shows the first guess. Here the training state is a deploy chain: a pool of POOL x BATCH real windows, each walked
# from an empty mask to full along the sq schedule in CHAIN_V visits (visit j sits at draw step 512 (j / V)^CHAIN_P: at
# P 1 the visits hide what deploy's passes hide; P 2 crowds them into the near-empty start where the map forms). One visit is one training pass: the window's known links
# (real, teacher forced), its plan and count, and the map the previous visit's pass made (sigmoid x (1 - known then),
# stale on links committed since, as the sampler leaves them). That pass is the gradient pass, and its output is the
# next visit's map, so a chain costs no extra pass (today's loss spends 0.5 of a gradient-free one). A window is used
# CHAIN_V times, so it sees CHAIN_V / 64 of the distinct windows a plain step does: watch the held BCE for overfitting.
# The held CE in the eval keeps links_mdm3.loss (a fixed rate, first-guess map), so it stays comparable across runs.
# Env as probes/palette/link_ladder.py's trainer (queue_rp3.sh) plus CHAIN_V (32), CHAIN_P (1), POOL (16); resume from a copied A.
import os
import runpy
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("LINKS", "1")
import links_mdm3 as L3  # noqa: E402
from draw_order_probe import schedule  # noqa: E402

V, POOL, T = int(os.environ.get("CHAIN_V", "32")), int(os.environ.get("POOL", "16")), 512
PW = float(os.environ.get("CHAIN_P", "1"))
NMAX = 16384
_loss, S = L3.loss, {}


def _fill(rows, m, pl, cdrop, g):
    """slots `rows` take the batch's first len(rows) windows, at visit 0 with an empty map"""
    k, dev = len(rows), m.device
    m, pl = m[:k], pl[:k]
    v = L3.valid(m)
    S["m"][rows], S["pl"][rows] = m, pl
    S["cnt"][rows] = L3.ncol(m).masked_fill(torch.rand(k, device=dev, generator=g) < cdrop, 0) if L3.CNT else 0
    S["rank"][rows] = torch.rand(v.shape, device=dev, generator=g).masked_fill(~v, 2).flatten(1).argsort(1).argsort(1).view(v.shape).float()
    S["soft"][rows] = 0
    S["j"][rows] = 0
    n = v.flatten(1).sum(1).tolist()
    S["cum"][rows] = torch.from_numpy(np.stack([np.r_[0, schedule(int(x), T, "sq")] for x in n])).float().to(dev)


def loss(net, m, pl, g=None, rate=None, nmax=NMAX, cdrop=0.0):
    if rate is not None:  # the eval's held CE at a fixed rate
        return _loss(net, m, pl, g, rate, nmax, cdrop)
    b, dev = len(m), m.device
    if not S:
        P = POOL * b
        S.update(m=m.new_zeros((P, *m.shape[1:])), pl=pl.new_zeros((P, *pl.shape[1:])),
                 cnt=torch.zeros(P, dtype=torch.long, device=dev), rank=torch.zeros(P, *m.shape[1:], L3.NL, device=dev),
                 soft=torch.zeros(P, *m.shape[1:], L3.NL, device=dev), cum=torch.zeros(P, T + 1, device=dev),
                 j=torch.full((P,), V, device=dev), k=0, first=True)
    rows = torch.arange(S["k"] * b, (S["k"] + 1) * b, device=dev)
    S["k"] = (S["k"] + 1) % POOL
    done = rows[S["j"][rows] >= V]
    if len(done):
        _fill(done, m, pl, cdrop, g)
        if S["first"]:  # the first fill starts at random visits, so the pool's chains are out of step from then on
            S["j"][done] = torch.randint(0, V, (len(done),), device=dev, generator=g)
    if S["k"] == 0:
        S["first"] = False
    M, PL, J = S["m"][rows], S["pl"][rows], S["j"][rows]
    v, lk = L3.valid(M), L3.alinks(M)
    t = (T * (J.float() / V) ** PW).long()
    kn = (v & (S["rank"][rows] < S["cum"][rows].gather(1, t[:, None])[:, :, None, None])).float()
    hid = v & (kn == 0)
    at = hid.any(-1).nonzero()
    cnt = S["cnt"][rows] if L3.CNT else None
    with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        lo = net(lk * kn, kn, M != L3.OUTT, PL, at, S["soft"][rows], cnt).float()
    w, y, x = at.unbind(1)
    soft = torch.zeros_like(lk)
    soft[w, y, x] = lo.detach().sigmoid() * (1 - kn[w, y, x])
    S["soft"][rows] = soft
    S["j"][rows] = J + 1
    h = hid[w, y, x]  # (n, NL)
    pick = h.nonzero()
    if len(pick) > nmax:
        pick = pick[torch.randperm(len(pick), device=dev, generator=g)[:nmax]]
    return nn.functional.binary_cross_entropy_with_logits(lo[pick[:, 0], pick[:, 1]], lk[w, y, x][pick[:, 0], pick[:, 1]])


if __name__ == "__main__":
    print(f"chain_soft: {V} visits a window at steps {T} (j / V)^{PW:g} of sq, pool {POOL} batches", flush=True)
    L3.loss = loss
    sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "link_ladder.py")]
    runpy.run_path(sys.argv[0], run_name="__main__")
