# Train A on a deep carried map (2026-11-22, docs .../8-any-vs-raster/22). The test of the theory that the carried map
# is iterative inference converging on one hypothesis: real-label BCE rewards hedging between layouts, deploy rewards
# committing to one, so training on deep maps against real labels should teach A to discount its map (predicted: loses
# on DINO FD, like chain1). chain1 reused each window 32 times; here every step takes fresh windows, as links_mdm3.loss.
# A window's hide rate r is links_mdm3.loss's (u^(1/RP)); the draw step that hides r is t = 512 sqrt(1 - r) on sq. DEEP_K
# gradient-free passes at steps t i / K (i < K), committing real links in a random order as the draw does and carrying
# the map (sigmoid x (1 - known then)), then the gradient pass at t. One step costs about 1 + K/3 plain passes.
# The held CE in the eval keeps links_mdm3.loss (fixed rate, first-guess map), so it stays comparable across runs.
# Env as chain_soft.py's (queue_deep1.sh) plus DEEP_K (8); resume from a copied A.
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

K, T = int(os.environ.get("DEEP_K", "8")), 512
_loss = L3.loss


def loss(net, m, pl, g=None, rate=None, nmax=16384, cdrop=0.0):
    if rate is not None:  # the eval's held CE at a fixed rate
        return _loss(net, m, pl, g, rate, nmax, cdrop)
    b, dev = len(m), m.device
    v, lk, ins = L3.valid(m), L3.alinks(m), m != L3.OUTT
    cnt = L3.ncol(m).masked_fill(torch.rand(b, device=dev, generator=g) < cdrop, 0) if L3.CNT else None
    r = torch.rand(b, device=dev, generator=g) ** (1 / L3.RP)
    t = (T * (1 - r).sqrt()).long().clamp(max=T)
    rank = torch.rand(v.shape, device=dev, generator=g).masked_fill(~v, 2).flatten(1).argsort(1).argsort(1).view(v.shape).float()
    cum = torch.from_numpy(np.stack([np.r_[0, schedule(int(x), T, "sq")] for x in v.flatten(1).sum(1).tolist()])).float().to(dev)
    known = lambda s: (v & (rank < cum.gather(1, s[:, None])[:, :, None, None])).float()  # noqa: E731
    soft = None
    with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        with torch.no_grad():
            for i in range(K):
                kn = known(t * i // K)
                soft = net(lk * kn, kn, ins, pl, None, soft, cnt).float().sigmoid() * (1 - kn)
        kn = known(t)
        at4 = (v & (kn == 0)).nonzero()
        if len(at4) > nmax:
            at4 = at4[torch.randperm(len(at4), device=dev, generator=g)[:nmax]]
        lo = net(lk * kn, kn, ins, pl, at4[:, :3], soft, cnt).float()
    lo = lo.gather(1, at4[:, 3:])[:, 0]
    return nn.functional.binary_cross_entropy_with_logits(lo, lk[at4[:, 0], at4[:, 1], at4[:, 2], at4[:, 3]])


if __name__ == "__main__":
    print(f"deep_map: {K} gradient-free carried passes before each gradient pass, fresh windows", flush=True)
    L3.loss = loss
    sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "link_ladder.py")]
    runpy.run_path(sys.argv[0], run_name="__main__")
