# links_mdm6 plus drawn-context training (DRAWN=n, 2026-11-20). The link ladder (docs .../8-any-vs-raster/17-the-link-ladder.md)
# found A's gap made early: given 30% of the real links A+B reads 5.9 DINO FD against 10.5 from A's own draw, while the
# per-window join share is right from 10%. So A's error is the region layout it lays down while 70-100% is hidden, and
# its later steps never learned to work from its own early links. Here the first DRAWN windows of each batch are drawn by A
# itself (no grad, DR_STEPS chunks of the 512-step draw's random order) down to a hide rate in [DR_LO, DR_HI], then A learns
# the real links of the rest from that drawn context. The other windows train as before. DRAWN=0 is links_mdm6 exactly.
#   CUDA_VISIBLE_DEVICES= .venv/bin/python probes/palette/links_mdm7.py check
import os, sys
import torch
from torch import nn

sys.path[:0] = [".", "scratchpad", "probes/palette"]
import links_mdm6 as L6
import links_mdm3 as L3
from links_mdm3 import alinks, valid, ncol, OUTT, CNT, SELF

DRAWN, DR_STEPS = int(os.environ.get("DRAWN", "8")), int(os.environ.get("DR_STEPS", "16"))
DR_LO, DR_HI = float(os.environ.get("DR_LO", "0.6")), float(os.environ.get("DR_HI", "0.95"))
plain = L3.loss


@torch.no_grad()
def partial(net, m, pl, h, cnt, g):
    """A draws each window's links from all hidden down to hide rate h (b,), in its random order -> (links, known mask)"""
    v = valid(m)
    lk, kn, soft = torch.zeros(v.shape, device=m.device), torch.zeros(v.shape, device=m.device), None
    rank = torch.rand(v.shape, generator=g, device=m.device).masked_fill(~v, 2).flatten(1).argsort(1).argsort(1).view(v.shape)
    k = (v.flatten(1).sum(1) * (1 - h)).long()[:, None, None, None]  # links A commits
    ins = m != OUTT
    for st in range(DR_STEPS):
        sel = v & (rank >= k * st // DR_STEPS) & (rank < k * (st + 1) // DR_STEPS)
        at = (v & (kn == 0)).any(-1).nonzero() if SELF else sel.any(-1).nonzero()
        if not len(at):
            continue
        with torch.autocast(m.device.type, torch.bfloat16, enabled=m.device.type == "cuda"):
            lo = net(lk, kn, ins, pl, at, soft, cnt).float()
        if SELF:
            soft = torch.zeros_like(lk)
            soft[at[:, 0], at[:, 1], at[:, 2]] = lo.sigmoid() * (1 - kn[at[:, 0], at[:, 1], at[:, 2]])
        s = sel[at[:, 0], at[:, 1], at[:, 2]]
        b = (torch.rand(lo.shape, generator=g, device=m.device) < lo.sigmoid()).float()
        lk[at[:, 0], at[:, 1], at[:, 2]] = torch.where(s, b, lk[at[:, 0], at[:, 1], at[:, 2]])
        kn = kn + sel.float()
    return lk, kn, soft


def drawn_loss(net, m, pl, g=None, nmax=16384, cdrop=0.0):
    """the hidden links' real values, learned from A's own drawn context"""
    real, v = alinks(m), valid(m)
    cnt = ncol(m).masked_fill(torch.rand(len(m), device=m.device, generator=g) < cdrop, 0) if CNT else None
    h = DR_LO + (DR_HI - DR_LO) * torch.rand(len(m), device=m.device, generator=g)
    was = net.training
    net.eval()
    lk, kn, soft = partial(net, m, pl, h, cnt, g)
    net.train(was)
    at4 = (v & (kn == 0)).nonzero()
    if len(at4) > nmax:
        at4 = at4[torch.randperm(len(at4), device=m.device, generator=g)[:nmax]]
    with torch.autocast(m.device.type, torch.bfloat16, enabled=m.device.type == "cuda"):
        lo = net(lk, kn, m != OUTT, pl, at4[:, :3], soft if SELF else None, cnt).float()
    lo = lo.gather(1, at4[:, 3:])[:, 0]
    return nn.functional.binary_cross_entropy_with_logits(lo, real[at4[:, 0], at4[:, 1], at4[:, 2], at4[:, 3]])


def loss(net, m, pl, g=None, rate=None, nmax=16384, cdrop=0.0):
    """training (rate None): the first DRAWN windows from drawn context, the rest as before; evals (rate set) unchanged"""
    if rate is not None or not DRAWN or not torch.is_grad_enabled():
        return plain(net, m, pl, g, rate, nmax, cdrop)
    n = min(DRAWN, len(m))
    ld = drawn_loss(net, m[:n], pl[:n], g, nmax, cdrop)
    if n == len(m):
        return ld
    return (ld * n + plain(net, m[n:], pl[n:], g, None, nmax, cdrop) * (len(m) - n)) / len(m)


def check():
    from mdm import PK, G
    torch.manual_seed(0)
    net = L3.LinkNet()
    m = torch.randint(0, 8, (4, G, G)); m[1, 40:] = OUTT
    pl = torch.randint(0, PK, (4, 16, 16))
    l = loss(net, m, pl); l.backward()
    lk, kn, _ = partial(net.eval(), m, pl, torch.tensor([0.0, 0.5, 0.9, 1.0]), None, torch.Generator().manual_seed(0))
    v = valid(m)
    share = (kn.flatten(1).sum(1) / v.flatten(1).sum(1)).tolist()
    assert l.isfinite() and (kn[~v] == 0).all() and (lk[kn == 0] == 0).all()
    assert abs(share[0] - 1) < 0.01 and abs(share[1] - 0.5) < 0.01 and abs(share[2] - 0.1) < 0.01 and share[3] == 0, share
    print(f"check ok: loss {float(l):.3f}, known shares {[round(x, 3) for x in share]}")


L6.loss = loss  # links_mdm6.train's step looks loss up in its module at call time

if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else L6.train()
