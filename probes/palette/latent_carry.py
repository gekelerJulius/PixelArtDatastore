# Latent carry for A (owner-approved 2026-11-22; latent self-conditioning, Recurrent Interface Networks, Jabri, Fleet,
# Chen 2023). soft2 showed A's soft map gains as memory (clearing it every 4 / 16 / 64 steps reads DINO FD 13.97 / 8.97 /
# 7.45 against 7.22). The map holds four marginals a pixel; this also carries A's transformer tokens from one pass to the
# next, so the next pass sees which links go together and where a boundary is planned.
#   .venv/bin/python probes/palette/latent_carry.py <script.py> [args]   runs the script with every A built by
# links_reg.make_net (or LinkNet) carrying its tokens.
# The carry rides with the soft map: a pass that gets a soft map (training's second self-conditioning pass, every draw
# step after the first) also gets the previous pass's final tokens, through a zero-initialised LayerNorm + Linear added
# to block 0's input. A pass without a soft map uses none. So training is the RIN recipe on the existing SELF loss, the
# draws carry tokens exactly as they carry the map, and a fork from a trained A begins identical to it (strict=False
# fork: INIT_FULL). Checkpoints gain the keys blocks.0.cn.* and blocks.0.cl.*; plain loaders refuse them, loudly.
import os
import runpy
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import links_mdm3 as L3  # noqa: E402
import links_reg as LR  # noqa: E402
from mdm import Block, D  # noqa: E402


class CarryIn(Block):
    """block 0: adds the previous pass's tokens when this pass is a carried one"""

    def forward(s, z):
        if s.use:
            if s.prev is None or s.prev.shape != z.shape:
                raise RuntimeError("latent carry: a soft map without the pass that made it")
            z = z + s.cl(s.cn(s.prev))
        return super().forward(z)


class CarryOut(Block):
    """the last block: keeps its output tokens for the next pass"""

    def forward(s, z):
        z = super().forward(z)
        s.last = z.detach()
        return z


def _forward(s, lk, kn, ins, pl, at, soft=None, cnt=None):
    s.blocks[0].use = soft is not None
    out = super(type(s), s).forward(lk, kn, ins, pl, at, soft, cnt)
    s.blocks[0].prev = s.blocks[-1].last
    return out


def carry(net):
    b0, bl = net.blocks[0], net.blocks[-1]
    b0.__class__, bl.__class__ = CarryIn, CarryOut
    b0.cn, b0.cl, b0.use, b0.prev = nn.LayerNorm(D), nn.Linear(D, D), False, None
    nn.init.zeros_(b0.cl.weight), nn.init.zeros_(b0.cl.bias)
    net.__class__ = type("Carry" + type(net).__name__, (type(net),), {"forward": _forward})
    return net


_make = LR.make_net
LR.make_net = lambda: carry(_make())


def _check():
    """at init a carried A equals the plain one; with a non-zero carry the second pass changes and the first does not"""
    from mdm import PK
    torch.manual_seed(0)
    plain = _make().eval()
    net = LR.make_net().eval()
    missing, unexpected = net.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and missing and all(".cn." in k or ".cl." in k for k in missing), (missing, unexpected)
    b, NL = 2, L3.NL
    kn = (torch.rand(b, 64, 64, NL) < 0.5).float()
    lk = (torch.rand(b, 64, 64, NL) < 0.7).float() * kn
    ins = torch.ones(b, 64, 64, dtype=torch.bool)
    pl = torch.randint(0, PK, (b, 16, 16))
    cnt = torch.randint(1, 65, (b,)) if L3.CNT else None
    def f(m, sf=None):  # links_reg's region ids are random per forward: seed each
        torch.manual_seed(1)
        return m(lk, kn, ins, pl, None, sf, cnt)

    with torch.no_grad():
        soft = f(plain).sigmoid() * (1 - kn)
        assert torch.equal(f(net).sigmoid() * (1 - kn), soft)
        assert torch.equal(f(net, soft), f(plain, soft))
        nn.init.normal_(net.blocks[0].cl.weight, std=0.1)
        assert torch.equal(f(net), f(plain))
        assert not torch.equal(f(net, soft), f(plain, soft))
    import copy
    ema = copy.deepcopy(net)  # AveragedModel deep-copies: the copy must keep its own state
    with torch.no_grad():
        ema(lk, kn, ins, pl, None, cnt=cnt)
    assert ema.blocks[0].prev is not net.blocks[0].prev
    print("latent carry ok")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        _check()
        sys.exit()
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
