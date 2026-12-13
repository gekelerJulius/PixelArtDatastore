"""pad.gen.one on random weights: the loss trains, the draw paints only the window's used slots, inside only."""
import numpy as np
import torch

from pad.gen import one as O


def _batch(b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = torch.randint(0, 5, (b, O.G, O.G), generator=g)
    m[:, 40:] = O.NS  # the bottom outside the window
    pv = torch.rand(b, O.NS, 3, generator=g)
    pl = torch.randint(0, 16, (b, 16, 16), generator=g)
    return m, pv, pl, torch.rand(b, O.CAP, generator=g), torch.rand(b, 4, generator=g)


def _net():
    torch.manual_seed(0)
    return O.OneNet(O.Arch(d=32, depth=1, heads=2, w=8, pk=16))


def test_loss_backward_and_plan_target():
    net, (m, pv, pl, cap, geo) = _net(), _batch()
    known = O.hide(m, np.random.default_rng(0), 3.0)
    assert not known[m == O.NS].any()
    dropped = torch.full_like(pl, 17)
    lo, (ce, bce, pce) = O.loss(net, m, pv, dropped, cap, geo, known, pl_true=pl)
    lo.backward()
    assert torch.isfinite(lo) and pce > 0 and net.planh.weight.grad.abs().sum() > 0
    assert torch.allclose(ce, O.loss(net, m, pv, dropped, cap, geo, known, per=True).mean())


def test_draw_paints_used_slots_inside_only():
    net, (m, pv, pl, cap, geo) = _net(), _batch()
    from pad.gen.edgecol import nets as N
    used, ins = N.used(m), m != O.NS
    for spec in (O.Draw(steps=4), O.Draw(steps=4, cfg=2.0, pcfg=1.5, revise=0.2, temp=0.8)):
        x = O.draw(net.eval(), pv, used, pl, ins, cap, geo, spec)
        assert (x[~ins] == O.NS).all() and (x[ins] < O.NS).all()
        assert all(used[j, x[j][ins[j]]].all() for j in range(len(x)))
