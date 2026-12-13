"""pad.gen.edgecol.grpo: the group advantage, and that a recorded draw step re-runs as the draw's own forward."""
import copy

import torch

from pad.gen.edgecol import draw as D
from pad.gen.edgecol import grpo as GR
from pad.gen.edgecol import nets as N


def test_advantages_are_group_z_scores():
    a = GR.advantages(torch.tensor([1.0, 2.0, 3.0, 5.0, 5.0, 5.0]), 3)
    assert torch.allclose(a[:3], torch.tensor([-1.0, 0.0, 1.0])) and not a[3:].any()


def test_recorded_steps_rerun_the_draw():
    torch.manual_seed(0)
    net = N.LinkNet(N.Arch(d=48, depth=1, w=16, pk=16, nl=4, self_cond=True, cnt=True, det=False, cover=False,
                           regf=True)).eval()
    m = torch.randint(0, 3, (2, N.G, N.G))
    m[:, 40:] = N.OUTT
    pl = torch.randint(0, 16, (2, 16, 16))
    # temp near 0: each commit is its logit's sign, so the re-run's log p of the commits shows whether it is the same
    # forward (regfeat's random ids included, which a fresh RNG would redraw)
    rec = {"steps": {0, 3, 6}, "out": []}
    D.draw_a(net, m, pl, D.ADraw(steps=8, temp=1e-3, revise=0.3), seed=5, rec=rec)
    assert [e["st"] for e in rec["out"]] == [0, 3, 6]
    torch.manual_seed(123)  # another global RNG state: the recorded one must win
    for e in rec["out"]:
        lp, kl, n = GR.commit_terms(net, copy.deepcopy(net), e, m, pl, N.ncol(m))
        assert n == int(e["sel"].sum()) > 0 and abs(float(kl)) < 1e-6 and lp.requires_grad
        at = e["sel"].any(-1).nonzero()
        lo = None
        with torch.random.fork_rng():
            torch.set_rng_state(e["rng"])
            lo = net(e["lk"].float(), e["kn"].float(), m != N.OUTT, pl, at, e["soft"], N.ncol(m))
        w, y, x = at.unbind(1)
        sel, val = e["sel"][w, y, x], e["val"][w, y, x]
        assert ((lo > 0) == val)[sel & (lo.abs() > 0.01)].all()  # within ~10 temps of 0 the sample is a coin
        assert torch.allclose(lp.sum(), -torch.nn.functional.binary_cross_entropy_with_logits(
            lo, val.float(), reduction="none")[sel].sum(), atol=1e-4)


def test_an_update_raises_the_favoured_draws():
    torch.manual_seed(1)
    net = N.LinkNet(N.Arch(d=48, depth=1, w=16, pk=16, nl=4, self_cond=True, cnt=True, det=False, cover=False,
                           regf=True))
    ref = copy.deepcopy(net).requires_grad_(False)
    m = torch.randint(0, 3, (1, N.G, N.G)).repeat(4, 1, 1)
    pl = torch.randint(0, 16, (1, 16, 16)).repeat(4, 1, 1)
    rec = {"steps": {1, 5}, "out": []}
    D.draw_a(net, m, pl, D.ADraw(steps=8, revise=0.3), seed=2, rec=rec)
    adv = GR.advantages(torch.tensor([1.0, 0.0, 3.0, 2.0]), 2)  # draws 0 and 2 are their groups' better ones
    opt = torch.optim.SGD(net.parameters(), 1e-2)

    def gap():
        lp = sum(GR.commit_terms(net, ref, e, m, pl, N.ncol(m))[0] for e in rec["out"])
        return (adv * lp).sum()
    g0 = gap()
    (-g0).backward()
    opt.step()
    assert float(gap()) > float(g0)


def test_guards_break_on_the_other_critics():
    from pad.gen.edgecol import eval as E
    ref = {"link_share": 0.72, "pixel_auc": 0.70, "stroke_auc": 0.65, "struct_auc": 0.66, "regions": 140.0}
    assert E.broken(dict(ref, pixel_auc=0.72, link_share=0.735, regions=136.0), ref) == []
    assert E.broken(dict(ref, pixel_auc=0.74, link_share=0.75, regions=120.0), ref) == ["pixel_auc", "link_share",
                                                                                         "regions"]
