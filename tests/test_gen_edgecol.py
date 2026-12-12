"""pad/gen/edgecol against the old scratchpad / probes code it replaces, bit for bit on the CPU
(tests/data/edgecol_golden.pt, from probes/palette/edgecol_golden.py)."""
import dataclasses
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch

from pad.gen.edgecol import draw as D
from pad.gen.edgecol import nets as N
from pad.gen import tokens

GOLD = torch.load(Path(__file__).parent / "data" / "edgecol_golden.pt", weights_only=False)
ARCH = N.Arch(d=48, depth=1, w=96, pk=16, nl=4, self_cond=True, cnt=True, det=False, regf=True, cover=False)


@pytest.fixture(autouse=True)
def one_thread():
    """the goldens were made on one thread, and a reduction's sum order follows the thread count; test_dupes leaves
    faiss's omp_set_num_threads(4) behind, which torch shares"""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def weights(net):  # probes/palette/edgecol_golden.weights
    with torch.no_grad():
        for n, p in net.state_dict().items():
            if p.is_floating_point():
                g = torch.Generator().manual_seed(zlib.crc32(n.encode()))
                p.copy_(torch.randn(p.shape, generator=g) * (0.3 / max(1, p[0].numel()) ** 0.5 if p.dim() > 1 else 0.1))
    return net


def eq(a, b):
    assert torch.equal(torch.as_tensor(a).float(), torch.as_tensor(b).float())


@pytest.fixture(scope="module")
def A():
    return weights(N.LinkNet(ARCH)).eval()


def test_links_and_features():
    m = GOLD["m"]
    eq(N.alinks(m, 4), GOLD["alinks"]); eq(N.links4(m), GOLD["alinks"])
    eq(N.valid(m, 4), GOLD["valid"]); eq(N.ncol(m), GOLD["ncol"])
    assert N.stats(N.alinks(m, 4), N.valid(m, 4)) == GOLD["stats"]
    eq(N.labels(N.alinks(m, 4) > 0.5, m != N.OUTT), GOLD["labels"])
    torch.manual_seed(4)
    eq(N.regfeat(N.alinks(m, 4), GOLD["kn"].float(), m != N.OUTT, N.valid(m, 4)), GOLD["regfeat"])


def test_schedules():
    for k, want in GOLD["sched"].items():
        nm, n = k.split("|")
        assert np.array_equal(D.schedule(int(n), 24, nm), want), k


@pytest.mark.parametrize("i,rate,cdrop", [(0, None, 0.15), (1, 0.5, 0.0), (2, 0.9, 1.0)])
def test_a_loss_and_grads(i, rate, cdrop):
    net = weights(N.LinkNet(ARCH)).train()
    torch.manual_seed(10 + i)
    loss = N.a_loss(net, GOLD["m"], GOLD["pl"], torch.Generator().manual_seed(20 + i), rate, cdrop=cdrop, rp=3.0)
    loss.backward()
    l0, gs, go = GOLD[f"a_loss{i}"]
    eq(loss.detach(), l0); eq(net.stem.weight.grad, gs); eq(net.out[3].weight.grad, go)


def test_a_draws(A):
    keys = [k for k in GOLD if k.startswith("draw_a|")]
    assert len(keys) == 11
    for k in keys:
        _, keep, sched, x = k.split("|")
        d = D.ADraw(steps=12, sched=sched, temp=0.9, bias=0.2, keep=float(keep), map=tuple(x.split("+")) if x else ())
        torch.manual_seed(7)
        eq(D.draw_a(A, GOLD["m"], GOLD["pl"], d, seed=3), GOLD[k])


def test_calibrated_draws(A, tmp_path):
    cal = tmp_path / "cal.npz"
    np.savez(cal, **GOLD["cal"])
    for arm, d in (("none", D.ADraw(steps=12)), ("sample", D.ADraw(steps=12, cal=str(cal))),
                   ("both", D.ADraw(steps=12, cal=str(cal), cal_map=True))):
        torch.manual_seed(7)
        eq(D.draw_a(A, GOLD["m"], GOLD["pl"], d, seed=3), GOLD[f"draw_cal|{arm}"])


def test_pal_fork_identical():
    import dataclasses
    m, pl, pv = GOLD["m"], GOLD["pl"], GOLD["pv"]
    A = weights(N.LinkNet(ARCH)).eval()
    P = N.LinkNet(dataclasses.replace(ARCH, pal=True)).eval()
    sd = {**P.state_dict(), **A.state_dict()}
    P.load_state_dict(sd)
    for k in ("palo.weight", "palo.bias"):
        torch.nn.init.zeros_(P.get_parameter(k))
    assert N.Arch.of(P.state_dict()).pal and not N.Arch.of(A.state_dict()).pal
    lk, v = N.alinks(m, 4), N.valid(m, 4)
    x = (lk, v.float(), m != N.OUTT, pl, None, None, N.ncol(m))
    torch.manual_seed(0)
    a = A(*x)
    torch.manual_seed(0)
    assert torch.allclose(a, P(*x, pal=N.pal_in(pv, m)))
    assert torch.isfinite(N.a_loss(P, m, pl, torch.Generator().manual_seed(1), 0.5, pv=pv))


def test_guide_fork_identical():
    """arch.guide's conv starts at zero (the fork is hold1's function), and a guide with no blur, shift or noise is the
    window's own colours"""
    import dataclasses
    m, pl, pv = GOLD["m"], GOLD["pl"], GOLD["pv"]
    A = weights(N.LinkNet(ARCH)).eval()
    P = N.LinkNet(dataclasses.replace(ARCH, guide=True)).eval()
    P.load_state_dict({**P.state_dict(), **A.state_dict()})
    assert N.Arch.of(P.state_dict()).guide and not N.Arch.of(A.state_dict()).guide
    gd = N.guide_in(m, pv, (1.0, 1.0), 0.5, 0.03, torch.Generator().manual_seed(0))
    assert gd.shape == (len(m), 4, N.G, N.G) and torch.isfinite(gd).all()
    lk, v = N.alinks(m, 4), N.valid(m, 4)
    x = (lk, v.float(), m != N.OUTT, pl, None, None, N.ncol(m))
    torch.manual_seed(0)
    a = A(*x)
    torch.manual_seed(0)
    assert torch.allclose(a, P(*x, guide=gd))
    ins = m != N.OUTT
    c = pv.gather(1, m.clamp(max=pv.shape[1] - 1).flatten(1)[..., None].expand(-1, -1, 3)).view(*m.shape, 3)
    sharp = N.guide_in(m, pv, (1e-3, 1e-3), 0.0, 0.0)
    assert torch.allclose(sharp[:, :3].permute(0, 2, 3, 1)[ins], c[ins], atol=1e-4)
    assert torch.isfinite(N.a_loss(P, m, pl, torch.Generator().manual_seed(1), 0.5, pv=pv))


def test_fcol_fork_and_fragments():
    """arch.fcol starts at zero (a fork is hold1's function); frag_real shows each real fragment's one colour; the draw
    reads the oracle's and B's provisional colours"""
    import dataclasses
    m, pl, pv = GOLD["m"], GOLD["pl"], GOLD["pv"]
    A = weights(N.LinkNet(ARCH)).eval()
    P = N.LinkNet(dataclasses.replace(ARCH, fcol=True)).eval()
    P.load_state_dict({**P.state_dict(), **A.state_dict()})
    assert N.Arch.of(P.state_dict()).fcol and not N.Arch.of(A.state_dict()).fcol
    lk, v, ins = N.alinks(m, 4), N.valid(m, 4), m != N.OUTT
    kn = (v & (torch.rand(v.shape, generator=torch.Generator().manual_seed(2)) < 0.7)).float()
    cm = N.frag_real(m, kn, 4, 0.0, 1.0)
    shown = cm != N.OUTT
    assert shown.any() and torch.equal(cm[shown], m[shown])  # no swaps: the real colour where shown
    lab, sh2 = N.frags(lk, kn, ins, 4)
    assert torch.equal(shown, sh2) and not N.frag_real(m, kn, 4, 0.0, 0.0).ne(N.OUTT).any()
    fc = N.frag_in(cm, pv)
    x = (lk, v.float(), ins, pl, None, None, N.ncol(m))
    torch.manual_seed(0)
    a = A(*x)
    torch.manual_seed(0)
    assert torch.allclose(a, P(*x, fcol=fc))
    assert torch.isfinite(N.a_loss(P, m, pl, torch.Generator().manual_seed(1), 0.5, pv=pv))
    B = weights(N.RegionB(ARCH)).eval()
    for mode in ("real", "b", "off"):
        d = D.ADraw(steps=8, fcol=mode, fcol_every=2)
        got = D.draw_a(P, m, pl, d, seed=3, pv=pv, bnet=B, allow=N.colstats(m))
        assert got.shape == lk.shape and torch.equal(got * ~v, torch.zeros_like(got))


def test_anchor():
    m, pl = GOLD["m"], GOLD["pl"]
    A = weights(N.LinkNet(ARCH)).train()
    g = lambda: torch.Generator().manual_seed(3)
    N.a_loss(A, m, pl, g(), 0.5, ref=A).backward()  # anchored to itself: the plain term pulls nowhere
    assert max(float(p.grad.abs().max()) for p in A.parameters() if p.grad is not None) < 1e-3
    assert torch.isfinite(N.a_loss(A, m, pl, g(), 0.5, malis=0.3, ref=A))


def test_share_fork_identical():
    import dataclasses
    m, pv, pl = GOLD["m"], GOLD["pv"], GOLD["pl"]
    B = weights(N.RegionB(ARCH)).eval()
    S = N.RegionB(dataclasses.replace(ARCH, share=True)).eval()
    S.load_state_dict(B.state_dict())  # the new cand2 columns start at zero
    assert N.Arch.of(S.state_dict()).share and not N.Arch.of(B.state_dict()).share
    assert torch.allclose(N.shares(m).sum(1), torch.ones(len(m))) and torch.equal(N.shares(m) > 0, N.used(m))
    for net in (B, S):
        got = D.draw_b(net, pv, m != N.OUTT, N.shares(m), pl, GOLD["b_lk"], D.BDraw(steps=5), seed=4)
        assert torch.equal(got, D.draw_b(B, pv, m != N.OUTT, N.used(m), pl, GOLD["b_lk"], D.BDraw(steps=5), seed=4))
    assert torch.isfinite(N.b_loss(S, m, pv, pl, torch.Generator().manual_seed(30)))


def test_regn_fork_identical():
    import dataclasses
    m, pv, pl = GOLD["m"], GOLD["pv"], GOLD["pl"]
    B = weights(N.RegionB(ARCH)).eval()
    S = N.RegionB(dataclasses.replace(ARCH, share=True, regn=True)).eval()
    S.load_state_dict(B.state_dict())
    f = N.Arch.of(S.state_dict())
    assert f.share and f.regn and not f.cover and not N.Arch.of(B.state_dict()).regn
    c = N.colstats(m)
    assert torch.equal(c[..., 0], N.shares(m)) and torch.equal(c[..., 1] > 0, N.used(m))
    for net in (B, S):
        got = D.draw_b(net, pv, m != N.OUTT, c, pl, GOLD["b_lk"], D.BDraw(steps=5), seed=4)
        assert torch.equal(got, D.draw_b(B, pv, m != N.OUTT, N.used(m), pl, GOLD["b_lk"], D.BDraw(steps=5), seed=4))
    assert torch.isfinite(N.b_loss(S, m, pv, pl, torch.Generator().manual_seed(30)))


def test_draw_b_tail_options():
    m, pv, pl = GOLD["m"], GOLD["pv"], GOLD["pl"]
    B, ins, c = weights(N.RegionB(ARCH)).eval(), m != N.OUTT, N.colstats(m)
    draw = lambda **k: (torch.manual_seed(0), D.draw_b(B, pv, ins, c, pl, GOLD["b_lk"], D.BDraw(steps=5, **k), seed=4))[1]
    for k in ({"minp": 0.5}, {"share": 2.0}, {"revise": 0.3}, {"revise": 0.3, "temp": 0.3, "minp": 0.2}):
        got = draw(**k)
        assert torch.equal(got == N.OUTT, ~ins) and (N.used(got) <= N.used(m)).all()  # only allowed colours


def test_turns_and_corner():
    m = torch.zeros(1, 16, 16, dtype=torch.long)
    m[0, 5, 5] = 1  # a lone pixel: four turn corners, six links across each axis around it
    t = N.turns(N.alinks(m, 4), N.valid(m, 4))
    assert int(t[..., 0].sum()) == 6 and int(t[..., 1].sum()) == 6 and not t[..., 2:].any()
    m[0, 5, 6] = 1  # a 1x2 bar: still four turns, one more link across
    assert int(N.turns(N.alinks(m, 4), N.valid(m, 4)).sum()) == 14
    m, pl = GOLD["m"], GOLD["pl"]
    A = weights(N.LinkNet(ARCH)).eval()
    base = N.a_loss(A, m, pl, torch.Generator().manual_seed(1), 0.5)
    got = N.a_loss(A, m, pl, torch.Generator().manual_seed(1), 0.5, corner=1.0)
    assert torch.isfinite(got) and got > base
    bal = N.a_loss(A, m, pl, torch.Generator().manual_seed(1), 0.5, corner=1.0, corner_bal=True)
    assert torch.isfinite(bal) and bal > base and bal != got


def test_rand_err_is_sklearns():
    from sklearn.metrics import rand_score
    from pad.gen.edgecol.pool import rand_err
    g = torch.Generator().manual_seed(0)
    ld, lr = torch.randint(0, 5, (3, 8, 8), generator=g), torch.randint(0, 4, (3, 8, 8), generator=g)
    ins = torch.rand(3, 8, 8, generator=g) > 0.2
    want = [1 - rand_score(lr[i][ins[i]].numpy(), ld[i][ins[i]].numpy()) for i in range(3)]
    assert torch.allclose(rand_err(ld, lr, ins), torch.tensor(want, dtype=torch.float32), atol=1e-6)


def test_jitter():
    m = GOLD["m"]
    for a in (N.shares(m), N.colstats(m)):
        j = N.jitter(a, 1.0, torch.Generator().manual_seed(0))
        s, t = (a[..., 0], j[..., 0]) if a.dim() == 3 else (a, j)
        assert torch.equal(s > 0, t > 0) and torch.allclose(t.sum(1), s.sum(1)) and not torch.equal(s, t)
        if a.dim() == 3:
            assert torch.equal(a[..., 1], j[..., 1])


def test_b_loss_drawn():
    import dataclasses
    m, pv, pl = GOLD["m"], GOLD["pv"], GOLD["pl"]
    ins = m != N.OUTT
    R = N.regions(N.links4(m), ins)
    assert torch.equal(N.majority(R["gl"], m, ins, len(R["size"]))[R["gl"]][ins], m[ins])  # real links: the colour
    lk = ins[..., None].float().expand(*ins.shape, 4).clone()  # every link joined: the regions span colours
    gl = N.regions(lk, ins)["gl"]
    t = N.majority(gl, m, ins, len(R["size"]))
    for i in torch.unique(gl[ins])[:20]:
        assert int(t[i]) == int(torch.bincount(m[gl == i]).argmax())
    S = weights(N.RegionB(dataclasses.replace(ARCH, share=True))).eval()
    for x in (N.links4(m), lk):
        assert torch.isfinite(N.b_loss(S, m, pv, pl, torch.Generator().manual_seed(30), lk=x))


def test_b_loss_own():
    import dataclasses
    m, pv, pl = GOLD["m"], GOLD["pv"], GOLD["pl"]
    S = weights(N.RegionB(dataclasses.replace(ARCH, share=True))).eval()
    base = N.b_loss(S, m, pv, pl, torch.Generator().manual_seed(30))
    assert torch.equal(base, N.b_loss(S, m, pv, pl, torch.Generator().manual_seed(30), own=0.0))
    got = N.b_loss(S, m, pv, pl, torch.Generator().manual_seed(30), own=1.0)
    assert torch.isfinite(got) and got != base
    assert N.b_loss(S, m, pv, pl, torch.Generator().manual_seed(30), own=1.0, per=True).shape == (len(m),)


def test_extra_cuts():
    lk = N.links4(GOLD["m"])
    assert torch.equal(N.extra_cuts(lk, 0.0), lk)
    cut = N.extra_cuts(lk, 1.0, torch.Generator().manual_seed(0))
    assert (cut <= lk).all() and cut.sum() < lk.sum()
    B = weights(N.RegionB(ARCH)).train()
    lb = N.b_loss(B, GOLD["m"], GOLD["pv"], GOLD["pl"], torch.Generator().manual_seed(30), cut=0.5)
    assert torch.isfinite(lb)


def test_region_b():
    m, pv, pl = GOLD["m"], GOLD["pv"], GOLD["pl"]
    B = weights(N.RegionB(ARCH)).train()
    torch.manual_seed(9)
    lb = N.b_loss(B, m, pv, pl, torch.Generator().manual_seed(30), rp=3.0)
    lb.backward()
    l0, gs, gc = GOLD["b_loss"]
    eq(lb.detach(), l0); eq(B.stem.weight.grad, gs); eq(B.cand2[0].weight.grad, gc)
    B.eval()
    for border in ("rand", "size"):
        got = D.draw_b(B, pv, m != N.OUTT, N.used(m), pl, GOLD["b_lk"], D.BDraw(steps=5, temp=0.8, border=border == "size"), seed=4)
        eq(got, GOLD[f"draw_b|{border}"])
    assert np.array_equal(tokens.fill(GOLD["draw_b|rand"][0].numpy().astype(np.uint8) % 64, GOLD["donor"]), GOLD["fill"])


def test_widen_keeps_the_function():
    import dataclasses
    a = weights(N.LinkNet(ARCH)).double().eval()
    w = N.LinkNet(dataclasses.replace(ARCH, d=2 * ARCH.d)).double().eval()
    w.load_state_dict(N.widen(a.state_dict()))
    m, g = GOLD["m"], torch.Generator().manual_seed(1)
    lk = N.alinks(m, 4).double()
    x = (lk, (torch.rand(lk.shape, generator=g) < 0.5).double(), m != N.OUTT, GOLD["pl"], None,
         torch.rand(lk.shape, generator=g).double(), torch.randint(1, 65, (len(m),), generator=g))
    with torch.no_grad():
        torch.manual_seed(0); ya = a(*x)  # regfeat draws from the global generator
        torch.manual_seed(0); yw = w(*x)
    assert (ya - yw).abs().max() < 1e-9
    assert not torch.equal(w.blocks[0].qkv.weight[:, :ARCH.d], w.blocks[0].qkv.weight[:, ARCH.d:])  # copies split apart


def test_grad_ckpt_same_grads():
    out = []
    for ck in (False, True):
        net = weights(N.LinkNet(ARCH)).train()
        net.grad_ckpt = ck
        torch.manual_seed(10)
        N.a_loss(net, GOLD["m"], GOLD["pl"], torch.Generator().manual_seed(20), 0.5, rp=3.0).backward()
        out.append(net.stem.weight.grad)
    assert torch.allclose(*out, atol=1e-6)


def test_revision_loss_and_draw():
    """flip trains on flipped known links too (the goldens pin flip 0 and revise 0); revise rewrites committed links"""
    torch.manual_seed(0)
    net = N.LinkNet(ARCH).eval()
    g = lambda: torch.Generator().manual_seed(5)
    assert torch.isfinite(N.a_loss(net, GOLD["m"], GOLD["pl"], g(), 0.5, flip=0.3))
    assert torch.isfinite(N.a_loss(net, GOLD["m"], GOLD["pl"], g(), 0.5, map_noise=0.5))  # todo/207's sampled map
    l0, ls = (N.a_loss(net, GOLD["m"], GOLD["pl"], g(), 0.5, flip=0.5, self_flip=w) for w in (1e-9, 1.0))
    assert torch.isfinite(ls) and ls > l0  # the re-drawn links are scored on top of the hidden ones
    ls.backward()
    assert net.stem.weight.grad.abs().sum() > 0
    net.zero_grad()
    with torch.no_grad():
        net.out[-1].bias.fill_(30.0)  # A is sure every link exists, but the bias commits 0s: only revision turns them to 1
        lk0, lk = (D.draw_a(net, GOLD["m"], GOLD["pl"], D.ADraw(steps=12, bias=-60.0, revise=r), seed=3) for r in (0.0, 0.5))
    assert lk0.sum() == 0 and lk.sum() > 0 and (lk <= N.valid(GOLD["m"], 4).float()).all()
    with torch.no_grad():  # the thresholds split: a cut-only revision never joins, and it cuts what A doubts
        lj = D.draw_a(net, GOLD["m"], GOLD["pl"], D.ADraw(steps=12, bias=-60.0, revise_cut=0.5), seed=3)
        net.out[-1].bias.fill_(-30.0)
        on = lambda r, c: D.draw_a(net, GOLD["m"], GOLD["pl"], D.ADraw(steps=12, bias=60.0, revise=r, revise_cut=c), seed=3)
        l1, lc = on(0.0, -1.0), on(0.0, 0.5)
    assert lj.sum() == 0 and lc.sum() < l1.sum()
    with torch.no_grad():  # todo/207: revision on the remembered belief, and a map fed through kept noise
        net.out[-1].bias.fill_(30.0)
        lb = D.draw_a(net, GOLD["m"], GOLD["pl"], D.ADraw(steps=12, bias=-60.0, revise=0.5, belief=0.5), seed=3)
        net.out[-1].bias.fill_(0.0)
        ln, lp, lj, lc = (D.draw_a(net, GOLD["m"], GOLD["pl"], D.ADraw(steps=12, map=m), seed=3)
                          for m in (("noise:0.5",), (), ("jit:1",), ("jit:1:8",)))
    assert lb.sum() > 0 and (ln <= N.valid(GOLD["m"], 4).float()).all() and not torch.equal(ln, lp)
    assert all((x <= N.valid(GOLD["m"], 4).float()).all() and not torch.equal(x, lp) for x in (lj, lc))


def test_detail_token():
    """a fork that adds the detail token draws as before (zero start), and A's loss trains it"""
    import dataclasses
    d = N.detail(GOLD["m"])
    assert d.min() >= 1 and d.max() <= N.NDET
    old = weights(N.LinkNet(ARCH)).eval()
    new = N.LinkNet(dataclasses.replace(ARCH, det=True)).eval()
    new.load_state_dict({**new.state_dict(), **old.state_dict()})
    assert N.Arch.of(new.state_dict()).det and not N.Arch.of(old.state_dict()).det
    m, pl = GOLD["m"], GOLD["pl"]
    lk, v = N.alinks(m, 4), N.valid(m, 4)
    with torch.no_grad():  # the forward draws (regfeat), so each call from one seed
        y0 = torch.manual_seed(0) and old(lk, v.float(), m != N.OUTT, pl, None, cnt=N.ncol(m))
        eq(y0, torch.manual_seed(0) and new(lk, v.float(), m != N.OUTT, pl, None, cnt=N.ncol(m), det=d))
    new.train()
    N.a_loss(new, m, pl, torch.Generator().manual_seed(0), 0.5).backward()
    assert new.det.weight.grad.abs().sum() > 0



def test_prior_feature_input():
    """a fork that adds the scene prior's cell states draws as before (zero start), and A's loss trains them"""
    import dataclasses
    old = weights(N.LinkNet(ARCH)).eval()
    new = N.LinkNet(dataclasses.replace(ARCH, pf=8)).eval()
    new.load_state_dict({**new.state_dict(), **old.state_dict()})
    assert N.Arch.of(new.state_dict()).pf == 8 and not N.Arch.of(old.state_dict()).pf
    m, pl = GOLD["m"], GOLD["pl"]
    pf = torch.randn(len(m), 16, 16, 8)
    d = D.ADraw(steps=6)
    eq(torch.manual_seed(7) and D.draw_a(old, m, pl, d, seed=3), torch.manual_seed(7) and D.draw_a(new, m, pl, d, seed=3, pf=pf))
    new.train()
    N.a_loss(new, m, pl, torch.Generator().manual_seed(0), 0.5, pf=pf).backward()
    assert new.pf.weight.grad.abs().sum() > 0


def test_area_revision():
    """area revision hides whole patches of doubted committed links and every hidden link is committed again"""
    m, pl = GOLD["m"], GOLD["pl"]
    net = weights(N.LinkNet(ARCH)).eval()
    d = D.ADraw(steps=16, revise=0.3, area=0.5, area_doubt=1.0, area_k=1, area_steps=4)  # doubt all: hide everything
    lk = D.draw_a(net, m, pl, d, seed=3)
    assert lk.shape == N.alinks(m, ARCH.nl).shape and ((lk == 0) | (lk == 1)).all()
    assert not torch.equal(lk, D.draw_a(net, m, pl, D.ADraw(steps=16, revise=0.3), seed=3))


def test_per_window_losses(A):
    """DDO's per-window losses (train.py `ddo`): one window's equals the scalar loss on the same mask, and a batch's
    has one entry a window"""
    m, pv, pl = GOLD["m"], GOLD["pv"], GOLD["pl"]

    def g():  # region features' ids come from the global RNG, so DDO seeds it as well
        torch.manual_seed(5)
        return torch.Generator().manual_seed(5)
    B = weights(N.RegionB(ARCH)).eval()
    for f in (lambda x, **k: N.a_loss(A, m[x], pl[x], g(), 0.5, **k), lambda x, **k: N.b_loss(B, m[x], pv[x], pl[x], g(), 0.5, **k)):
        assert torch.allclose(f(slice(0, 1), per=True)[0], f(slice(0, 1)))
        assert f(slice(None), per=True).shape == (len(m),)
    # train.ddo_rate's hold: the same per-window BCE, plus each window's mean join probability per link kind
    bce, p = N.a_loss(A, m, pl, g(), 0.5, per=True, per_rate=True)
    assert torch.allclose(bce, N.a_loss(A, m, pl, g(), 0.5, per=True))
    assert p.shape == (len(m), A.arch.nl) and ((p >= 0) & (p <= 1)).all()


def test_malis_counts_pairs():
    from pad.gen.edgecol import malis
    malis.demo()  # a leak between two 4-pixel regions decides their 16 pairs


def test_malis_rate():
    """malis_rate scales each window's MALIS by its hidden share over the batch mean: at one shared rate, ~no change"""
    torch.manual_seed(0)
    net = N.LinkNet(ARCH).eval()
    a, b = (N.a_loss(net, GOLD["m"], GOLD["pl"], torch.Generator().manual_seed(5), 0.5, malis=0.3, malis_rate=x)
            for x in (False, True))
    assert torch.isfinite(b) and torch.allclose(a, b, rtol=0.02), (a, b)


def test_lsds_shapes():
    import torch
    from pad.gen.edgecol import nets as N
    m = torch.zeros(1, 64, 64, dtype=torch.long)
    m[0, :, 32:] = 1  # two halves
    m[0, 10, 10] = 2  # a lone pixel
    t = N.lsds(N.alinks(m, 4), N.valid(m, 4), m != N.OUTT)[0]
    assert abs(t[20, 16, 0] - 1) < 1e-5 and t[20, 16, 1:3].abs().max() < 1e-5  # inside a half: all of the window
    assert t[20, 31, 2] < -0.3 and 0.4 < t[20, 31, 0] < 0.7  # at the cut: half the window, its mass to the left
    assert t[10, 10, 1:].abs().max() < 1e-6 and t[10, 10, 0] < 0.05  # the lone pixel: itself only


def test_draw_a_repeats():
    import torch
    from pad.gen import config
    from pad.gen.edgecol import nets as N, draw as D, eval as E
    from pad.gen.edgecol.train import Train
    net = N.LinkNet(config.load("pad/gen/recipes/edgecol_a.toml", Train, []).arch).eval()
    m, pl = torch.randint(0, 6, (2, 64, 64)), torch.randint(0, 1024, (2, 16, 16))
    sp = type(E.Spec().a)(**{**E.Spec().a.__dict__, "steps": 4})
    with torch.no_grad():
        a = D.draw_a(net, m, pl, sp, seed=5)
        torch.randn(100)  # the global RNG moved: region ids must not follow it
        assert torch.equal(a, D.draw_a(net, m, pl, sp, seed=5))


def test_known_links_stay_real(A):
    """the hole test's preset: links outside the hole are the real ones and revision leaves them, the hole is drawn"""
    m = GOLD["m"]
    v, real = N.valid(m, 4), N.alinks(m, 4)
    known = v.clone()
    known[:, 2:6, 2:6] = False
    d = D.ADraw(steps=12, revise=0.3)
    lk = D.draw_a(A, m, GOLD["pl"], d, seed=3, known=known)
    eq(lk[known], real[known])
    assert not torch.equal(lk[v & ~known], real[v & ~known])  # the hole was redrawn, not copied
    eq(D.draw_a(A, m, GOLD["pl"], d, seed=3, known=v), real * v)  # nothing hidden: the real links


def test_init_gives_the_known_links(A):
    """critic_revise's redraw: the known links take init's values (A's own draw), not the real ones"""
    m = GOLD["m"]
    v = N.valid(m, 4)
    own = (torch.rand(v.shape, generator=torch.Generator().manual_seed(0)) < 0.5).float() * v
    known = v.clone()
    known[:, 2:6, 2:6] = False
    lk = D.draw_a(A, m, GOLD["pl"], D.ADraw(steps=12, revise=0.3), seed=3, known=known, init=own)
    eq(lk[known], own[known])


def test_branch_keeps_the_prefix(A):
    """map_anatomy's branch: the commits before the branch step are the base draw's, and later ones differ"""
    m = GOLD["m"]
    d = D.ADraw(steps=12)
    rec = {"steps": {6}, "out": []}
    base = D.draw_a(A, m, GOLD["pl"], d, seed=3, rec=rec)
    kn = rec["out"][0]["kn"]
    for reset in (False, True):
        lk = D.draw_a(A, m, GOLD["pl"], dataclasses.replace(d, branch=(6, 99, reset)), seed=3)
        eq(lk[kn], base[kn])
        assert not torch.equal(lk[~kn], base[~kn])


def test_seed_fork_and_draw():
    """arch.zdim's token starts at zero (the fork is hold1's function); the encoder reads the real window, and its seed
    reaches the links once the token has weights; every draw mode runs and prior seeds change the draw"""
    m, pl = GOLD["m"], GOLD["pl"]
    A = weights(N.LinkNet(ARCH)).eval()
    P = N.LinkNet(dataclasses.replace(ARCH, zdim=8)).eval()
    P.load_state_dict({**P.state_dict(), **A.state_dict()})
    assert N.Arch.of(P.state_dict()).zdim == 8 and N.Arch.of(A.state_dict()).zdim == 0
    mu, lv = P.encode(m)
    assert mu.shape == lv.shape == (len(m), 8)
    lk, v = N.alinks(m, 4), N.valid(m, 4)
    x = (lk, v.float(), m != N.OUTT, pl, None, None, N.ncol(m))
    torch.manual_seed(0)
    a = A(*x)
    torch.manual_seed(0)
    assert torch.allclose(a, P(*x, z=mu))
    torch.nn.init.normal_(P.zin.weight, std=0.5)
    loss = N.a_loss(P, m, pl, torch.Generator().manual_seed(1), 0.5, z=mu)
    loss.backward()
    assert torch.isfinite(loss) and P.enc[0].weight.grad.abs().sum() > 0
    outs = {z: D.draw_a(P, m, pl, D.ADraw(steps=8, z=z), seed=3) for z in ("prior", "post", "zero")}
    eq(outs["prior"], D.draw_a(P, m, pl, D.ADraw(steps=8), seed=3))
    assert not torch.equal(outs["prior"], outs["zero"])


def test_coarse_code_fork_and_draw():
    """arch.cq (todo/215): the code's input starts at zero (the fork is the parent's function), Arch.of reads it back,
    the code is FSQ levels with the channels past keep at 0, its gradient reaches the encoder, every draw mode runs"""
    m, pl = GOLD["m"], GOLD["pl"]
    A = weights(N.LinkNet(ARCH)).eval()
    P = N.LinkNet(dataclasses.replace(ARCH, cq=3, cqs=8, cql=5)).eval()
    P.load_state_dict({**P.state_dict(), **A.state_dict()})
    a2 = N.Arch.of(P.state_dict())
    assert (a2.cq, a2.cqs, a2.cql) == (3, 8, 5) and N.Arch.of(A.state_dict()).cq == 0
    c = P.code(m, torch.tensor([3, 1][:len(m)] + [2] * (len(m) - 2)))
    assert c.shape == (len(m), 8, 8, 6)
    assert torch.allclose(c[..., :3] * 2, (c[..., :3] * 2).round()) and (c[1, ..., 1:3] == 0).all()
    assert (c[1, ..., 3:] == torch.tensor([1.0, 0, 0])).all()
    x = (N.alinks(m, 4), N.valid(m, 4).float(), m != N.OUTT, pl, None, None, N.ncol(m))
    torch.manual_seed(0)
    a = A(*x)
    torch.manual_seed(0)
    assert torch.allclose(a, P(*x, z=c))
    # the zero start must not be a dead one (cq1): a fresh code uses several levels and cqin gets a gradient
    assert len(c[..., :3].unique()) > 2
    N.a_loss(P, m, pl, torch.Generator().manual_seed(1), 0.5, z=P.code(m, torch.full((len(m),), 3))).backward()
    assert P.cqin.weight.grad[:, :3].abs().sum() > 0
    P.zero_grad()
    torch.nn.init.normal_(P.cqin.weight, std=0.5)
    loss = N.a_loss(P, m, pl, torch.Generator().manual_seed(1), 0.5, z=P.code(m, torch.full((len(m),), 3)))
    loss.backward()
    assert torch.isfinite(loss) and P.cqe[0].weight.grad.abs().sum() > 0
    assert not torch.allclose(P(*x, z=c), P(*x, z=P.code(m, torch.zeros(len(m)))))
    for z, k in (("post", -1), ("zero", -1), ("shuf", -1), ("post", 1)):
        D.draw_a(P, m, pl, D.ADraw(steps=8, z=z, cqk=k), seed=3)
    # cqrep / cqsig (16 px cells): read back; the plan is ignored; iFSQ levels are still levels
    R = N.LinkNet(dataclasses.replace(ARCH, cq=3, cqs=16, cql=5, cqrep=True, cqsig=True)).eval()
    R.load_state_dict({**R.state_dict(), **A.state_dict()})
    a3 = N.Arch.of(R.state_dict())
    assert (a3.cqs, a3.cqrep, a3.cqsig) == (16, True, True) and not N.Arch.of(P.state_dict()).cqrep
    c = R.code(m, torch.full((len(m),), 3))
    assert c.shape == (len(m), 4, 4, 6) and torch.allclose(c[..., :3] * 2, (c[..., :3] * 2).round())
    torch.manual_seed(0)
    r1 = R(*x, z=c)
    torch.manual_seed(0)
    assert torch.allclose(r1, R(*x[:3], torch.zeros_like(pl), *x[4:], z=c))


def test_deep_map_loss():
    """todo/213's deep map: deep_k=0 is the plain loss; the deep loss differs from it, is finite, and its gradient
    reaches the net with one or two passes carrying it"""
    m, pl = GOLD["m"], GOLD["pl"]
    A = weights(N.LinkNet(dataclasses.replace(ARCH, zdim=8))).eval()
    torch.nn.init.normal_(A.zin.weight, std=0.5)
    z = A.encode(m)[0].detach()
    loss = lambda **k: N.a_loss(A, m, pl, torch.Generator().manual_seed(1), 0.5, z=z, **k)  # noqa: E731
    torch.manual_seed(0)
    a = loss()
    torch.manual_seed(0)
    assert torch.equal(a, loss(deep_k=0, deep_grad=1))
    grads = []
    for dg in (1, 2):
        A.zero_grad()
        torch.manual_seed(0)
        d = loss(deep_k=3, deep_grad=dg)
        d.backward()
        assert torch.isfinite(d) and not torch.equal(d, a)
        grads.append(torch.cat([p.grad.flatten() for p in A.parameters() if p.grad is not None]))
    assert grads[0].abs().sum() > 0 and not torch.allclose(grads[0], grads[1])


def test_commit_orders(A):
    """every order commits each valid link; conf commits the links A is surest of first (order1)"""
    v = N.valid(GOLD["m"], A.arch.nl)
    for o in ("raster", "center", "lattice", "conf", "conf:1"):
        rec = {"steps": range(12), "out": []}
        lk = D.draw_a(A, GOLD["m"], GOLD["pl"], D.ADraw(steps=12, order=o), seed=3, rec=rec)
        assert not (lk.bool() & ~v).any(), o
        assert sum(r["sel"].sum() for r in rec["out"]) == v.sum(), o
        assert not any((r["sel"] & r["kn"]).any() for r in rec["out"]), o  # a link is committed once
    rec = {"steps": [0], "out": []}
    D.draw_a(A, GOLD["m"], GOLD["pl"], D.ADraw(steps=12, sched="linear", order="raster"), seed=3, rec=rec)
    sel, G = rec["out"][0]["sel"][0], v.shape[1]
    pos = (torch.arange(G)[:, None] * G + torch.arange(G))[..., None].expand_as(sel)
    assert sel.any() and pos[sel].max() <= pos[v[0] & ~sel].min()  # raster: the first commits are a prefix


def test_plan_guidance_runs_and_steers():
    """a.pcfg (plan guidance): w 1 is the plain draw, w 3 moves it, and only while st < pcfg_end * steps"""
    torch.manual_seed(0)
    net = N.LinkNet(N.Arch(d=48, depth=1, w=16, pk=16, nl=4, self_cond=True, cnt=True, det=False, cover=False,
                           regf=True)).eval()
    m = torch.randint(0, 3, (2, N.G, N.G))
    m[:, 40:] = N.OUTT
    pl = torch.randint(0, 16, (2, 16, 16))
    run = lambda **k: D.draw_a(net, m, pl, D.ADraw(steps=8, **k), seed=5)  # noqa: E731
    base = run()
    assert torch.equal(run(pcfg=1.0), base)
    assert not torch.equal(run(pcfg=3.0), base)
    assert torch.equal(run(pcfg=3.0, pcfg_end=0.0), base)


def test_even_map_spreads_the_used_colours_evenly():
    import torch
    from pad.gen.edgecol import nets as N
    m = torch.full((1, N.G, N.G), N.OUTT)
    m[0, :8, :8] = 3
    m[0, :8, 8:12] = 5
    e = N.even_map(m)
    assert ((e != N.OUTT) == (m != N.OUTT)).all()
    sh = N.shares(e)[0]
    assert set(sh.nonzero()[:, 0].tolist()) == {3, 5} and abs(sh[3] - sh[5]) < 0.02
