"""pad.gen.edgecol.arlink: the token form is lossless, the net is causal, and the cached draw is the net's own model"""
import torch

from pad.gen.edgecol import arlink as R
from pad.gen.edgecol import nets as N

ARCH = N.Arch(d=48, depth=2, w=0, pk=16, nl=4, self_cond=False, cnt=True, det=False, regf=False, cover=False)


def window(seed, h=40, w=52):
    g = torch.Generator().manual_seed(seed)
    m = torch.full((2, N.G, N.G), N.OUTT)
    m[:, :h, :w] = torch.randint(0, 3, (2, h, w), generator=g).repeat_interleave(2, 1)[:, :h]
    return m, torch.randint(0, 18, (2, 16, 16), generator=g)


def test_tokens_round_trip():
    m, _ = window(0)
    lk, v = N.alinks(m, 4), N.valid(m, 4)
    assert torch.equal(R.links(R.tokens(lk)), lk)
    t, vb = R.tokens(lk), R.tokens(v)
    assert R.allowed(vb).gather(-1, t[..., None]).all()  # a real token never sets a missing link's bit


def test_causal():
    torch.manual_seed(0)
    net = R.ARLink(ARCH).eval()
    m, pl = window(1)
    t = R.tokens(N.alinks(m, 4))
    a = net(t, m != N.OUTT, pl, N.ncol(m))
    t2 = t.clone()
    t2[:, 20, 30] = (t2[:, 20, 30] + 5) % 16
    b = net(t2, m != N.OUTT, pl, N.ncol(m))
    i = 20 * N.G + 30
    assert torch.allclose(a.flatten(1, 2)[:, :i + 1], b.flatten(1, 2)[:, :i + 1], atol=1e-5)
    assert not torch.allclose(a[:, 20, 31], b[:, 20, 31])


def test_cached_draw_is_on_model():
    torch.manual_seed(0)
    net = R.ARLink(ARCH).eval()
    m, pl = window(2)
    lk = net.draw(m, pl, temp=1e-4, seed=0)
    assert (lk * ~N.valid(m, 4)).sum() == 0
    t = R.tokens(lk)
    lo = net(t, m != N.OUTT, pl, N.ncol(m)).masked_fill(~R.allowed(R.tokens(N.valid(m, 4))), float("-inf"))
    gap = lo.amax(-1) - lo.gather(-1, t[..., None])[..., 0]  # the drawn token is the argmax, up to float near-ties
    assert gap.max() < 1e-3


def test_loss_grads():
    torch.manual_seed(0)
    net = R.ARLink(ARCH)
    m, pl = window(3)
    l = R.loss(net, m, pl, cdrop=0.5)
    l.backward()
    assert l.item() > 0 and all(p.grad is not None for n, p in net.named_parameters())
    assert R.loss(net, m, pl, per=True).shape == (2,)

