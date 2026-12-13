"""todo/186's toy: a linear reward tilts a Gaussian N(0, S) to N(lam S w, S), so EAM's target, regressed on-policy from
the exact base velocity, has to move the drawn mean there. EAM's shipped reward coefficient does not, which is why
eam.target defaults to another; the second test keeps that finding from being undone."""
import sys

import pytest
import torch

from pad.gen import eam

S = torch.tensor([[1.0, 0.5], [0.5, 2.0]])
W = torch.tensor([0.5, -0.3])
K = 33  # knots of the learned offset b(t); the exact tilted velocity is v_base + b(t), so b alone can reach it


def v_base(x, t):
    """E[eps - x0 | x_t] for x0 ~ N(0, S): (t I - (1-t) S) ((1-t)^2 S + t^2 I)^-1 x_t, per row's t."""
    eye = torch.eye(2)
    tt = t.view(-1, 1, 1)
    a = (tt * eye - (1 - tt) * S) @ torch.linalg.inv((1 - tt)**2 * S + tt**2 * eye)
    return (a @ x.unsqueeze(-1)).squeeze(-1)


def b_at(b, t):
    u = t * (K - 1)
    i = u.floor().long().clamp(max=K - 2)
    f = (u - i).unsqueeze(-1)
    return (1 - f) * b[i] + f * b[i + 1]


def draw(b, n, steps=50):
    x = torch.randn(n, 2)
    ts = torch.linspace(1, 0, steps + 1)
    for t0, t1 in zip(ts[:-1], ts[1:]):
        t = torch.full((n,), float(t0))
        x = x - (t0 - t1) * (v_base(x, t) + b_at(b, t))
    return x


def fit(c, coeff, iters=600, rb=False):
    torch.manual_seed(0)
    lam = 1.0
    b = torch.zeros(K, 2, requires_grad=True)
    opt = torch.optim.Adam([b], lr=0.02)
    for _ in range(iters):
        with torch.no_grad():
            x1 = draw(b, 256)
        t = torch.rand(256).clamp(1e-3, 1 - 1e-3)
        eps = torch.randn(256, 2)
        xt = (1 - t[:, None]) * x1 + t[:, None] * eps
        own = (v_base(xt, t) + b_at(b, t)).detach() if rb else None
        tgt, wt = eam.target(v_base(xt, t), x1, eps, t, W.expand(256, 2), lam, c=c, coeff=coeff, self_v=own)
        loss = (wt * ((v_base(xt, t) + b_at(b, t) - tgt)**2).sum(-1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return draw(b, 20000).mean(0)


@pytest.mark.parametrize("cov,atol,rb", [(torch.eye(2), 0.04, False), (S, 0.1, False), (torch.eye(2), 0.04, True),
                                         (S, 0.12, True)])
def test_linear_tilt_reaches_closed_form(monkeypatch, cov, atol, rb):
    """Exact on an isotropic Gaussian; 0.05-0.08 off on S, eq. 21's reused-x_t bias. c = 0.51 is left out: 2,000
    rounds still land 0.1 off on both, the weaker leash converging slower, which is the smoke's to weigh. RB is self_v,
    the policy's own velocity for (eps - x1): exact on the isotropic one, and on S it settles by 600 rounds at
    (0.454, -0.31) against (0.35, -0.35), cos 0.98 - the dropped term is what carries the reward through S."""
    monkeypatch.setattr(sys.modules[__name__], "S", cov)
    m = fit(1.0, "tilt", rb=rb)
    assert torch.allclose(m, cov @ W, atol=atol), (m, cov @ W)


def test_shipped_coefficient_overshoots():
    assert (fit(1.0, "code", iters=300) / (S @ W)).min() > 3
