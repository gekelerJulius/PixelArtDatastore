import dataclasses

import torch

from pad.gen import config
from pad.gen.colour import oklab
from pad.gen.solver import make

S = config.load("pad/gen/recipes/deploy.toml", config.Draw).sampler
K = 2


def test_rollout_is_the_deploy_draw_and_carries_gradient():
    # the trainer's fakes come from Projected.rollout; its value must be FlowDPMSolver.sample with every x0 projected
    # (the straight-through only changes the gradient), and it must still backprop
    w = (torch.randn(3, 3, generator=torch.Generator().manual_seed(0)) * 0.3).requires_grad_(True)

    def fn(x, tm, c):
        return torch.einsum("ij,bjhw->bihw", w, x) * (tm.view(-1, 1, 1, 1) / 1000) + c.view(-1, 1, 1, 1) * 0.1
    z = torch.randn(1, 3, 12 * K, 8 * K, generator=torch.Generator().manual_seed(1))
    c, u = torch.ones(1), torch.zeros(1)
    ref = make(fn, S, K, 8)
    pred = type(ref).__mro__[1]._pred_x0
    type(ref)._pred_x0 = lambda self, x, t, c, u: self.project(pred(self, x, t, c, u).float(), t).to(x.dtype)
    with torch.no_grad():
        old = ref.sample(z, c, u, steps=S.steps, shift=S.shift)
    new = make(fn, S, K, 8).rollout(z, c, u)
    assert (new - old).abs().max() < 1e-5
    new.sum().backward()
    assert w.grad.abs().sum() > 0


def test_given_palette_takes_the_rollouts_gradient():
    # the critics reach the palette head only through the given palette the rollout projects onto
    pal = (torch.rand(1, 6, 3, generator=torch.Generator().manual_seed(2)) * 1.6 - 0.8).requires_grad_(True)

    def fn(x, tm, c):
        return x * (tm.view(-1, 1, 1, 1) / 1000)
    z = torch.randn(1, 3, 4 * K, 4 * K, generator=torch.Generator().manual_seed(1))
    make(fn, S, K, 6, pal).rollout(z, torch.ones(1), torch.zeros(1)).sum().backward()
    assert pal.grad is not None and pal.grad.abs().sum() > 0


def test_lloyd_refine_moves_the_palette_and_keeps_the_heads_gradient():
    s = dataclasses.replace(S, refine="lloyd")
    head = (torch.rand(1, 2, 3, generator=torch.Generator().manual_seed(3)) * 1.6 - 0.8).requires_grad_()
    sol = make(None, s, K, 2, head)
    x0 = torch.full((1, 3, 4 * K, 4 * K), -0.5)
    x0[..., :2 * K, :] = 0.5
    sol.project(x0, torch.tensor(s.t_fit))
    first = sol.pal.detach().clone()
    sol.project(x0 + 0.1, torch.tensor((s.t_fit + s.t_freeze) / 2))
    assert not torch.allclose(first, sol.pal.detach())
    sol.pal.sum().backward()
    assert head.grad is not None and head.grad.abs().sum() > 0


def test_without_refine_the_heads_palette_stays_put():
    head = torch.rand(1, 2, 3, generator=torch.Generator().manual_seed(3)) * 1.6 - 0.8
    sol = make(None, S, K, 2, head)
    x0 = torch.full((1, 3, 4 * K, 4 * K), -0.5)
    sol.project(x0, torch.tensor(S.t_fit))
    sol.project(x0 + 0.1, torch.tensor((S.t_fit + S.t_freeze) / 2))
    assert torch.allclose(sol.pal, oklab(head, 1e-6))
