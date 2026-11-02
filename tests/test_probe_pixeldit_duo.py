import os
import sys

import pytest
import torch

from probes.pixeldit_draw import REPO
from probes.pixeldit_duo import solve


@pytest.mark.skipif(not os.path.isdir(f"{REPO}/t2i"), reason="needs the PixelDiT clone")
def test_solve_is_the_draws_sampler_with_cfg():
    sys.path.insert(0, f"{REPO}/t2i")
    from diffusion.model.flow_dpm import DPMS

    def toy(z, t, y, **_):  # nonlinear in z, t and the caption, so a wrong coefficient or order shows
        return torch.tanh(z * (t[:, None, None, None] / 1000) + y.mean((1, 2, 3))[:, None, None, None])

    c, u = torch.full((1, 1, 4, 8), 0.7), torch.full((1, 1, 4, 8), -0.2)
    x = torch.randn(1, 3, 8, 8, generator=torch.Generator().manual_seed(0))
    make = lambda: DPMS(toy, condition=c, uncondition=u, cfg_scale=4.5, model_type="flow", schedule="FLOW",  # noqa: E731
                        interval_guidance=[0, 1])
    ref = make().sample(x.clone(), steps=25, order=2, skip_type="time_uniform_flow", method="multistep", flow_shift=3.0)
    assert torch.allclose(solve(make(), x.clone(), 25, 3.0), ref, atol=1e-5)


def test_col_hist_puts_each_colour_in_its_bin_and_carries_a_gradient():
    import torch

    from probes.pixeldit_duo import col_hist
    red = torch.tensor([1.0, -1.0, -1.0]).view(3, 1, 1).expand(3, 4, 4)
    h = col_hist(red) ** 2
    assert abs(float(h.sum()) - 1) < 1e-5 and int(h.argmax()) == 7 * 64  # r at the top centre, g and b at the bottom
    half = torch.cat([red, -red], 2)  # half red, half cyan
    assert torch.allclose(col_hist(half) ** 2 * 2, (col_hist(red) ** 2 + col_hist(-red) ** 2), atol=1e-5)
    x = torch.rand(3, 5, 5, requires_grad=True)
    col_hist(x * 2 - 1).sum().backward()
    assert x.grad.abs().sum() > 0


def test_lum_hist_sums_to_one_per_part_and_ignores_hue():
    import torch

    from probes.pixeldit_duo import lum_hist
    flat = torch.zeros(3, 8, 8)
    h = lum_hist(flat) ** 2
    assert torch.allclose(h[:32].sum(), torch.tensor(1.0), atol=1e-4) and torch.allclose(h[32:].sum(), torch.tensor(1.0), atol=1e-4)
    assert h[32] > 0.99  # a flat image has every step at 0
    x = torch.rand(3, 8, 8, requires_grad=True)
    lum_hist(x * 2 - 1).sum().backward()
    assert x.grad.abs().sum() > 0
