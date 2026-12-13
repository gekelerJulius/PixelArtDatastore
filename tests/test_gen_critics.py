"""pad.gen.critics: the colour critic's features."""


def test_col_hist_puts_each_colour_in_its_bin_and_carries_a_gradient():
    import torch

    from pad.gen.critics import col_hist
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

    from pad.gen.critics import lum_hist
    flat = torch.zeros(3, 8, 8)
    h = lum_hist(flat) ** 2
    assert torch.allclose(h[:32].sum(), torch.tensor(1.0), atol=1e-4) and torch.allclose(h[32:].sum(), torch.tensor(1.0), atol=1e-4)
    assert h[32] > 0.99  # a flat image has every step at 0
    x = torch.rand(3, 8, 8, requires_grad=True)
    lum_hist(x * 2 - 1).sum().backward()
    assert x.grad.abs().sum() > 0


def test_aug_stays_on_the_palette_and_carries_a_gradient():
    import types

    import torch

    from pad.gen.critics import Critics
    x = torch.tensor([-1.0, 0.0, 1.0]).view(1, 1, 3, 1).expand(3, 1, 3, 8).clone().requires_grad_(True)
    cr = types.SimpleNamespace(t=types.SimpleNamespace(aug_flip=0.5, aug_shift=0.0))
    y, = Critics.aug(cr, [x])
    assert set(y.detach().unique().tolist()) <= {-1.0, 0.0, 1.0}  # a flip moves a neighbour's colour, invents none
    y.sum().backward()
    assert x.grad.abs().sum() > 0
    cr.t.aug_flip, cr.t.aug_shift = 0.0, 0.1
    z, = Critics.aug(cr, [x])
    cr.t.aug_shift = 0.0
    assert Critics.aug(cr, [x])[0] is x  # off: no draw, same tensor


def test_flip_to_best_moves_only_pixels_the_gradient_wants_and_stays_on_the_palette():
    import torch

    from pad.gen.critics import flip_to_best
    x = torch.tensor([[[-1.0, 1.0], [-1.0, 1.0]]] * 3)         # two colours: black and white
    g = torch.zeros_like(x)
    g[:, 0, 0] = 1.0                                           # raising the critic wants pixel (0, 0) brighter
    y = flip_to_best(x, g, 0.25)
    assert (y != x).any(0).sum() == 1 and (y[:, 0, 0] == 1).all()
    assert set(y.unique().tolist()) <= {-1.0, 1.0}
