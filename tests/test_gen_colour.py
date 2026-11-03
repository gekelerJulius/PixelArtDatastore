import torch

from pad.gen.colour import from_oklab, kmeans, nearest, oklab, potts


def test_oklab_round_trip():
    x = torch.rand(500, 3) * 2 - 1
    assert (from_oklab(oklab(x)) - x).abs().max() < 1e-3


def test_kmeans_keeps_a_small_accent_and_projects_onto_it():
    # 1000 background pixels in a noise cloud and 20 of an accent far from it
    g = torch.Generator().manual_seed(0)
    bg = torch.tensor([-0.5, -0.5, -0.5]) + 0.05 * torch.randn(1000, 3, generator=g)
    x = torch.cat([bg, torch.tensor([[0.9, -0.9, 0.1]]).repeat(20, 1)])[None]
    c = kmeans(x, 4)
    assert (c[0] - torch.tensor([0.9, -0.9, 0.1])).norm(dim=-1).min() < 1e-4
    assert len(torch.unique(nearest(x, c)[0], dim=0)) <= 4


def test_potts_merges_close_shades_and_keeps_a_checker():
    """A block whose shade flickers to a near-identical one on a tenth of its pixels flattens (a 50/50 start only
    halves its edges: ICM stops at straight walls between domains); a checker dither between two distinct colours,
    beside it, survives."""
    g = torch.Generator().manual_seed(0)
    a, b = oklab(torch.tensor([0.2, 0.2, 0.2])), oklab(torch.tensor([0.22, 0.2, 0.2]))
    lab = torch.where(torch.rand(8, 8, 1, generator=g) < 0.9, a, b)
    dark, light = oklab(torch.tensor([-0.8] * 3)), oklab(torch.tensor([0.8] * 3))
    chk = torch.where(((torch.arange(8)[:, None] + torch.arange(8)) % 2 == 1)[..., None], light, dark)
    out = potts(torch.cat([lab, chk], 1), 0.006, 0.003)
    assert (out[:, :8] == a).all()
    assert torch.equal(out[1:-1, 9:-1], chk[1:-1, 1:-1])


def test_potts_dither_holds_a_close_checker_and_still_flattens_flicker():
    """A checker between two near shades is erased by the smoothness term; dither=True keeps it, and an isolated
    flicker pixel (no checker around it) still flattens."""
    a, b = oklab(torch.tensor([0.2, 0.2, 0.2])), oklab(torch.tensor([0.22, 0.2, 0.2]))
    chk = torch.where(((torch.arange(8)[:, None] + torch.arange(8)) % 2 == 1)[..., None], b, a)
    flat = a.expand(8, 8, 3).clone()
    flat[4, 4] = b
    lab = torch.cat([chk, flat], 1)
    assert not torch.equal(potts(lab, 0.006, 0.003)[:, :8], chk)
    out = potts(lab, 0.006, 0.003, dither=True)
    assert torch.equal(out[:, :8], chk) and (out[:, 9:] == a).all()
