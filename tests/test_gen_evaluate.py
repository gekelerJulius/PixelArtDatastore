import torch

from pad.gen.evaluate import edge_share


def test_edge_share_reads_a_checker_as_all_edges_and_a_ramp_as_none():
    check = ((torch.arange(16)[:, None] + torch.arange(16)) % 2).float().expand(1, 3, 16, 16) * 2 - 1
    ramp = torch.linspace(-0.5, 0.5, 16).expand(1, 3, 16, 16)  # steps far under SOFT
    assert float(edge_share(check)) > 0.9 and float(edge_share(ramp)) == 0.0


def test_bands_sum_back_to_the_direction():
    from pad.gen.evaluate import bands
    d = torch.randn(3, 37, 50)
    assert torch.allclose(sum(bands(d)), d, atol=1e-5)


def test_variety_is_zero_for_one_draw_repeated_and_positive_for_different_ones():
    from pad.gen.evaluate import variety
    e = torch.nn.functional.normalize(torch.randn(1, 8), dim=1)
    c = torch.rand(1, 3)
    assert max(variety([e.repeat(4, 1)], [c.repeat(4, 1)])) < 1e-6
    v, cv = variety([torch.nn.functional.normalize(torch.randn(4, 8), dim=1)], [torch.rand(4, 3)])
    assert v > 0 and cv > 0


def test_palette_stats_counts_a_near_duplicate_and_gamut_flags_the_impossible():
    from pad.gen.evaluate import out_of_gamut, palette_stats
    pal = torch.zeros(1, 32, 3)
    pal[0, :3] = torch.tensor([[0.2, 0.0, 0.0], [0.21, 0.0, 0.0], [0.8, 0.05, 0.05]])
    dup, lrange, _ = palette_stats(pal, [3])[0]
    assert abs(dup - 2 / 3) < 1e-6 and abs(lrange - 0.6) < 1e-6
    assert out_of_gamut(torch.tensor([[0.5, 0.0, 0.0]])) == 0.0
    assert out_of_gamut(torch.tensor([[0.5, 0.4, -0.4]])) == 1.0


def test_reals_read_against_themselves_have_no_gap_and_the_finish_no_shift():
    import numpy as np

    from pad.gen.evaluate import Reference, finish_shift
    rng = np.random.default_rng(0)
    ims = [rng.integers(0, 4, (24, 24, 1)).repeat(3, 2).astype(np.uint8) * 60 for _ in range(5)]
    assert all(v == 0 for v in Reference(ims).gap(ims).values())
    assert finish_shift(ims, ims) == (0.0, 0.0)
