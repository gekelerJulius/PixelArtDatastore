from probes.pixeldit_draw import AREA_HI, AREA_LO, size


def test_size_is_an_integer_multiple_near_the_area_on_the_patch_grid():
    assert size(128, 128, AREA_HI) == (8, 1024, 1024)
    assert size(128, 128, AREA_LO) == (4, 512, 512)
    assert size(100, 60, AREA_HI) == (13, 1312, 784)  # 13.2 -> 13; 1300 rounds up to the grid
    assert size(200, 120, AREA_HI) == (6, 1200, 720)  # 6.6 is nearer 7, but 7 is 1.12 Mpx: past the 1.1x cap
    assert size(600, 600, AREA_HI) == (1, 608, 608)  # 2 would be 1.37 Mpx
    assert size(32, 256, AREA_HI) == (6, 192, 1536)  # the long side caps a strip below its area's 11
    assert size(512, 512, AREA_LO) == (1, 512, 512)  # never shrunk


def test_fast_rope_is_the_complex_rotation_in_real_arithmetic():
    import os
    import sys
    from types import SimpleNamespace

    import pytest
    import torch

    from probes import pixeldit_draw as pd
    if not os.path.isdir(pd.REPO):
        pytest.skip("PixelDiT not cloned")
    sys.path.insert(0, pd.REPO)
    import pixdit_core.modules as M
    import pixdit_core.pixeldit_t2i as T
    orig = M.apply_rotary_emb
    freqs = M.precompute_freqs_cis_2d(72, 4, 6)
    core = SimpleNamespace(fetch_pos=lambda *a: freqs, fetch_pos_text=lambda *a: freqs, pixel_blocks=[])
    q, k = torch.randn(2, 24, 3, 72), torch.randn(2, 24, 3, 72)
    try:
        pd.fast(core)
        got = M.apply_rotary_emb(q, k, core.fetch_pos())
    finally:
        M.apply_rotary_emb = T.apply_rotary_emb = orig
    for a, b in zip(got, orig(q, k, freqs)):
        assert torch.allclose(a, b, atol=1e-5)


def test_project_puts_the_region_on_the_grid_and_a_palette_and_passes_the_block_mean_gradient():
    import os

    import torch
    os.environ.setdefault("PRESET", "deploy")
    from probes import iris_palsample as ps
    from probes.pixeldit_draw import Project
    x0 = torch.rand(1, 3, 40, 48, requires_grad=True) * 2 - 1
    x0.retain_grad()
    p = Project(4, 4, 8, 8, 8, 6)  # an 8x8 native at k 4, inside the canvas at (4, 8)
    early = p(x0, torch.tensor([0.9]))
    assert p.pal is None and torch.equal(early[:, :, :4], x0[:, :, :4])  # padding as drawn, no palette yet
    out = p(x0, torch.tensor([ps.T_FIT]))
    reg = out[0, :, 4:36, 8:40]
    assert torch.equal(reg, reg[:, ::4, ::4].repeat_interleave(4, 1).repeat_interleave(4, 2))
    assert len(torch.unique(reg.reshape(3, -1).T.round(decimals=4), dim=0)) <= 6
    reg.sum().backward()
    assert torch.allclose(x0.grad[0, :, 4:36, 8:40], torch.ones(3, 32, 32)) and x0.grad[0, :, :4].abs().sum() == 0
