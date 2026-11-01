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
