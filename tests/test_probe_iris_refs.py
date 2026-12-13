import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("iris3b")


def tiny():
    from iris3b.config import ModelConfig, PixelStageConfig
    from iris3b.models.dit import IrisDiT
    cfg = ModelConfig(block="single_stream", dual_depth=1, hidden_size=128, depth=2, num_heads=1, num_kv_heads=1,
                      gated_attention=True, sandwich_norm=True, patch_size=16, text_dim=32, text_len=8,
                      text_adapter="lap_blocks2", text_lap_num_layers=2, text_lap_num_heads=2,
                      modulation="shared_bias", modulation_rank=8, adaln_zero_init=False, text_abs_pos_embed=True,
                      pixel=PixelStageConfig(depth=1, hidden_size=4, attn_hidden_size=32, num_heads=2))
    torch.manual_seed(0)
    model = IrisDiT(cfg).eval()
    for q in model.parameters():  # the zero-initialised heads would make every output 0
        torch.nn.init.normal_(q, std=0.3)
    return model


def test_target_only_matches_library_and_refs_are_read():
    from probes import iris_refs
    model = tiny()
    x, t = torch.randn(1, 3, 32, 48), torch.tensor([500.0])
    y, ym = torch.randn(1, 5, 2, 32), torch.ones(1, 5, dtype=torch.long)
    with torch.no_grad():
        lib = model(x, t, y, y_mask=ym).x
        own = iris_refs.forward(model, x, t, y, ym)
        ref = iris_refs.forward(model, x, t, y, ym, [torch.randn(3, 16, 32)])
    # the frame axis takes pairs that turn < 1e-2 rad, so no references is the library's own forward
    assert own.shape == lib.shape == ref.shape
    assert (own - lib).abs().max() < 1e-3 * lib.abs().max()
    assert (ref - own).abs().max() > 1e-3 * lib.abs().max()


def test_fit_keeps_pixels_and_budget():
    from probes import iris_refs
    a = np.random.default_rng(0).integers(0, 255, (200, 300, 3), dtype=np.uint8)
    for n in (1, 3, 8):
        r = iris_refs.fit(a, n, 2)
        assert r.shape[0] % 16 == 0 and r.shape[1] % 16 == 0
        assert r.shape[0] * r.shape[1] // 256 <= iris_refs.REF_TOKENS // n
        cols = {tuple(c) for c in a.reshape(-1, 3)}
        assert all(tuple(c) in cols for c in r.reshape(-1, 3)[:500])  # copied, never resampled
    small = a[:64, :64]
    assert (iris_refs.fit(small, 1, 2) == small.repeat(2, 0).repeat(2, 1)).all()  # fits at the trainer's K
