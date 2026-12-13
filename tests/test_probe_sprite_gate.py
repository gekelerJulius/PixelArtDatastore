import torch
import torch.nn.functional as F

from probes import sprite_gate as g


def test_net_starts_at_zero_with_the_shapes_repa_needs(monkeypatch):
    for k, v in (("DIM", 64), ("DEPTH", 4), ("PATCH", 4), ("REPA_AT", 1)):
        monkeypatch.setattr(g, k, v)
    out, feat = g.build(enc_dim=32)(torch.randn(2, 3, g.CANVAS, g.CANVAS), torch.rand(2), torch.randn(2, 1024))
    assert out.shape == (2, 3, g.CANVAS, g.CANVAS) and not out.any()  # adaLN-zero: x-prediction starts at 0
    assert feat.shape == (2, (g.CANVAS // 4) ** 2, 32)


def test_token_layout_round_trips():
    """forward's way out must invert its way in, or each token predicts some other patch's pixels."""
    z, n = torch.randn(2, 3, g.CANVAS, g.CANVAS), g.CANVAS // 4
    tok = F.pixel_unshuffle(z, 4).flatten(2).transpose(1, 2)
    assert torch.equal(F.pixel_shuffle(tok.transpose(1, 2).reshape(2, -1, n, n), 4), z)
