import pytest
import torch

from probes import student as s


@pytest.fixture
def tiny(monkeypatch):
    for k, v in (("DIM", 128), ("DEPTH", 8), ("PATCH", 8), ("DEC", 8), ("DEC_DEPTH", 2)):
        monkeypatch.setattr(s, k, v)
    return monkeypatch


@pytest.mark.parametrize("text", ["tokens", "pooled"])
def test_starts_at_zero_on_a_non_square_canvas_and_routes(tiny, text):
    tiny.setattr(s, "TEXT", text)
    torch.manual_seed(0)
    net = s.build()
    z, m, t = torch.randn(2, 3, 64, 96), torch.ones(2, 1, 64, 96), torch.rand(2)
    y = torch.randn(2, 5, s.TXT_DIM) if text == "tokens" else torch.randn(2, s.TXT_DIM)
    ym = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    out = net(z, m, t, y, ym)
    assert out.shape == (2, 3, 64, 96) and not out.any()  # adaLN-zero and a zero head: x-prediction starts at 0
    for p in net.parameters():  # off the zero init, so routing has something to change
        p.data += 0.02 * torch.randn_like(p)
    full, routed = net(z, m, t, y, ym), net(z, m, t, y, ym, route=0.5)
    assert routed.shape == full.shape and not torch.allclose(routed, full)
    routed.square().mean().backward()
    assert net.blocks[3].qkv.weight.grad.abs().sum() > 0  # a routed block still learns


def test_text_mask_hides_dropped_tokens(tiny):
    tiny.setattr(s, "TEXT", "tokens")
    torch.manual_seed(0)
    net = s.build()
    for p in net.parameters():
        p.data += 0.02 * torch.randn_like(p)
    z, m, t = torch.randn(1, 3, 32, 32), torch.ones(1, 1, 32, 32), torch.rand(1)
    ym = torch.tensor([[1, 1, 0]], dtype=torch.bool)
    a, b = torch.randn(1, 3, s.TXT_DIM), torch.randn(1, 3, s.TXT_DIM)
    b[:, :2] = a[:, :2]
    assert torch.allclose(net(z, m, t, a, ym), net(z, m, t, b, ym), atol=1e-5)
