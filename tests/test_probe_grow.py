import torch

from probes import grow
from probes import student as s


def test_grown_net_is_the_same_function(monkeypatch):
    torch.manual_seed(0)
    monkeypatch.setattr(s, "DIM", 64)
    monkeypatch.setattr(s, "DEPTH", 2)
    a = s.build().eval()
    for p in a.parameters():  # off the zero init, or both nets are trivially the same
        p.data.normal_(0, 0.02)
    monkeypatch.setattr(s, "DEPTH", 4)
    b = s.build().eval()
    b.load_state_dict(grow.grow(a.state_dict()))
    z, m, t = torch.randn(2, 3, 16, 16), torch.ones(2, 1, 16, 16), torch.tensor([0.3, 0.8])
    y, ym = torch.randn(2, 5, s.TXT_DIM), torch.ones(2, 5, dtype=torch.bool)
    with torch.no_grad():
        assert torch.allclose(a(z, m, t, y, ym), b(z, m, t, y, ym), atol=1e-5)
