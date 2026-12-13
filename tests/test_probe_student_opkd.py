import torch
import torch.nn.functional as F

from probes import iris_teacher
from probes import student as s


def test_stops_lands_each_row_on_the_path_at_its_own_t():
    """A constant x-prediction makes Euler exact, so the state at any t is (1 - t) x + t z wherever t falls."""
    torch.manual_seed(0)
    x, z = torch.randn(3, 3, 8, 8), torch.randn(3, 3, 8, 8)
    tq = torch.tensor([0.97, 0.71, 0.6])
    calls = []
    ts = torch.stack([s.schedule(16, h, w, "cpu") for h, w in ((64, 64), (24, 40), (128, 96))])  # each row its own
    got = s.stops(lambda z_, t: calls.append(float(t.min())) or x, z, ts, tq)
    assert torch.allclose(got, (1 - tq.view(-1, 1, 1, 1)) * x + tq.view(-1, 1, 1, 1) * z, atol=1e-5)
    assert len(calls) < 16  # it stopped once every row was past, not at t 0


def test_bridge_of_a_noised_real_is_irises_display_state():
    """Native noise avg_pool(ed, k) k: the bridged native state is exactly (1 - td) up(x) + td ed."""
    torch.manual_seed(0)
    k, t = 2, 0.8
    x, ed = torch.randn(1, 3, 8, 12), torch.randn(1, 3, 16, 24)
    z = (1 - t) * x + t * F.avg_pool2d(ed, k) * k
    td = iris_teacher.t_display(t, k)
    want = (1 - td) * x.repeat_interleave(k, 2).repeat_interleave(k, 3) + td * ed
    assert torch.allclose(s.bridge(z, t, k, ed), want, atol=1e-5)
