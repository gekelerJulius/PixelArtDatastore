import torch

from pad.gen.evaluate import edge_share


def test_edge_share_reads_a_checker_as_all_edges_and_a_ramp_as_none():
    check = ((torch.arange(16)[:, None] + torch.arange(16)) % 2).float().expand(1, 3, 16, 16) * 2 - 1
    ramp = torch.linspace(-0.5, 0.5, 16).expand(1, 3, 16, 16)  # steps far under SOFT
    assert float(edge_share(check)) > 0.9 and float(edge_share(ramp)) == 0.0
