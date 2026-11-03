import torch

from pad.gen.excess import near_excess, orphan_excess


def test_orphan_excess_pulls_only_the_excess_toward_a_neighbour():
    flat = torch.zeros(1, 3, 8, 8)
    assert orphan_excess(flat, flat, flat) is None
    raw = flat.clone()
    raw[0, :, 3, 3] = 0.9
    raw.requires_grad_(True)
    term = orphan_excess(raw, raw.detach(), flat)
    term.backward()
    assert term > 0 and raw.grad[0, :, 3, 3].min() > 0  # descent lowers the orphan toward its neighbours' 0
    assert orphan_excess(raw.detach(), raw.detach(), raw.detach()) is None  # the real's own orphan is free


def test_orphan_excess_leaves_a_checkerboard_dither_alone():
    flat = torch.zeros(1, 3, 8, 8)
    board = flat.clone()
    board[0] = ((torch.arange(8)[:, None] + torch.arange(8)) % 2).float()  # every inner pixel an orphan
    assert orphan_excess(board, board, flat) is None


def test_near_excess_merges_near_shades_and_spares_the_reals_share():
    """Two shades 0.03 apart in a checker: excess near pairs, and one step on the term brings them closer. A fake
    whose near pairs are no more than its real's is free."""
    real = torch.full((1, 3, 8, 8), 0.2)
    raw = real.clone()
    raw[..., ::2, ::2] += 0.03
    raw[..., 1::2, 1::2] += 0.03
    raw.requires_grad_(True)
    term = near_excess(raw, raw.detach(), real)
    assert term is not None
    term.backward()
    after = (raw - 0.05 * raw.grad).detach()
    assert near_excess(after, after, real) < float(term.detach())
    assert near_excess(real, real, real) is None
