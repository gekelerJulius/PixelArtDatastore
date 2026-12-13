import torch

from probes.potts_seam import potts


def test_mono_never_seams_a_ramp():
    """A ragged boundary between two close shades A|B, with a third colour C (>= SOFT away) in the palette: the
    deploy penalty turns boundary pixels into C (a seam), the monotone one never does."""
    A, B, C = torch.tensor([0.5, 0, 0]), torch.tensor([0.53, 0, 0]), torch.tensor([0.5, 0.07, 0])
    lab = A.repeat(16, 16, 1)
    lab[:, 8:] = B
    for y in range(16):  # a two-column checker along the boundary
        lab[y, 7 + y % 2] = B
        lab[y, 8 + y % 2] = A
    lab[0, 0] = C
    is_c = lambda out: ((out - C).abs().sum(-1) < 1e-6)[:, 2:].sum()  # noqa: E731  (C's own corner excluded)
    assert is_c(potts(lab, 0.006, 0.0015, mono=False)) > 0
    assert is_c(potts(lab, 0.006, 0.0015, mono=True)) == 0


def test_local_never_seams_a_ramp():
    """The same ramp under deploy's penalty, but a pixel may only take its own or a neighbour's colour."""
    A, B, C = torch.tensor([0.5, 0, 0]), torch.tensor([0.53, 0, 0]), torch.tensor([0.5, 0.07, 0])
    lab = A.repeat(16, 16, 1)
    lab[:, 8:] = B
    for y in range(16):
        lab[y, 7 + y % 2] = B
        lab[y, 8 + y % 2] = A
    lab[0, 0] = C
    out = potts(lab, 0.006, 0.0015, mono=False, local=True)
    assert ((out - C).abs().sum(-1) < 1e-6)[:, 2:].sum() == 0
