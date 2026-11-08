import dataclasses

import torch

from pad.gen import config
from pad.gen.palette import budget, fit, pick

DEPLOY = config.load("pad/gen/recipes/deploy.toml", config.Draw).sampler


def test_interior_fit_skips_edge_mixtures():
    lab = torch.zeros(1, 16, 16, 3)
    lab[0, :, 8:, 0] = 1.0
    lab[0, :, 7, 0], lab[0, :, 8, 0] = 0.3, 0.7  # a blurred edge between two flat halves
    pal = fit(lab, 6)[0, :, 0]
    assert (pal - 0.0).abs().min() < 1e-4 and (pal - 1.0).abs().min() < 1e-4


def test_budget_scales_a_cap_and_reads_rich():
    s = dataclasses.replace(DEPLOY, ncol_scale=1.0, rich=64)
    assert budget("Front-facing.\n\nCrisp hard-edged shading, a palette of at most 8 colours.", s) == 8
    assert budget("a palette of at most 8 colours.", DEPLOY) == round(8 * DEPLOY.ncol_scale)
    assert budget("Soft smooth shading, a rich palette.", s) == 64
    assert budget("a red dinosaur", s) == s.n_colors


def test_pick_takes_distinct_nearest_candidates_with_gradient():
    given = torch.tensor([[[0.5, 0.0, 0.0], [0.6, 0.2, 0.1], [0.2, 0.0, 0.0], [0.6, -0.1, 0.1]]]).requires_grad_(True)
    own = torch.tensor([[[0.62, 0.19, 0.1], [0.61, 0.18, 0.1]]])  # both nearest the red: one gets it, one the next
    out = pick(own, given)
    assert torch.allclose(out[0, 0], given[0, 1]) or torch.allclose(out[0, 1], given[0, 1])
    assert len({tuple(r.tolist()) for r in out[0]}) == 2
    out.sum().backward()
    assert given.grad[0, 2].abs().sum() == 0 and given.grad[0, 1].abs().sum() > 0


def test_fit_returns_the_budget_below_five_colours():
    # n - 4 edge colours once left kmeans under one centre, and a 3-colour budget fitted 5
    lab = torch.rand(2, 16, 16, 3)
    for n in (2, 3, 4, 5, 8):
        assert fit(lab, n).shape == (2, n, 3)
