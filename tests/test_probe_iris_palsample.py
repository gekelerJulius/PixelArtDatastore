import numpy as np
import pytest
import torch

from probes.iris_palsample import apg, cads, fdg, from_oklab, isolated, kmeans, match, nearest, oklab, potts


def test_oklab_round_trip():
    x = torch.rand(500, 3) * 2 - 1
    assert (from_oklab(oklab(x)) - x).abs().max() < 1e-3


def test_kmeans_keeps_a_small_accent_and_projects_onto_it():
    # 1000 background pixels in a noise cloud and 20 of an accent far from it
    g = torch.Generator().manual_seed(0)
    bg = torch.tensor([-0.5, -0.5, -0.5]) + 0.05 * torch.randn(1000, 3, generator=g)
    x = torch.cat([bg, torch.tensor([[0.9, -0.9, 0.1]]).repeat(20, 1)])[None]
    c = kmeans(x, 4)
    assert (c[0] - torch.tensor([0.9, -0.9, 0.1])).norm(dim=-1).min() < 1e-4
    got = nearest(x, c)
    assert len(torch.unique(got[0], dim=0)) <= 4


def test_isolated_counts_noise_not_checkerboards():
    a = np.zeros((8, 8, 3), np.uint8)
    a[(np.indices((8, 8)).sum(0) % 2) == 1] = 255  # a checkerboard dither
    assert isolated(a) == 0
    b = np.zeros((8, 8, 3), np.uint8)
    b[3, 3] = 255
    assert isolated(b) == 1 / 64


def test_match_keeps_the_shading_order():
    """Three greys of a drawing onto a dark-to-light red ramp: dark stays dark."""
    own = oklab(torch.tensor([[[-0.8] * 3, [0.0] * 3, [0.8] * 3]]))
    reds = torch.tensor([[[0.9, 0.2, 0.2], [-0.6, -1.0, -1.0], [0.1, -0.8, -0.8]]])
    got = from_oklab(match(own, oklab(reds)))
    assert torch.allclose(got, reds[:, [1, 2, 0]], atol=1e-3)


def test_ordered_dithers_a_ramp_and_keeps_edges():
    import torch

    from probes.iris_palsample import ordered
    pal = torch.tensor([[[0.2, 0, 0], [0.5, 0, 0], [0.9, 0.1, 0.1]]])
    # a slow ramp between the first two colours on the left, a hard step on the right
    L = torch.linspace(0.2, 0.5, 8)[None].expand(8, 8)
    lab = torch.zeros(1, 8, 16, 3)
    lab[0, :, :8, 0] = L
    lab[0, :, 8:12, 0] = 0.2
    lab[0, :, 12:, :] = torch.tensor([0.9, 0.1, 0.1])
    out = ordered(lab, pal, "bayer4")
    assert torch.cdist(out.reshape(1, -1, 3), pal).min(-1).values.max() < 1e-6
    mid = out[0, :, 3:5, 0]
    assert ((mid - 0.2).abs() < 1e-6).any() and ((mid - 0.5).abs() < 1e-6).any()
    assert torch.allclose(out[0, :, 13:], torch.tensor([0.9, 0.1, 0.1]).expand(8, 3, 3))


def test_interior_fit_skips_edge_mixtures(monkeypatch):
    import probes.iris_palsample as ip
    monkeypatch.setattr(ip, "PALFIT", "resid")
    lab = torch.zeros(1, 16, 16, 3)
    lab[0, :, 8:, 0] = 1.0
    lab[0, :, 7, 0], lab[0, :, 8, 0] = 0.3, 0.7  # a blurred edge between two flat halves
    pal = ip.fit(lab, 6)[0, :, 0]
    assert (pal - 0.0).abs().min() < 1e-4 and (pal - 1.0).abs().min() < 1e-4


def test_eta_sampler_lands_on_x0(monkeypatch):
    from iris3b.flow.solver import FlowDPMSolver

    import probes.iris_palsample as ip
    c = torch.full((1, 3, 8, 8), 0.25)
    monkeypatch.setattr(FlowDPMSolver, "_pred_x0", lambda self, x, t, cond, uncond: c)
    monkeypatch.setattr(ip, "ETA", 1.0)
    out = ip.make_solver(None, "snap").sample(torch.randn(1, 3, 8, 8), None, steps=6, shift=4.0)
    assert torch.allclose(out, c)


def test_budget_and_fit_tol():
    import probes.iris_palsample as ip
    assert ip.budget("Front-facing.\n\nCrisp hard-edged shading, a palette of at most 8 colours.") == 8
    assert ip.budget("Soft smooth shading, a rich palette.") == 64
    assert ip.budget("a red dinosaur") == ip.N_COLORS
    lab = torch.zeros(1, 8, 8, 3)
    for j in range(5):  # five flat colours: the residual is 0 from the first k that covers them
        lab[0, :, j:, 0] = j / 4
    assert ip.fit_tol(lab, 1e-4).shape[1] == 6


def test_potts_merges_close_shades_and_keeps_a_checker():
    """A block whose shade flickers to a near-identical one on a tenth of its pixels flattens (a
    50/50 start only halves its edges: ICM stops at straight walls between domains); a checker
    dither between two distinct colours, beside it, survives."""
    g = torch.Generator().manual_seed(0)
    a, b = oklab(torch.tensor([0.2, 0.2, 0.2])), oklab(torch.tensor([0.22, 0.2, 0.2]))
    lab = torch.where(torch.rand(8, 8, 1, generator=g) < 0.9, a, b)
    dark, light = oklab(torch.tensor([-0.8] * 3)), oklab(torch.tensor([0.8] * 3))
    chk = torch.where(((torch.arange(8)[:, None] + torch.arange(8)) % 2 == 1)[..., None], light, dark)
    out = potts(torch.cat([lab, chk], 1), 0.006, 0.003)
    assert (out[:, :8] == a).all()
    assert torch.equal(out[1:-1, 9:-1], chk[1:-1, 1:-1])


def test_potts_dither_holds_a_close_checker_and_still_flattens_flicker():
    """A checker between two near shades is erased by the smoothness term; dither=True keeps it,
    and an isolated flicker pixel (no checker around it) still flattens."""
    a, b = oklab(torch.tensor([0.2, 0.2, 0.2])), oklab(torch.tensor([0.22, 0.2, 0.2]))
    chk = torch.where(((torch.arange(8)[:, None] + torch.arange(8)) % 2 == 1)[..., None], b, a)
    flat = a.expand(8, 8, 3).clone()
    flat[4, 4] = b
    lab = torch.cat([chk, flat], 1)
    assert not torch.equal(potts(lab, 0.006, 0.003)[:, :8], chk)
    out = potts(lab, 0.006, 0.003, dither=True)
    assert torch.equal(out[:, :8], chk) and (out[:, 9:] == a).all()


def test_fdg_is_plain_guidance_at_equal_weights_and_splits_the_bands():
    g = torch.Generator().manual_seed(0)
    d = torch.randn(1, 3, 32, 32, generator=g)
    assert torch.allclose(fdg(d, 1.0, 1.0, 2.0), d, atol=1e-5)
    flat = torch.ones(1, 3, 32, 32)  # all low band: hi does not touch it
    assert torch.allclose(fdg(flat, 0.5, 4.0, 2.0)[..., 8:-8, 8:-8], 0.5 * flat[..., 8:-8, 8:-8], atol=1e-4)


@pytest.mark.parametrize("tail", [(8,), (3, 4)])  # (3, 4): Iris's per-layer caption rows
def test_cads_leaves_low_t_alone_and_keeps_token_statistics(tail):
    g = torch.Generator().manual_seed(0)
    e = 3 + 2 * torch.randn(2, 10, *tail, generator=g)
    msk = torch.ones(2, 10)
    msk[1, 6:] = 0
    e[1, 6:] = 0  # padding, which the statistics must not read
    assert torch.equal(cads(e, msk, 0.5, g, 0.6, 0.9, 0.25), e)
    for t in (0.75, 0.95):
        out = cads(e, msk, t, g, 0.6, 0.9, 0.25)
        assert not torch.allclose(out, e)
        v = out[1, :6]
        assert abs(v.mean() - e[1, :6].mean()) < 1e-4 and abs(v.std(unbiased=False) - e[1, :6].std(unbiased=False)) < 1e-4


def test_apg_drops_the_part_of_the_delta_along_the_captions_x0():
    torch.manual_seed(0)
    c, g, xt = torch.randn(3, 2, 3, 8, 8).unbind(0)
    t = torch.tensor([0.3, 0.8])
    assert torch.allclose(apg(c, g, xt, t, 1.0), g, atol=1e-5)
    x0 = (xt - t.view(-1, 1, 1, 1) * c).flatten(1)
    d0 = (apg(c, g, xt, t, 0.0) - c).flatten(1)
    assert torch.allclose((d0 * x0).sum(1), torch.zeros(2), atol=1e-4)
    gain = c + 0.5 * (xt - t.view(-1, 1, 1, 1) * c)  # a delta that is all gain on x0
    assert torch.allclose(apg(c, gain, xt, t, 0.0), c, atol=1e-5)


def test_rollout_is_the_deploy_draw_and_carries_gradient():
    # DUO's ADT_DEPLOY fakes come from Projected.rollout; it must equal FlowDPMSolver.sample's draw, and still backprop
    from iris3b.flow.solver import FlowDPMSolver

    from probes.iris_palsample import K, make_solver
    w = (torch.randn(3, 3, generator=torch.Generator().manual_seed(0)) * 0.3).requires_grad_(True)

    def fn(x, tm, c):
        return torch.einsum("ij,bjhw->bihw", w, x) * (tm.view(-1, 1, 1, 1) / 1000) + c.view(-1, 1, 1, 1) * 0.1
    z = torch.randn(1, 3, 12 * K, 8 * K, generator=torch.Generator().manual_seed(1))
    c, u = torch.ones(1), torch.zeros(1)
    with torch.no_grad():
        old = FlowDPMSolver.sample(make_solver(fn, "pal", n=8), z, c, u, steps=25, shift=4.0)
    new = make_solver(fn, "pal", n=8).rollout(z, c, u, 25, 4.0)
    assert (new - old).abs().max() < 1e-5
    new.sum().backward()
    assert w.grad.abs().sum() > 0


def test_given_palette_takes_the_rollouts_gradient():
    # PAL_HEAD: the critics reach the palette head only through the given palette the rollout projects onto
    from probes.iris_palsample import K, make_solver
    pal = (torch.rand(1, 6, 3, generator=torch.Generator().manual_seed(2)) * 1.6 - 0.8).requires_grad_(True)

    def fn(x, tm, c):
        return x * (tm.view(-1, 1, 1, 1) / 1000)
    z = torch.randn(1, 3, 4 * K, 4 * K, generator=torch.Generator().manual_seed(1))
    out = make_solver(fn, "given", pal, n=6).rollout(z, torch.ones(1), torch.zeros(1), 25, 4.0)
    out.sum().backward()
    assert pal.grad is not None and pal.grad.abs().sum() > 0


def test_pick_takes_distinct_nearest_candidates_with_gradient():
    from probes.iris_palsample import pick
    given = torch.tensor([[[0.5, 0.0, 0.0], [0.6, 0.2, 0.1], [0.2, 0.0, 0.0], [0.6, -0.1, 0.1]]]).requires_grad_(True)
    own = torch.tensor([[[0.62, 0.19, 0.1], [0.61, 0.18, 0.1]]])  # both nearest the red: one gets it, one the next
    out = pick(own, given)
    assert torch.allclose(out[0, 0], given[0, 1]) or torch.allclose(out[0, 1], given[0, 1])
    assert len({tuple(r.tolist()) for r in out[0]}) == 2
    out.sum().backward()
    assert given.grad[0, 2].abs().sum() == 0 and given.grad[0, 1].abs().sum() > 0


def test_twins_merges_near_colours_into_commonest():
    import numpy as np
    from probes.iris_palsample import twins
    im = np.zeros((4, 4, 3), np.uint8)
    im[:] = (100, 100, 100)
    im[0, 0] = (101, 100, 100)          # twin of the commonest: merged into it
    im[3, 3] = (200, 30, 30)            # far: kept
    out = twins(im, 3)
    assert (out[0, 0] == 100).all() and tuple(out[3, 3]) == (200, 30, 30)
    assert len(np.unique(out.reshape(-1, 3), axis=0)) == 2


def test_given_refine_repick_follows_the_drawing_within_the_candidates(monkeypatch):
    # GIVEN_REFINE=repick: a colour the drawing gains after T_FIT is re-chosen from the head's candidates
    from probes import iris_palsample as ip
    monkeypatch.setattr(ip, "GIVEN_REFINE", "repick")
    cand = torch.rand(1, 32, 3, generator=torch.Generator().manual_seed(3)) * 1.6 - 0.8
    sol = ip.make_solver(None, "given", cand, n=2)
    x0 = torch.full((1, 3, 4 * ip.K, 4 * ip.K), -0.5)
    x0[..., :2 * ip.K, :] = 0.5
    sol.project(x0, torch.tensor(ip.T_FIT))
    first = sol.pal.clone()
    x0[..., :, :2 * ip.K] = cand[0, 7].view(3, 1, 1)  # a new detail in a candidate's colour
    sol.project(x0, torch.tensor((ip.T_FIT + ip.T_FREEZE) / 2))
    lab = ip.oklab(cand, 1e-6)[0]
    assert not torch.allclose(first, sol.pal)
    assert all(torch.cdist(c[None], lab).min() < 1e-3 for c in sol.pal[0])
    assert torch.cdist(lab[7][None], sol.pal[0]).min() < 1e-3


def test_given_refine_lloyd_moves_the_palette_and_keeps_the_heads_gradient(monkeypatch):
    # GIVEN_REFINE=lloyd in a DUO rollout: the colours move to the drawing, and the head still gets the critics' pull
    from probes import iris_palsample as ip
    monkeypatch.setattr(ip, "GIVEN_REFINE", "lloyd")
    head = (torch.rand(1, 2, 3, generator=torch.Generator().manual_seed(3)) * 1.6 - 0.8).requires_grad_()
    sol = ip.make_solver(None, "given", head, n=2)
    x0 = torch.full((1, 3, 4 * ip.K, 4 * ip.K), -0.5)
    x0[..., :2 * ip.K, :] = 0.5
    sol.project(x0, torch.tensor(ip.T_FIT))
    first = sol.pal.detach().clone()
    sol.project(x0 + 0.1, torch.tensor((ip.T_FIT + ip.T_FREEZE) / 2))
    assert not torch.allclose(first, sol.pal.detach())
    sol.pal.sum().backward()
    assert head.grad is not None and head.grad.abs().sum() > 0
