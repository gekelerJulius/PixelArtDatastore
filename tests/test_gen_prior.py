import numpy as np
import torch

from pad.gen import prior as P


def test_redraw_fills_only_the_hidden():
    torch.manual_seed(0)
    net = P.scene_net().eval()
    b = 3
    pal = torch.randint(0, P.NK + 1, (b, P.NS))
    cells = torch.randint(0, P.PK, (b, P.NCELL))
    cells[:, :16] = P.PK  # outside
    hide = torch.rand(b, P.NS + P.NCELL) < 0.5
    hide[0] = False
    geo, c, keep = torch.rand(b, 4), torch.randn(b, 1152), torch.tensor([True, False, True])
    p2, c2 = P.redraw(net, pal, cells, hide, geo, c, keep, steps=8)
    assert (p2[~hide[:, :P.NS]] == pal[~hide[:, :P.NS]]).all() and (p2 <= P.NK).all()
    assert (c2[:, :16] == P.PK).all(), "outside cells stay outside, hidden or not"
    inside = hide[:, P.NS:] & (cells != P.PK)
    assert (c2[~inside] == cells[~inside]).all() and (c2[inside] < P.PK).all()


def test_captions_compose_missing_row_is_null(tmp_path):
    np.savez(tmp_path / "c.npz", rows=np.array([3, 7]), vecs=np.eye(4, 1152, dtype=np.float16), seg=np.array([0, 1, 2, 3]),
             part=np.array([0, 5, 1, 5]), off=np.array([0, 2, 4]))
    c, has = P.Captions(tmp_path / "c.npz").compose(np.array([7, 5, 3]), np.random.default_rng(0))
    assert has.tolist() == [True, False, True] and (c[1] == 0).all()
    assert np.allclose(np.linalg.norm(c[[0, 2]], axis=1), 1) and c[2, 1] > 0, "style (part 5) is always kept"
