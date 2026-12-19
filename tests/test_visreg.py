"""Entry 78: the cache round-trips, the views keep the medium's rule, the loss
tells collapse from a Gaussian."""
import numpy as np
import pytest
from PIL import Image

from pad import viscache


def _sprite(tmp_path, alpha=True, n=12, side=40, seed=0):
    rng = np.random.default_rng(seed)
    pal = rng.integers(0, 256, (n, 4), np.uint8)
    pal[:, 3] = 255
    a = pal[rng.integers(0, n, (side, side))]
    if alpha:
        a[:5] = 0
        a[:5, :, :3] = 77            # junk RGB under alpha 0
        a[10, 10, 3] = 128           # a semi-transparent glow
    p = tmp_path / "s.png"
    Image.fromarray(a, "RGBA").save(p)
    return p, a


def _colours(a):
    return set(map(tuple, a.reshape(-1, 4)))


def _decoded(p):
    frame, h, w, n, _ = viscache.encode(p)
    raw = np.frombuffer(frame, np.uint8)
    pal = raw[:n * 4].reshape(n, 4)
    return raw[n * 4:].view(np.uint8 if n <= 256 else np.uint16).reshape(h, w), pal


def test_encode_zeroes_junk_and_round_trips(tmp_path):
    p, a = _sprite(tmp_path)
    idx, pal = _decoded(p)
    want = a.copy()
    want[want[..., 3] == 0] = 0
    assert (pal[idx] == want).all()


def test_views_keep_the_palette(tmp_path):
    """With every palette op off, every view pixel is an input colour or alpha 0.
    With them on, each view has at most one colour per input entry plus a flatten
    background: palette edits, never new pixels."""
    p, a = _sprite(tmp_path)
    idx, pal = _decoded(p)
    have = _colours(pal) | {(0, 0, 0, 0)}
    rng = np.random.default_rng(1)
    for _ in range(40):
        g, loc = viscache.views(idx, pal, None, rng)
        assert g.shape == (2, 128, 128, 4) and loc.shape == (6, 64, 64, 4)
        assert _colours(g[0]) <= have            # G1 is never augmented
        for v in [*g[1:], *loc]:
            assert len(_colours(v)) <= len(pal) + 2
            assert not (v[..., 3] == 0).any() or (v[v[..., 3] == 0] == 0).all()


def test_geometry_alone_invents_nothing(tmp_path, monkeypatch):
    p, _ = _sprite(tmp_path, side=300)            # > G: exercises the random-phase shrink
    idx, pal = _decoded(p)
    for f in ("recolour", "merge", "flatten"):
        monkeypatch.setattr(viscache, f, lambda q, *a: q)
    have = _colours(pal) | {(0, 0, 0, 0)}
    rng = np.random.default_rng(2)
    for _ in range(20):
        g, loc = viscache.views(idx, pal, None, rng)
        assert all(_colours(v) <= have for v in [*g, *loc])


def test_recolour_keeps_order_and_count():
    rng = np.random.default_rng(3)
    pal = np.zeros((30, 4), np.uint8)
    pal[:, :3] = np.linspace(10, 240, 30)[:, None].astype(np.uint8)   # one ramp
    pal[:, 3] = 255
    lab = viscache.to_lab(pal[:, :3].astype(float))[:, 0]
    for _ in range(50):
        out = viscache.recolour(pal, rng)
        got = viscache.to_lab(out[:, :3].astype(float))[:, 0]
        assert (np.diff(got[np.argsort(lab)]) >= 0).all()
        assert len(np.unique(out.view(np.uint32))) == 30


def test_oklab_round_trips():
    rgb = np.random.default_rng(4).integers(0, 256, (500, 3)).astype(np.uint8)
    assert (viscache.to_rgb(viscache.to_lab(rgb.astype(float))) == rgb).all()


def test_flatten_blends_like_a_browser():
    pal = np.array([[200, 100, 0, 128], [9, 9, 9, 0], [5, 6, 7, 255]], np.uint8)
    rng = np.random.default_rng(0)
    for _ in range(20):
        out = viscache.flatten(pal, rng)
        assert (out[:, 3] == 255).all() and (out[2] == pal[2]).all()
        bg = out[1, :3].astype(float)                # alpha 0 -> the background, not 9,9,9
        assert np.allclose(out[0, :3], np.rint(pal[0, :3].astype(float) * 128 / 255 + bg * 127 / 255), atol=1)


def test_key_clears_the_border_colour():
    a = np.zeros((20, 20), np.uint8)
    a[5:15, 5:15] = 1
    out = viscache.key(a, 7)
    assert (out[0] == 7).all() and (out[5:15, 5:15] == 1).all()


def test_visreg_loss_punishes_collapse():
    torch = pytest.importorskip("torch")
    from pad import visreg
    torch.manual_seed(0)
    gauss = torch.randn(8, 256, 64)
    same = gauss[:1].expand(8, -1, -1)
    collapsed = torch.zeros(8, 256, 64) + 0.01 * torch.randn(8, 256, 64)
    lg, pg = visreg.visreg(gauss, 0.6, slices=256)
    lc, _ = visreg.visreg(collapsed, 0.6, slices=256)
    ls, ps = visreg.visreg(same, 0.6, slices=256)
    assert lc > lg and ps["pred"] < 1e-9 and pg["shape"] < 0.05


def test_net_shapes_on_cpu():
    torch = pytest.importorskip("torch")
    from pad import visreg
    m = visreg.net(ckpt=False).eval()
    with torch.no_grad():
        v, z = m(torch.randint(0, 256, (2, 128, 128, 4), dtype=torch.uint8))
        _, zl = m(torch.randint(0, 256, (3, 64, 64, 4), dtype=torch.uint8), keep=0.75)
    assert v.shape == (2, visreg.DIM) and z.shape == (2, visreg.PROJ) and zl.shape == (3, visreg.PROJ)
