import math

import numpy as np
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


@pytest.mark.parametrize("route", [0.0, 0.5])
def test_repa_features_line_up_with_the_encoder_grid(tiny, route):
    tiny.setattr(s, "TEXT", "tokens")
    tiny.setattr(s, "REPA_AT", 3)  # inside TREAD's routed span (2 .. DEPTH-4) when route is on
    torch.manual_seed(0)
    net = s.build(enc_dim=16)
    z, t = torch.randn(2, 3, 64, 96), torch.rand(2)
    m = torch.zeros(2, 1, 64, 96)
    m[..., :32, :] = 1  # the bottom half is padding
    y, ym = torch.randn(2, 5, s.TXT_DIM), torch.ones(2, 5, dtype=torch.bool)
    out, (feat, idx) = net(z, m, t, y, ym, route=route, want=True)
    n = 8 * 12
    assert out.shape == (2, 3, 64, 96)
    assert feat.shape == (2, n // 2 if route else n, 16) and (idx is None) == (not route)
    h = torch.randn(2, n, 16)
    full = h.gather(1, idx[..., None].expand(-1, -1, 16)) if route else h
    assert s.repa_cos(full, idx, h, m) == pytest.approx(1.0, abs=1e-5)  # its own target, gathered the same way
    pad = torch.zeros(2, n, 16)
    pad[:, : n // 2] = h[:, : n // 2]  # matches only inside the picture: the padding's tokens must not count
    pad[:, n // 2:] = -h[:, n // 2:]
    got = pad.gather(1, idx[..., None].expand(-1, -1, 16)) if route else pad
    assert s.repa_cos(got, idx, h, m) == pytest.approx(1.0, abs=1e-5)


def test_schedule_shifts_by_picture_size(monkeypatch):
    monkeypatch.setattr(s, "T_MU", 0.0)
    monkeypatch.setattr(s, "T_SIZE", 0.5)
    at_ref = s.schedule(10, 100, 100, "cpu")
    assert torch.allclose(at_ref, torch.linspace(1, 0, 11))  # T_REF's side is the unshifted schedule
    big = s.schedule(10, 400, 400, "cpu")
    assert big[0] == 1 and big[-1] == 0
    logit = lambda t: torch.log(t / (1 - t))  # noqa: E731
    assert torch.allclose(logit(big[1:-1]) - logit(at_ref[1:-1]), torch.full((9,), 0.5 * math.log(4)), atol=1e-4)


def test_big_picture_is_one_stated_crop(tmp_path):
    from PIL import Image
    a = np.random.default_rng(0).integers(0, 255, (40, 700, 3), dtype=np.uint8)
    Image.fromarray(a).save(tmp_path / "wide.png")
    i, crop_px, cap, _st, crop = s._decode((7, str(tmp_path / "wide.png"), "a wide town"))
    h, w, top, left = crop
    assert crop_px.shape == (40, s.MAX_SIDE, 3) and (h, w, top) == (40, 700, 0) and 0 <= left <= 700 - s.MAX_SIDE
    assert (crop_px == a[:, left:left + s.MAX_SIDE]).all()  # cut on the native grid, never resampled
    assert s._decode((7, str(tmp_path / "wide.png"), ""))[4] == crop  # the offset is the id's, so a rebuild agrees
    assert s.size_text(crop_px, crop) == f" A {s.MAX_SIDE}x40 crop at x {left}, y 0 of a picture drawn at 700x40 pixels."
    Image.fromarray(a[:, :s.MAX_SIDE]).save(tmp_path / "small.png")
    assert s._decode((7, str(tmp_path / "small.png"), ""))[4] is None


def test_look_puts_each_generation_over_its_real_at_one_integer_scale(monkeypatch, tmp_path):
    from PIL import Image
    reals = [np.full((128, 64, 3), 200, np.uint8), np.full((496, 496, 3), 100, np.uint8)]
    monkeypatch.setattr(s, "generate", lambda net, jobs, dev: [np.zeros(j[1] + (3,), np.uint8) for j in jobs])
    s.look(None, [(a, (None, None)) for a in reals], "cpu", str(tmp_path / "evals/000300.png"))
    g = np.asarray(Image.open(tmp_path / "evals/000300.png"))
    assert g.shape == (2 * 496, 2 * 496, 3)  # cells sized by the biggest tile, which 256 px does not enlarge
    assert (g[:256, :128] == 0).all() and (g[496:496 + 256, :128] == 200).all()  # 128 px enlarged 2x, real below
    assert (g[256:496, :128] == 32).all()  # padding, never a resample
