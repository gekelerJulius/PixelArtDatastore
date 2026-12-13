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
    assert g.shape == (2 * 512, 2 * 512, 3)  # 128 px enlarged 4x sets the cell; 496 px stays 1x
    assert (g[:512, :256] == 0).all() and (g[512:, :256] == 200).all()  # generated, its real below
    assert (g[496:512, 512:] == 32).all()  # padding, never a resample


def test_backdrop_is_a_named_key_and_a_pinhole_takes_its_neighbour(tmp_path):
    from PIL import Image
    a = np.zeros((20, 20, 4), np.uint8)
    a[5:15, 5:15] = (255, 0, 0, 255)
    a[10, 10] = (0, 255, 0, 0)  # an unpainted pixel inside the figure, junk under its alpha
    rgb, cap, keyed = s.composite(Image.fromarray(a), "a red block")
    assert keyed and cap == "a red block Transparent background, shown as flat magenta."
    assert (rgb[0, 0] == (255, 0, 255)).all() and (rgb[10, 10] == (255, 0, 0)).all()
    rgb, cap, keyed = s.composite(Image.fromarray(a), "a red block on a black background")
    assert not keyed and cap.endswith("black background") and (rgb[0, 0] == 0).all()
    full = a.copy()
    full[..., 3] = 255
    full[10, 10, 3] = 0
    rgb, cap, keyed = s.composite(Image.fromarray(full), "a scene")  # a pinhole in an opaque picture names nothing
    assert not keyed and cap == "a scene" and (rgb[10, 10] == (255, 0, 0)).all()
    Image.fromarray(a).save(tmp_path / "cut.png")
    assert s._decode((7, str(tmp_path / "cut.png"), "a red block"))[3][1] == 1  # the key is not a palette colour


def test_text_cache_reencodes_a_row_whose_words_changed(monkeypatch, tmp_path):
    import transformers

    class Tok:
        def __call__(self, cs, **kw):
            n = max(len(c.split()) for c in cs)
            ids = torch.tensor([[0] * (n - len(c.split())) + [sum(map(ord, w)) for w in c.split()] for c in cs])
            return transformers.BatchEncoding({"input_ids": ids, "attention_mask": ids > 0})

    class Enc(torch.nn.Module):
        def forward(self, input_ids, attention_mask, output_hidden_states):
            h = torch.sin(input_ids[..., None].float() * torch.arange(1, s.TXT_DIM + 1))
            return transformers.modeling_outputs.BaseModelOutput(hidden_states=[h] * 30)

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tok())
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", lambda *a, **k: Enc())
    s.text_cache(["a b", "c d e", "f"], str(tmp_path / "t"))
    caps = ["a b", "c x", "f", "g h"]
    got, off = s.text_cache(caps, str(tmp_path / "t"))
    want, woff = s.text_cache(caps, str(tmp_path / "fresh"))
    assert (off == woff).all() and (np.asarray(got) == np.asarray(want)).all() and list(off) == [0, 2, 4, 5, 7]


def test_generate_hands_the_steps_at_or_below_tau_to_lo():
    seen = []

    def fake(name):
        def net(z, m, t, y, ym):
            seen.append((name, float(t[0])))
            return torch.zeros_like(z)
        return net
    y = torch.zeros(1, 3, s.TXT_DIM)
    s.generate(fake("hi"), [((32, 32), (32, 32), y, torch.ones(1, 3, dtype=torch.bool))], "cpu", steps=10,
               lo=fake("lo"), tau=0.5)
    assert all((n == "hi") == (t > 0.5) for n, t in seen) and {n for n, _ in seen} == {"hi", "lo"}


def test_generate_autoguidance_extrapolates_from_the_guide():
    """x = guide + cfg * (net - guide), each conditional: net 0.1 and guide 0.0 at cfg 3 give 0.3 on every step."""
    def const(c, cond_only=True):
        def net(z, m, t, y, ym):
            assert not cond_only or (z.shape[0] == 1 and ym.all())  # conditional only, no doubled batch
            return torch.full_like(z, c)
        return net
    y = torch.zeros(1, 3, s.TXT_DIM)
    a = s.generate(const(0.1), [((16, 16), (16, 16), y, torch.ones(1, 3, dtype=torch.bool))], "cpu", steps=2,
                   cfg=3.0, guide=const(0.0))
    b = s.generate(const(0.3, False), [((16, 16), (16, 16), y, torch.ones(1, 3, dtype=torch.bool))], "cpu", steps=2, cfg=1.0)
    assert (a[0] == b[0]).all()



def test_cool_shapes(monkeypatch):
    from probes import student
    monkeypatch.setattr(student, "TRAIN_S", 1000.0)
    monkeypatch.setattr(student, "COOL_S", 400.0)
    assert student.cool(500) == 1.0 and student.cool(1000) == 0.0
    assert abs(student.cool(800) - 0.5) < 1e-9
    monkeypatch.setattr(student, "COOL_SQRT", True)
    assert student.cool(600) == 1.0 and abs(student.cool(700) - 0.5) < 1e-9 and student.cool(1000) == 0.0
    monkeypatch.setattr(student, "COOL_S", 0.0)
    assert student.cool(1000) == 1.0


def test_rewarm(monkeypatch):
    from probes import student
    assert student.rewarm(10, 0) == 1.0
    monkeypatch.setattr(student, "REWARM_S", 100.0)
    assert student.rewarm(500, 500) < 0.01 and abs(student.rewarm(550, 500) - 0.501) < 1e-9 and student.rewarm(900, 500) == 1.0


def test_unroll_is_euler_with_the_gradient_at_step_k_only():
    import torch
    from probes import student
    w = torch.tensor(0.5, requires_grad=True)
    ts = torch.tensor([1.0, 0.6, 0.3, 0.0])

    def f(z, t):
        return w * z
    z0 = torch.ones(1)
    out = student.unroll(f, z0, ts, 1)
    z = z0.clone()
    for t0, t1 in zip(ts[:-1], ts[1:]):
        z = z + (t1 - t0) * (z - 0.5 * z) / t0
    assert torch.allclose(out, z)
    out.sum().backward()
    zk = z0 + (ts[1] - ts[0]) * (z0 - 0.5 * z0) / ts[0]  # the input step 1 saw
    assert torch.allclose(w.grad, (ts[1] - ts[2]) / ts[1] * zk)


def test_reg_token_predicts_its_cls_resumes_a_plain_checkpoint_and_samples(tiny):
    tiny.setattr(s, "TEXT", "tokens")
    torch.manual_seed(0)
    plain = s.build(enc_dim=16)
    tiny.setattr(s, "REG", 1)
    net = s.build(enc_dim=16)
    missing, unexpected = net.load_state_dict(plain.state_dict(), strict=False)
    assert unexpected == [] and missing and all(k.startswith("reg_") for k in missing)
    n_plain = len(list(plain.parameters()))
    assert all(a is b for a, b in zip(list(net.parameters())[:n_plain],
                                      [p for k, p in net.named_parameters() if not k.startswith("reg_")]))
    for p in net.parameters():
        p.data += 0.02 * torch.randn_like(p)
    z, m, t = torch.randn(2, 3, 32, 48), torch.ones(2, 1, 32, 48), torch.rand(2)
    y, ym = torch.randn(2, 4, s.TXT_DIM), torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    zc = torch.randn(2, 16)
    a = net(z, m, t, y, ym, zc=zc)
    assert net.reg_pred.shape == (2, 16)
    assert not torch.allclose(a, net(z, m, t, y, ym, zc=zc + 1))  # the image reads the token
    y2 = y.clone()
    y2[0, 2:] = 9.0  # behind the mask: the token sits after the null, not among the pads
    assert torch.allclose(a[:1], net(z, m, t, y2, ym, zc=zc)[:1], atol=1e-5)
    opts = s.optimizer(net)
    assert sum(len(g["params"]) for o in opts for g in o.param_groups) == len(list(net.parameters()))
    assert {id(p) for p in opts[-1].param_groups[0]["params"]} == {id(p) for k, p in net.named_parameters() if k.startswith("reg_")}
    ims = s.generate(net, [((32, 32), (32, 24), y[:1], ym[:1])], "cpu", steps=3)
    assert ims[0].shape == (32, 24, 3)


def test_mirror_keeps_the_picture_at_the_origin():
    v = torch.arange(2 * 8, dtype=torch.float).reshape(2, 1, 1, 8)
    out = s.mirror(v, torch.tensor([5, 5]), torch.tensor([True, False]))
    assert out[0, 0, 0].tolist() == [4, 3, 2, 1, 0, 7, 6, 5]  # picture mirrored in place, padding stays right
    assert torch.equal(out[1], v[1])


def test_generate_ends_on_the_last_x_prediction():
    # 50 steps on 32 px end at t ~0.01; the old t0.clamp(min=0.05) left ~4/5 of that step's noise in the picture
    def net(z, m, t, y, ym):
        return torch.full_like(z, 0.3)
    y = torch.zeros(1, 3, s.TXT_DIM)
    out = s.generate(net, [((32, 32), (32, 32), y, torch.ones(1, 3, dtype=torch.bool))], "cpu", steps=50)[0]
    assert (out == round(1.3 * 127.5)).all()


def test_generate_from_a_start_runs_only_below_t_start_and_sees_the_picture():
    """The two-stage draw's second half: the first step is at t_start, on z = (1-t) x0 + t noise."""
    seen = []
    x0 = np.full((32, 32, 3), 200, np.uint8)

    def net(z, m, t, y, ym):
        seen.append(float(t[0]))
        return torch.full_like(z, 200 / 127.5 - 1)  # predicts the start picture
    y = torch.zeros(1, 3, s.TXT_DIM)
    out = s.generate(net, [((32, 32), (32, 32), y, torch.ones(1, 3, dtype=torch.bool))], "cpu", steps=20,
                     start=[x0], t_start=0.6)[0]
    assert seen[0] == pytest.approx(0.6) and all(t < 0.6 for t in seen[1:]) and len(seen) < 20
    assert (out == 200).all()


def test_generate_dg_is_a_no_op_at_weight_zero_and_steers_above_it(tiny, tmp_path):
    from probes import dg
    tiny.setattr(s, "TEXT", "tokens")
    torch.manual_seed(0)
    net = s.build().eval()
    for p in net.parameters():
        p.data += 0.02 * torch.randn_like(p)
    np.savez(tmp_path / "h.npz", ts=np.array([0.3, 0.9]), w=np.random.default_rng(0).standard_normal((2, s.DIM)).astype(np.float32),
             b=np.zeros(2, np.float32))
    head = dg.Head(str(tmp_path / "h.npz"), "cpu")
    job = [((32, 32), (24, 32), torch.randn(1, 3, s.TXT_DIM), torch.ones(1, 3, dtype=torch.bool))]
    plain = s.generate(net, job, "cpu", steps=6)[0]
    assert (s.generate(net, job, "cpu", steps=6, dg=(head, 0.0))[0] == plain).all()
    assert (s.generate(net, job, "cpu", steps=6, dg=(head, 5.0))[0] != plain).any()


def test_noise_scale_recovers_signal_and_noise():
    rng = np.random.default_rng(0)
    G, sd, k, d = np.full(400, 0.05), 0.3, 64, 400
    gs = G + sd * rng.standard_normal((k, d))
    g2, tr = s.noise_scale([float(g @ g) for g in gs], float(gs.mean(0) @ gs.mean(0)), k)
    assert abs(g2 - G @ G) < 0.25 * G @ G and abs(tr - sd ** 2 * d) < 0.1 * sd ** 2 * d


def test_snap_leaves_at_most_n_colours_of_the_picture():
    torch.manual_seed(0)
    x = torch.rand(3, 24, 40) * 2 - 1
    out = s.snap(x, 6)
    assert out.shape == x.shape and not out.requires_grad
    assert torch.unique(out.flatten(1), dim=1).shape[1] <= 6
    assert out.min() >= -1.01 and out.max() <= 1.01


def test_duo_effort_full_at_chance_and_nothing_once_sure():
    from probes.student import duo_effort
    assert duo_effort(0.4) == duo_effort(0.5) == 1.0
    assert duo_effort(0.95) == duo_effort(1.0) == 0.0
    # steep from chance to 0.6, shallow to 0.85, steep again to 0.95
    assert (duo_effort(0.5) - duo_effort(0.6)) / 0.1 > 2 * (duo_effort(0.6) - duo_effort(0.85)) / 0.25
    assert (duo_effort(0.85) - duo_effort(0.95)) / 0.1 > 2 * (duo_effort(0.6) - duo_effort(0.85)) / 0.25
