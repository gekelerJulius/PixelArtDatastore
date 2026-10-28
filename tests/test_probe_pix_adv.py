import pickle

import numpy as np
import torch

from probes import pix_adv as pa
from probes import pix_render as pr


def _scene(rng, h=12, w=14, n=4):
    torch.manual_seed(0)
    m = pr.net(8).eval()
    soft = torch.randn(1, 3, h, w) * 0.1
    pal = torch.randn(1, n, 3) * 0.2
    return m, soft, pal


def test_record_does_not_change_the_draw():
    m, soft, pal = _scene(np.random.default_rng(0))
    rec = []
    a = pr.render(m, soft, pal, rounds=5, temp=0.3, seed=3)
    b = pr.render(m, soft, pal, rounds=5, temp=0.3, seed=3, record=rec)
    assert torch.equal(a, b) and len(rec) == 5
    # every pixel is committed by exactly one round
    assert torch.equal(sum(r[2].long() for r in rec), torch.ones_like(a))


def test_replay_gradient_is_the_straight_through_gradient_of_the_draw():
    """All rounds replayed (sub = rounds) must equal autograd through the composed ST image, for the renderer's
    weights and for the palette as the renderer's input."""
    m, soft, pal = _scene(np.random.default_rng(0))
    rec = []
    idx = pr.render(m, soft, pal, rounds=4, temp=0.3, seed=1, record=rec)
    g = torch.randn(1, 3, *idx.shape[1:])

    pl = pal.clone().requires_grad_(True)
    m.zero_grad()
    pa.replay_grad(m, soft, pl, rec, g, 0.3, 4, np.random.default_rng(0))
    mine = [p.grad.clone() for p in m.parameters()], pl.grad.clone()

    pl2 = pal.clone().requires_grad_(True)
    m.zero_grad()
    hard = torch.gather(pal, 1, idx.reshape(1, -1, 1).expand(-1, -1, 3)).reshape(1, *idx.shape[1:], 3).permute(0, 3, 1, 2)
    img = hard.clone()
    for rev, mask, new in rec:
        col = torch.einsum("bnhw,bnc->bchw", torch.softmax(m(soft, pl2, rev, mask) / 0.3, 1), pal)
        img = img + new[:, None] * (col - col.detach())
    (img * g).sum().backward()
    assert torch.allclose(img, hard, atol=1e-6)  # ST: the forward value is the drawn image
    for a, b in zip(mine[0], [p.grad for p in m.parameters()]):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)
    assert torch.allclose(mine[1], pl2.grad, atol=1e-5, rtol=1e-4)


def test_replay_subsample_is_unbiased_over_rounds():
    m, soft, pal = _scene(np.random.default_rng(0))
    rec = []
    pr.render(m, soft, pal, rounds=4, temp=0.3, seed=1, record=rec)
    g = torch.randn(1, 3, 12, 14)
    w = next(m.parameters())

    def grad(sub, seed):
        m.zero_grad()
        pa.replay_grad(m, soft, pal, rec, g, 0.3, sub, np.random.default_rng(seed))
        return w.grad.clone()
    full = grad(4, 0)
    mean = torch.stack([grad(2, s) for s in range(400)]).mean(0)
    assert (mean - full).norm() < 0.1 * full.norm()


def test_mmd_reads_a_shift_and_not_a_resample():
    rng = np.random.default_rng(0)
    a = pa.unit(torch.from_numpy(rng.normal(size=(256, 1152))).float())
    b = pa.unit(torch.from_numpy(rng.normal(size=(256, 1152))).float())
    c = pa.unit(torch.from_numpy(rng.normal(size=(256, 1152)) + 0.5).float())
    same, shifted = pa.mmd(a, b).item(), pa.mmd(c, b).item()
    assert abs(same) < 0.1 * shifted
    assert shifted > 0.01  # on the scale of the sig loss, not 1e-4: the term has to carry a gradient


def test_palette_head_starts_as_the_identity_and_chamfer_is_zero_on_equal_palettes():
    rng = np.random.default_rng(0)
    soft = torch.from_numpy(rng.normal(size=(20, 20, 3)) * 0.2).float()
    head = pa.pal_head()
    p0 = pa.palette(None, soft, 6)
    p1 = pa.palette(head, soft, 6)
    assert p1.shape == (1, 6, 3) and torch.allclose(p0, p1)
    assert pa.chamfer(p0[0], p0[0].flip(0)).item() < 1e-10
    assert pa.chamfer(p0[0], p0[0] + 0.1).item() > 0


def test_prep_is_an_integer_nearest_enlargement_to_384():
    x = torch.rand(192, 192, 3) * 2 - 1
    up = x.permute(2, 0, 1)[None].repeat_interleave(2, 2).repeat_interleave(2, 3)
    assert torch.allclose(pa.Sig.prep(x), up, atol=1e-5)  # 2x NEAREST lands on 384: the squash has nothing to do
    assert pa.Sig.prep(torch.rand(150, 100, 3)).shape == (1, 3, 384, 384)  # 3x to 450 x 300, then squashed


class _Sig:
    """SigLIP's stand-in: a fixed random projection of pooled colour statistics, differentiable."""

    def __init__(self, dev):
        g = torch.Generator().manual_seed(0)
        self.w = torch.randn(len(pa.LAYERS) + 1, 6, 16, generator=g)

    def feats(self, xs):
        s = torch.stack([torch.cat([x.reshape(-1, 3).mean(0), x.reshape(-1, 3).std(0)]) for x in xs])
        return torch.einsum("bi,lio->blo", s, self.w)


def test_train_runs_saves_and_resumes(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(24):
        a = (rng.integers(0, 5, (72, 80, 1)) * 50 + rng.integers(0, 3, (1, 1, 3)) * 20).astype(np.uint8)
        x0 = (pa.to_lab(a) + 0.02 * torch.randn(72, 80, 3)).half().numpy()
        rows.append((i, a, x0, "a pixel art scene, at most 8 colours"))
    pairs = tmp_path / "pairs.pkl"
    pairs.write_bytes(pickle.dumps(rows))
    torch.save({"m": pr.net(8).state_dict()}, tmp_path / "init.pt")
    evals = []
    monkeypatch.setattr(pa, "Sig", _Sig)
    monkeypatch.setattr(pa, "evaluate", lambda *a: evals.append(a[-1]) or {"siglip": 0.9, "pixel": 0.6, "kid": 0.1})
    for k, v in dict(PAIRS=str(pairs), OUT=str(tmp_path), INIT=str(tmp_path / "init.pt"), HOURS=3 / 3600, DWARM=1,
                     BATCH=2, ROUNDS=3, SUB=2, N_EVAL=4, PIX_STEPS=2, PIX_BATCH=16, CROPS=4).items():
        monkeypatch.setattr(pa, k, v)
    monkeypatch.setenv("PAD_DEVICE", "cpu")
    monkeypatch.setenv("NCOLS", "4")
    monkeypatch.setattr(pr, "NCOLS", [4])
    w0 = pr.load(str(tmp_path / "init.pt")).state_dict()
    pa.train()
    s = torch.load(tmp_path / "last.pt")
    assert s["step"] > 1 and (tmp_path / "best.pt").exists() and evals[0] == "init"
    assert any(not torch.equal(w0[k], s["m"][k]) for k in w0)  # the generator stepped
    head_moved = any(v.abs().sum() > 0 for k, v in s["pal"].items() if k.startswith("f.4"))
    assert head_moved  # the colour path reaches the palette head
    monkeypatch.setattr(pa, "HOURS", s["spent"] / 3600 + 2 / 3600)
    pa.train()
    assert torch.load(tmp_path / "last.pt")["step"] > s["step"] and evals.count("init") == 1
    judged = []
    monkeypatch.setattr(pa, "judge", lambda sig, fakes, *a: judged.append(len(fakes)) or {})
    monkeypatch.setenv("BO_K", "3")
    pa.bestof()
    assert judged == [len(pa.data()[1])] * 5  # first, random and the three critic picks, one draw per held pair


def test_pixel_critic_learns_speckle_from_its_replay(monkeypatch):
    """The first run's critic sat at 2 ln 2 while the renderer painted speckle; this one must learn it quickly."""
    monkeypatch.setattr(pa, "PIX_BATCH", 32)
    monkeypatch.setattr(pa, "PIX_STEPS", 2)
    torch.manual_seed(0)
    crit = pa.Critics(_Sig("cpu"), torch.randn(64, len(pa.LAYERS) + 1, 16), "cpu")
    flat = torch.rand(512, 3, 1, 1).expand(-1, -1, 32, 32) * 2 - 1
    crit.real_crops = flat.half()
    acc = []
    for _ in range(30):
        fake = (torch.rand(8, 3, 1, 1) * 2 - 1 + 0.3 * torch.randn(8, 3, 32, 32)).clamp(-1, 1)
        acc.append(crit.d_step(torch.randn(8, len(pa.LAYERS) + 1, 16), fake)["acc_pix"])
    assert np.mean(acc[-5:]) > 0.9
