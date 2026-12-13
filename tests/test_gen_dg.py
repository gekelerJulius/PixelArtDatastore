"""pad.gen.dg: the trunk stops at the last tap, and the correction is -w t/(1-t) grad logit, pointing at the reals."""
import numpy as np
import torch

from pad.gen import dg


class Block(torch.nn.Module):
    def __init__(self, i):
        super().__init__()
        self.lin, self.i = torch.nn.Linear(3, 3), i

    def forward(self, s, y):
        if self.i >= dg.TAPS[-1]:
            raise AssertionError("ran past the last tap")
        return torch.tanh(self.lin(s)), y


class Toy(torch.nn.Module):
    """Tokens are the pixels; a model call never gets past dg.TAPS[-1]."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.blocks = torch.nn.ModuleList(Block(i) for i in range(12))
        self.activation_checkpointing = "none"

    def forward(self, x, tm, y, y_mask=None):
        s = x.float().flatten(2).transpose(1, 2)
        for b in self.blocks:
            s, y = b(s, y)


def test_guide_moves_toward_reals(tmp_path):
    m = Toy()
    rng = np.random.default_rng(0)
    real = torch.from_numpy(rng.normal(0.5, 0.3, (64, 3, 4, 4))).float()
    fake = torch.from_numpy(rng.normal(-0.5, 0.3, (64, 3, 4, 4))).float()
    tm, y = torch.full((1,), 500.0), torch.zeros(1, 2, 3)
    with torch.no_grad():
        X = np.r_[[dg.feats(m, x[None], tm, y, None)[0].numpy() for x in torch.cat([real, fake])]]
    mu, sd, w, b = dg.fit(X, np.r_[np.ones(64), np.zeros(64)])
    torch.save({"t": [0.5], "b": torch.tensor([b]), **{k: torch.from_numpy(v[None]) for k, v in
                                                        (("mu", mu), ("sd", sd), ("w", w))}}, tmp_path / "h.pt")
    g = dg.Guide(str(tmp_path / "h.pt"), 2.0)
    x, v = fake[:1].clone(), torch.zeros(1, 3, 4, 4)
    dv = g(m, x, tm, y, None, v)

    def logit(z):
        f = dg.feats(m, z, tm, y, None)
        return float(((f - g.mu[0]) / g.sd[0]) @ g.wt[0] + g.b[0])
    xl = x.clone().requires_grad_(True)
    f = dg.feats(m, xl, tm, y, None)
    grad, = torch.autograd.grad((((f - g.mu[0]) / g.sd[0]) @ g.wt[0]).sum(), xl)
    assert torch.allclose(dv, -2.0 * 0.5 / 0.5 * grad, atol=1e-5)
    # the solver steps x <- x - v dt toward t = 0, so a small step along -dv must raise the logit
    assert logit(x - 1e-3 * dv) > logit(x)
    assert g(m, x, torch.full((1,), 1000.0), y, None, v) is v  # t = 1 is skipped
