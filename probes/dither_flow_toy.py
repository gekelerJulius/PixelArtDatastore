"""Gate 0 of docs/generation/first-approach.md: which generator learns to dither?

Task: draw a 32x32 two-colour image whose local density follows a given tone
field. The truth is a Bayer 4x4 dither of that field at one of 16 random
phases, so a pixel's marginal is close to 50/50 wherever the tone is mid, which
is the phase ambiguity dithering.md blames for blur and speckle. Arms, each a
small conv U-Net conditioned on the tone field, trained for the same steps:

* `flow-ce`    - the recipe: continuous flow matching, categorical (here
                 Bernoulli) readout trained by CE, its expectation drives the
                 ODE, argmax at t = 0;
* `flow-ce+d1` - the same plus dithering.md D1: box 2/4/8 tone MSE on
                 straight-through Gumbel samples at t < 0.2;
* `flow-mse`   - the stock head: x-prediction under MSE, thresholded at t = 0;
* `mask-S`     - masked discrete diffusion, random unmasking in S steps
                 (S = 1 is a factorised head sampled in parallel).

Read on 512 samples with fresh tone fields:
* `vocab`  - share of 4x4 windows that occur in 4,096 held-out truth draws
             (a Bayer window at some phase and tone mix);
* `tone4`  - MSE between the 4x4 box of the sample and of the tone field;
* `tone4/bayer` - that over the truth's own tone4.

    taskset -c 8-19 env CUDA_VISIBLE_DEVICES= SEED=0 .venv/bin/python probes/dither_flow_toy.py

(the spawned arms each took a 154 MiB CUDA context with the card visible)
"""
import itertools
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

N, B, STEPS, SEED = 32, 64, 3000, int(os.environ.get("SEED", "0"))
B4 = (torch.tensor([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]).float() + 0.5) / 16


def tones(b, g):
    """Smooth tone fields: a random ramp plus a random soft blob, in [0, 1]."""
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, N), torch.linspace(-1, 1, N), indexing="ij")
    a = torch.rand(b, 1, 1, generator=g) * 6.283
    ramp = torch.cos(a) * xx + torch.sin(a) * yy
    c = torch.rand(b, 2, 1, 1, generator=g) * 2 - 1
    blob = torch.exp(-((xx - c[:, 0]) ** 2 + (yy - c[:, 1]) ** 2) / 0.3)
    t = 0.5 + 0.35 * ramp + (torch.rand(b, 1, 1, generator=g) - 0.5) * blob
    return t.clamp(0, 1).unsqueeze(1)


def dither(t, g):
    """Bayer 4x4 at a random phase per image -> {0, 1}."""
    out = torch.empty_like(t)
    ph = torch.randint(0, 4, (t.shape[0], 2), generator=g)
    for i in range(t.shape[0]):
        m = torch.roll(B4, (int(ph[i, 0]), int(ph[i, 1])), (0, 1)).repeat(N // 4, N // 4)
        out[i, 0] = (t[i, 0] > m).float()
    return out


def codes(x):
    w = F.unfold(x, 4).round().long()  # (b, 16, L)
    return (w * (2 ** torch.arange(16)).view(1, 16, 1)).sum(1).flatten().tolist()


def truth_vocab():
    """Every 4x4 window the truth distribution shows, from 4,096 draws on a
    seed of its own: Bayer windows at every phase and at the tone mixes a
    smooth field puts inside one window."""
    g = torch.Generator().manual_seed(SEED + 2)
    return set(codes(dither(tones(4096, g), g)))


VOCAB = truth_vocab()


def vocab_share(x):
    return np.mean([c in VOCAB for c in codes(x)])


def tone4(x, t):
    return F.mse_loss(F.avg_pool2d(x, 4), F.avg_pool2d(t, 4)).item()


class Net(nn.Module):
    """32 -> 16 -> 8 U-Net; the 8x8 bottleneck with dilation sees the whole
    image, which a phase decision needs."""

    def __init__(self, cin, cout, w=64):
        super().__init__()
        self.temb = nn.Sequential(nn.Linear(1, w), nn.SiLU(), nn.Linear(w, w))
        blk = lambda i, o, d=1: nn.Sequential(nn.Conv2d(i, o, 3, padding=d, dilation=d), nn.GroupNorm(8, o), nn.SiLU())
        self.e1, self.e2 = blk(cin, w), blk(w, w)
        self.mid = nn.Sequential(blk(w, w), blk(w, w, 2), blk(w, w, 4))
        self.d2, self.d1 = blk(2 * w, w), blk(2 * w, w)
        self.out = nn.Conv2d(w, cout, 1)

    def forward(self, x, s):
        e = self.temb(s.view(-1, 1)).view(-1, self.temb[-1].out_features, 1, 1)
        h1 = self.e1(x) + e
        h2 = self.e2(F.avg_pool2d(h1, 2))
        m = self.mid(F.avg_pool2d(h2, 2))
        u2 = self.d2(torch.cat([F.interpolate(m, scale_factor=2), h2], 1))
        u1 = self.d1(torch.cat([F.interpolate(u2, scale_factor=2), h1], 1))
        return self.out(u1)


def tone_loss(s, y):
    return sum(F.mse_loss(F.avg_pool2d(s, k), F.avg_pool2d(y, k)) for k in (2, 4, 8))


def train_flow(kind, g):
    net = Net(2, 1)
    opt = torch.optim.AdamW(net.parameters(), 2e-3)
    for step in range(STEPS):
        t = tones(B, g)
        y = dither(t, g)
        x0 = y * 2 - 1
        s = torch.sigmoid(torch.randn(B, generator=g))  # logit-normal, Iris's sampler
        xt = (1 - s.view(-1, 1, 1, 1)) * x0 + s.view(-1, 1, 1, 1) * torch.randn(x0.shape, generator=g)
        o = net(torch.cat([xt, t * 2 - 1], 1), s)
        if kind == "flow-mse":
            loss = F.mse_loss(torch.tanh(o), x0)
        else:
            loss = F.binary_cross_entropy_with_logits(o, y)
            if kind == "flow-ce+d1":
                low = s < 0.2
                if low.any():
                    u = torch.rand(o[low].shape, generator=g).clamp(1e-6, 1 - 1e-6)
                    soft = torch.sigmoid((o[low] + torch.log(u) - torch.log1p(-u)) / 0.5)
                    hard = (soft > 0.5).float()
                    loss = loss + 10 * tone_loss(hard + soft - soft.detach(), y[low])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


@torch.no_grad()
def sample_flow(net, kind, t, g, n=32):
    x = torch.randn(t.shape, generator=g)
    ss = torch.linspace(1, 0, n + 1)
    for a, b in itertools.pairwise(ss):
        o = net(torch.cat([x, t * 2 - 1], 1), a.expand(t.shape[0]))
        xh = torch.tanh(o) if kind == "flow-mse" else torch.sigmoid(o) * 2 - 1
        x = x + (b - a) * (x - xh) / a
    return (xh > 0).float()


def train_mask(g):
    net = Net(4, 1)  # one-hot {0, 1, masked} + tone
    opt = torch.optim.AdamW(net.parameters(), 2e-3)
    for step in range(STEPS):
        t = tones(B, g)
        y = dither(t, g)
        r = torch.rand(B, 1, 1, 1, generator=g)
        m = (torch.rand(y.shape, generator=g) < r).float()
        inp = torch.cat([y * (1 - m), (1 - y) * (1 - m), m, t * 2 - 1], 1)
        o = net(inp, r.flatten())
        loss = (F.binary_cross_entropy_with_logits(o, y, reduction="none") * m).sum() / m.sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


@torch.no_grad()
def sample_mask(net, t, g, steps):
    y = torch.zeros(t.shape)
    m = torch.ones(t.shape)
    order = torch.rand(t.shape, generator=g).flatten(1).argsort(1)
    total = N * N
    done = 0
    for i in range(steps):
        k = round(total * (1 - np.cos(np.pi / 2 * (i + 1) / steps))) - done  # cosine schedule
        r = m.flatten(1).mean(1)
        o = net(torch.cat([y * (1 - m), (1 - y) * (1 - m), m, t * 2 - 1], 1), r)
        draw = (torch.rand(t.shape, generator=g) < torch.sigmoid(o)).float()
        pick = torch.zeros(t.shape[0], total)
        pick.scatter_(1, order[:, done:done + k], 1)
        pick = pick.view_as(t)
        y = y * (1 - pick) + draw * pick
        m = m * (1 - pick)
        done += k
    return y


def arm(kind):
    """One arm in its own process: four arms on 12 cores at 3 threads each are
    ~3x faster than one after another, since a 32x32 conv does not scale."""
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    g = torch.Generator().manual_seed(SEED)
    ge = torch.Generator().manual_seed(SEED + 1)
    t = tones(512, ge)
    dither(t, ge)  # keep ge's stream identical to main()'s
    t0 = time.time()
    if kind == "mask":
        net = train_mask(g)
        out = {f"mask-{s}": sample_mask(net, t, ge, s) for s in (1, 4, 16, 64)}
    else:
        net = train_flow(kind, g)
        out = {kind: sample_flow(net, kind, t, ge)}
    print(f"{kind} trained in {time.time() - t0:.0f}s", flush=True)
    return out


def main():
    ge = torch.Generator().manual_seed(SEED + 1)
    t = tones(512, ge)
    truth = dither(t, ge)
    base = tone4(truth, t)
    rows = {
        "truth (bayer)": truth,
        "independent bernoulli": (torch.rand(t.shape, generator=ge) < t).float(),
        "threshold (banding)": (t > 0.5).float(),
    }
    with torch.multiprocessing.get_context("spawn").Pool(4) as pool:
        for out in pool.map(arm, ["flow-ce", "flow-ce+d1", "flow-mse", "mask"]):
            rows.update(out)
    print(f"\n{'':24}{'vocab':>8}{'tone4':>10}{'tone4/bayer':>13}")
    for k, x in rows.items():
        v = tone4(x, t)
        print(f"{k:24}{vocab_share(x):8.3f}{v:10.5f}{v / base:13.1f}")


if __name__ == "__main__":
    main()
