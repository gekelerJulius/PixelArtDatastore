"""Does one3 know from its conditioning how much of an image is transparent? With every pixel hidden, the net's mean
p(CLEAR) over the image against the row's real transparent share, on held bench rows: once with the palette hidden
too (where a draw starts) and once with the palette given. Draws leave about half of every canvas clear whatever
the row (one3_sched), so a flat answer here means the conditioning does not carry it. Then the same with k real
pixels shown at random places (palette hidden), read over the still-hidden ones: how the first commits of a draw,
where training rarely is (t = U^(1/3) leaves fewer than 16 of 16384 pixels shown 0.3% of the time), move it.

    taskset -c 8-19 env PAD_DEVICE=cpu .venv/bin/python -m probes.palette.one3_clear RECIPE CKPT [--n 64]
"""
import argparse

import numpy as np


def main():
    import torch
    from pad.gen import config, one3 as O
    from pad.util import device
    ap = argparse.ArgumentParser()
    ap.add_argument("recipe")
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = device()
    r = config.load(a.recipe, O.Train)
    net = O.Net(r.arch).to(dev).eval()
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    net.load_state_dict({k[7:]: v for k, v in ck["ema"].items() if k.startswith("module.")})
    D = O.Data(r.data, dev, rej=r.rej, plan=bool(r.arch.pk))
    rows = O.bench(D)[:a.n]
    real, hid, giv, nosig = [], [], [], []
    KS = (1, 4, 16, 64, 256, 1024)
    kreal, kp = {k: [] for k in KS}, {k: [] for k in KS}
    g = torch.Generator(dev).manual_seed(0)
    for i in range(0, len(rows), 16):
        m, pal, sig, taste, geo, _ = D.batch(rows[i:i + 16], np.random.default_rng(0), flip=False)
        ins = m < O.PAD
        x = torch.where(ins, O.MASK, O.PAD)
        real += [float((m[j][ins[j]] == O.CLEAR).float().mean()) for j in range(len(m))]
        for out, p, s in ((hid, torch.full_like(pal, O.CMASK), sig), (giv, pal, sig), (nosig, torch.full_like(pal, O.CMASK), sig * 0)):
            lg = net(x, p, s, taste, geo)[0].float().softmax(-1)[..., O.K]
            out += [float(lg[j][ins[j]].mean()) for j in range(len(m))]
        rk = torch.rand(ins.shape, device=dev, generator=g).masked_fill(~ins, 2).flatten(1).argsort(1).argsort(1).view(ins.shape)
        for k in KS:
            show = rk < k
            xk = torch.where(show, m, x)
            lg = net(xk, torch.full_like(pal, O.CMASK), sig, taste, geo)[0].float().softmax(-1)[..., O.K]
            hide = ins & ~show
            kreal[k] += [float((m[j][hide[j]] == O.CLEAR).float().mean()) for j in range(len(m))]
            kp[k] += [float(lg[j][hide[j]].mean()) for j in range(len(m))]
    real = np.array(real)
    print(f"step {ck['step']}  {len(real)} rows  real clear share mean {real.mean():.3f}  "
          f"rows > 0.5 clear {np.mean(real > 0.5):.3f}")
    for name, v in (("palette hidden", hid), ("palette given", giv), ("palette hidden, no text", nosig)):
        v = np.array(v)
        print(f"{name:24s} mean p(CLEAR) {v.mean():.3f}  sd over rows {v.std():.3f}  corr with real "
              f"{np.corrcoef(v, real)[0, 1]:.3f}  mean |p - real| {np.abs(v - real).mean():.3f}")
    op, sp = real < 0.1, real > 0.5
    print(f"opaque rows (< 0.1 clear) {op.sum()}, mostly-clear rows (> 0.5) {sp.sum()}")
    for k in KS:
        v, rr = np.array(kp[k]), np.array(kreal[k])
        print(f"{k:5d} shown  corr {np.corrcoef(v, rr)[0, 1]:.3f}  mean |p - real| {np.abs(v - rr).mean():.3f}  "
              f"p(CLEAR) opaque rows {v[op].mean():.3f}  mostly-clear rows {v[sp].mean():.3f}")


if __name__ == "__main__":
    main()
