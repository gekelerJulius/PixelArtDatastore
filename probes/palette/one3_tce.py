"""How well does a one3 checkpoint fill hidden pixels at each hidden share t? Held bench rows, palette hidden t^pe as
in training, image vector as the condition. Per t: pixel CE over hidden pixels, and on the hidden coloured
(non-CLEAR) pixels the net's accuracy beside a local-copy baseline (the most common slot among the visible
8 neighbours; none visible counts as wrong).

    taskset -c 8-19 env PAD_DEVICE=cpu .venv/bin/python -m probes.palette.one3_tce RECIPE CKPT [--n 128]
"""
import argparse

import numpy as np

TS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.97, 1.0)


def neighbour_mode(x, mask_tok, n_cls):
    """(b, C, C) visible tokens (mask_tok where hidden) -> the most common visible class among the 8 neighbours, or -1"""
    import torch
    import torch.nn.functional as F
    oh = F.one_hot(x.clamp(max=n_cls), n_cls + 1)[..., :n_cls].permute(0, 3, 1, 2).float()  # mask/pad -> dropped
    k = torch.ones(n_cls, 1, 3, 3)
    k[:, :, 1, 1] = 0
    cnt = F.conv2d(oh, k, padding=1, groups=n_cls)
    best = cnt.argmax(1)
    return torch.where(cnt.amax(1) > 0, best, -1)


def main():
    import torch
    import torch.nn.functional as F
    from pad.gen import config, one3 as O
    from pad.util import device
    ap = argparse.ArgumentParser()
    ap.add_argument("recipe")
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=128)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = device()
    r = config.load(a.recipe, O.Train)
    net = O.Net(r.arch).to(dev).eval()
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    net.load_state_dict({k[7:]: v for k, v in ck["ema"].items() if k.startswith("module.")})
    D = O.Data(r.data, dev, rej=r.rej, plan=bool(r.arch.pk))
    rows = O.bench(D)[:a.n]
    m, pal, sig, taste, geo, plan = D.batch(rows, np.random.default_rng(0), flip=False)
    print(f"step {ck['step']}, {len(rows)} held rows")
    print(f"{'t':>5} {'pix CE':>7} {'colour CE':>9} {'net acc':>7} {'copy acc':>8} {'colour share':>12}")
    for t in TS:
        g = torch.Generator(dev).manual_seed(0)
        hid = (torch.rand(m.shape, device=dev, generator=g) < t) & (m != O.PAD)
        x = torch.where(hid, O.MASK, m)
        palx = torch.where(torch.rand(pal.shape, device=dev, generator=g) < t ** r.pe, O.CMASK, pal)
        lgs = []
        for i in range(0, len(rows), 16):
            sl = slice(i, i + 16)
            q = None if plan is None else plan[sl]  # ponytail: plan given whole; hide it at t^pp when one3_plan is read
            lg, _, _ = net(x[sl], palx[sl], sig[sl], taste[sl], geo[sl], q)
            lgs.append(lg.float().masked_fill(~O.allowed(pal[sl])[:, None, None], -1e4))
        lg = torch.cat(lgs)
        tgt = m.clamp(max=O.K)
        ce = F.cross_entropy(lg.permute(0, 3, 1, 2), tgt, reduction="none")
        col = hid & (m < O.K)
        nb = neighbour_mode(x, O.MASK, O.K + 1)  # CLEAR counts as a neighbour class too
        print(f"{t:5.2f} {ce[hid].mean():7.3f} {ce[col].mean():9.3f} {(lg.argmax(-1) == tgt)[col].float().mean():7.3f} "
              f"{(nb == tgt)[col].float().mean():8.3f} {col.sum() / hid.sum():12.3f}")


if __name__ == "__main__":
    main()
