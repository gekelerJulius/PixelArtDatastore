"""Can one3 revise in place (rule 49)? Its loss reads hidden pixels only, so what it says at a visible pixel is
untrained. Held bench rows at t = 0.5 (palette at t^pe), 5% of the visible coloured pixels swapped to another used
slot: does the probability the net gives a visible pixel's own value tell the swapped from the clean ones?

    taskset -c 8-19 env PAD_DEVICE=cpu .venv/bin/python -m probes.palette.one3_visible RECIPE CKPT [--n 32]
"""
import argparse

import numpy as np


def main():
    import torch
    from sklearn.metrics import roc_auc_score
    from pad.gen import config, one3 as O
    from pad.util import device
    ap = argparse.ArgumentParser()
    ap.add_argument("recipe")
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=32)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = device()
    r = config.load(a.recipe, O.Train)
    net = O.Net(r.arch).to(dev).eval()
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    net.load_state_dict({k[7:]: v for k, v in ck["ema"].items() if k.startswith("module.")})
    D = O.Data(r.data, dev, rej=r.rej, plan=bool(r.arch.pk))
    rows = O.bench(D)[:a.n]
    m, pal, sig, taste, geo, _ = D.batch(rows, np.random.default_rng(0), flip=False)
    g = torch.Generator(dev).manual_seed(0)
    hid = (torch.rand(m.shape, device=dev, generator=g) < 0.5) & (m != O.PAD)
    vis = ~hid & (m < O.K)
    swap = vis & (torch.rand(m.shape, device=dev, generator=g) < 0.05)
    npal = (pal[..., 0] != O.NONE).sum(1)
    other = (m + 1 + (torch.rand(m.shape, device=dev, generator=g) * (npal[:, None, None] - 1).clamp(min=1)).long()) % npal[:, None, None].clamp(min=1)
    x = torch.where(hid, O.MASK, torch.where(swap, other, m))
    palx = torch.where(torch.rand(pal.shape, device=dev, generator=g) < 0.5 ** r.pe, O.CMASK, pal)
    own = []
    for i in range(0, len(rows), 16):
        sl = slice(i, i + 16)
        lg, _, _ = net(x[sl], palx[sl], sig[sl], taste[sl], geo[sl])
        pr = lg.float().masked_fill(~O.allowed(pal[sl])[:, None, None], -1e4).softmax(-1)
        own.append(pr.gather(-1, x[sl].clamp(max=O.K)[..., None])[..., 0])
    own = torch.cat(own)
    clean, bad = own[vis & ~swap].numpy(), own[swap].numpy()
    print(f"step {ck['step']}: visible coloured {vis.sum()}, swapped {swap.sum()}")
    print(f"own-value prob, median: clean {np.median(clean):.3f}, swapped {np.median(bad):.3f}")
    print(f"below 0.3: clean {(clean < 0.3).mean():.3f}, swapped {(bad < 0.3).mean():.3f}")
    print(f"AUC (low own prob flags a swap): {roc_auc_score(np.r_[np.zeros(len(clean)), np.ones(len(bad))], -np.r_[clean, bad]):.3f}")


if __name__ == "__main__":
    main()
