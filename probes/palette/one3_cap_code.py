"""How well does the condition pin down the coarsest plan code? v3_pyramid.py --knn's 5.69 nats for the 1 x 1 code is
a loose bound: its add-0.5 smoothing over K + 2 classes puts ~513 pseudo-counts against 50 neighbours, so even 50 agreeing
neighbours cap at ~2.4 nats. Here a classifier is fitted instead: linear and a one-hidden-layer MLP from the caption
vector (Data.caption, as training composes it) and from the image vector (sig, the bound) to the 1 x 1 code, under the
1024-code centres and the coarser K=32 ones (pyr_k32_s1, already fitted). Held CE (nats), exp(CE), top-1 and top-5 on
held rows with a caption, against the unigram. With --ks, the top sizes K given instead (pyr_k{K}_s1; fit with
v3_pyramid.py --fit), each also with the 2 x 2 level's CE under its top code (--below, the K 64 centres): what a
smaller top still tells the level under it. CPU only.

    taskset -c 8-19 .venv/bin/python probes/palette/one3_cap_code.py [--train 300000] [--held 5000] [--epochs 8]
        [--ks 8 16 32 64]
"""
import argparse
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path[:0] = ["."]
from pad.gen import config  # noqa: E402
from pad.gen import one3 as O  # noqa: E402


def codes(D, rows, lv):
    out = []
    for i in range(0, len(rows), 8192):
        q = torch.from_numpy(D.plan[rows[i:i + 8192]].astype(np.int64))
        out.append(O.pyramid(q, D.cen, [lv], D.pk)[0].flatten())
    return torch.cat(out)


def fit(x, y, xh, yh, k, hidden, epochs, seed=0):
    torch.manual_seed(seed)
    net = (torch.nn.Linear(x.shape[1], k) if not hidden else
           torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.GELU(), torch.nn.Linear(hidden, k)))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.05)
    steps = epochs * (len(x) // 2048)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for _ in range(epochs):
        for idx in torch.randperm(len(x)).split(2048):
            if len(idx) < 2048:
                continue
            loss = F.cross_entropy(net(x[idx]), y[idx], label_smoothing=0.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    with torch.no_grad():
        lg = net(xh)
        ce = float(F.cross_entropy(lg, yh))
        top = lg.topk(5, 1).indices
        return ce, float((top[:, 0] == yh).float().mean()), float((top == yh[:, None]).any(1).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_pyr3.toml")
    ap.add_argument("--train", type=int, default=300000)
    ap.add_argument("--held", type=int, default=5000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--ks", type=int, nargs="*")
    ap.add_argument("--below", default="pyr_k64_s2")
    a = ap.parse_args()
    torch.set_num_threads(12)
    r = config.load(a.recipe, O.Train, [])
    D = O.Data(r.data, "cpu", r.rej, plan=True, pyr=r.arch.pyr, pk=r.arch.pk)
    rng = np.random.default_rng(0)
    has = lambda rows: rows[np.diff(D.tx["off"])[D.row_img[rows]] > 0]  # noqa: E731
    tr = np.sort(rng.choice(has(D.pool), a.train, replace=False))
    he = np.sort(rng.choice(has(D.held), a.held, replace=False))
    print(f"{len(tr)} train rows, {len(he)} held rows (all with a caption)", flush=True)
    cap = lambda rows: torch.cat([D.caption(rows[i:i + 20000], rng) for i in range(0, len(rows), 20000)])  # noqa
    sig = lambda rows: F.normalize(torch.from_numpy(D.sig[rows].astype(np.float32)), dim=-1)  # noqa: E731
    X = {"caption": (cap(tr), cap(he)), "image vector": (sig(tr), sig(he))}
    ld = lambda f: F.normalize(torch.from_numpy(np.load(f"{r.data}/{f}.npy")).float(), dim=-1)  # noqa: E731
    tops = [(k, ld(f"pyr_k{k}_s1")) for k in a.ks] if a.ks else [(r.arch.pyr[0], D.lv[0]), (32, ld("pyr_k32_s1"))]
    if a.ks:  # the 2 x 2 level's four codes, read by pyramid() under its own centres (the top level is a stand-in)
        b2 = ld(a.below)
        lv2 = lambda rows: torch.cat([O.pyramid(torch.from_numpy(D.plan[rows[i:i + 8192]].astype(np.int64)), D.cen,  # noqa
                                                [tops[0][1], b2], D.pk)[1].flatten(1) for i in range(0, len(rows), 8192)])
        z, zh = lv2(tr), lv2(he)
        K2 = len(b2) + 2
    for K, lv in tops:
        y, yh = codes(D, tr, lv), codes(D, he, lv)
        if a.ks:  # CE of the held rows' 2 x 2 codes under counts given the top code, add-0.5 over the unigram's prior
            u2 = torch.bincount(z.flatten(), minlength=K2).double() + 0.5
            u2 = u2 / u2.sum()
            cnt = torch.zeros(K + 2, K2, dtype=torch.float64).index_put_((y[:, None].expand_as(z).flatten(), z.flatten()),
                                                                        torch.ones(z.numel(), dtype=torch.float64), True)
            pc = (cnt + 0.5 * K2 * u2) / (cnt.sum(1, keepdim=True) + 0.5 * K2)
            below = float(-pc[yh[:, None].expand_as(zh), zh].log().mean())
            print(f"\n2 x 2 codes (K {K2 - 2}): unigram {float(-u2[zh].log().mean()):.3f} nats, given the K {K} top"
                  f" {below:.3f}")
        uni = torch.bincount(y, minlength=K + 2).double() + 0.5
        uni = uni / uni.sum()
        ce_u = float(-uni[yh].log().mean())
        t5 = uni.topk(5).indices
        print(f"\nK={K} at 1 x 1: held CLEAR/OUT share {(yh >= K).float().mean():.3f}; uniform {np.log(K):.2f} nats")
        print(f"{'':>24}{'CE':>7}{'exp(CE)':>9}{'top-1':>7}{'top-5':>7}")
        print(f"{'unigram':>24}{ce_u:>7.2f}{np.exp(ce_u):>9.0f}{float((yh == t5[0]).float().mean()):>7.3f}"
              f"{float(torch.isin(yh, t5).float().mean()):>7.3f}", flush=True)
        for name, (x, xh) in X.items():
            for hid in (0, a.hidden):
                ce, t1, t5r = fit(x, y, xh, yh, K + 2, hid, a.epochs)
                print(f"{name + (' mlp' if hid else ' linear'):>24}{ce:>7.2f}{np.exp(ce):>9.0f}{t1:>7.3f}{t5r:>7.3f}",
                      flush=True)


if __name__ == "__main__":
    main()
