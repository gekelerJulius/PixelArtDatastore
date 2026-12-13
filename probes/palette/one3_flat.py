"""Does the easy part of the canvas carry the pixel loss? held() averages the pixel CE over a row's hidden pixels, so
a canvas that is mostly clear or one flat colour puts most of its row's weight on pixels that are cheap to get right.
Here the held pixel CE (the bench rows, held()'s masks) is split by what the real pixel is: clear, flat (a colour
whose 8 neighbours all match it) or detail (the rest), each with its share of the loss weight (held()'s per-row mean)
and its share of the loss. Tracked across checkpoints: if clear and flat fall while detail stalls, the weighting is
the lever (owner, 2026-12-12). CPU, a minute.

    taskset -c 8-19 env -u PYTHONPATH .venv/bin/python probes/palette/one3_flat.py CKPT [--recipe R] [--rows 256]
"""
import argparse
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path[:0] = ["."]
from pad.gen import config  # noqa: E402
from pad.gen import one3 as O  # noqa: E402


def kinds(m):
    """(b, h, w) pixel tokens -> 0 clear, 1 flat, 2 detail (PAD rows' cells are left out by the hidden mask)"""
    f = F.pad(m[:, None].float(), (1, 1, 1, 1), mode="replicate")[:, 0]
    h, w = m.shape[1:]
    same = torch.stack([f[:, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w] == m for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    return torch.where(m == O.CLEAR, 0, torch.where(same.all(0), 1, 2))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_pyr6.toml")
    ap.add_argument("--rows", type=int, default=256)
    a = ap.parse_args()
    torch.set_num_threads(12)
    r = config.load(a.recipe, O.Train, [])
    D = O.Data(r.data, "cpu", r.rej, plan=True, pyr=r.arch.pyr, pk=r.arch.pk)
    ema = torch.optim.swa_utils.AveragedModel(O.Net(r.arch))
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ema.load_state_dict(ck["ema"])
    net, ar = ema.module.eval(), r.arch
    rows = O.bench(D, a.rows)
    m, pal, sig, taste, geo, plan = D.batch(rows, np.random.default_rng(0), flip=False)
    x, px, qx, use = O.hide(m, pal, np.random.default_rng(1), 1.0, plan=plan, pk=ar.pk, pyr=ar.pyr, pyr_w=ar.pyr_w,
                            pal_w=ar.pal_w, phase_a=r.phase_a, pal_joint=r.pal_joint)
    ce = []
    for i in range(0, len(rows), 32):
        s = slice(i, i + 32)
        lg = net(x[s], px[s], sig[s], taste[s], geo[s], [u[s] for u in qx])[0].float()
        lg = lg.masked_fill(~O.allowed(pal[s])[:, None, None], -1e4)
        ce.append(F.cross_entropy(lg.permute(0, 3, 1, 2), m[s].clamp(max=O.K), reduction="none"))
    ce = torch.cat(ce)
    hp = (x == O.MASK) & use[0][:, None, None]
    w = hp / hp.sum((1, 2), keepdim=True).clamp(min=1)  # held()'s weight: each row's hidden pixels average to 1
    w = w / hp.flatten(1).any(1).sum()
    kd = kinds(m)
    tot = float((w * ce).sum())
    print(f"{a.ckpt} step {ck['step']} ({ck['t'] / 60:.0f} train-min): held pix CE {tot:.4f}, {a.rows} rows")
    print(f"{'kind':>8} {'pixels':>8} {'weight':>8} {'CE':>8} {'loss':>8}")
    for j, name in enumerate(("clear", "flat", "detail")):
        k = hp & (kd == j)
        wk = float((w * k).sum())
        cek = float((ce * k).sum() / k.sum().clamp(min=1))
        print(f"{name:>8} {float(k.sum() / hp.sum()):8.3f} {wk:8.3f} {cek:8.4f} {float((w * ce * k).sum()) / tot:8.3f}")


if __name__ == "__main__":
    main()
