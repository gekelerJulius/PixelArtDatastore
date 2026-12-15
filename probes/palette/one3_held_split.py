"""Where is a one3 checkpoint still learning? held() is one number a group, and its 10 train-min probe sat flat over
1740-1900 train-min of one3_pyr13 while a draw eval can still move: the CE that decides a draw (the coarse plan on an
empty canvas, the first pixels, what the caption adds) is a small share of that average. On the bench rows that have
a caption, under four conditions (the image vector, the row's own caption, another row's caption, none):

  front1 .. front16   each plan level's CE at its draw-time frontier (the coarser levels given), as held() reads it
  pix@t               the pixel CE with a share t of the pixels hidden, the plan and palette whole (phase B, the
                      state the draw is in while it places pixels), one fixed mask a t for every condition

and per cell the paired gap none - own and shuffled - own with its standard error over rows: what the caption tells
the model there. Two checkpoints' tables side by side say which states moved between them.

    env -u PYTHONPATH HF_HUB_OFFLINE=1 .venv/bin/python probes/palette/one3_held_split.py RECIPE CKPT [--json OUT]
"""
import argparse
import json
import sys

import numpy as np

sys.path[:0] = ["."]

TS = (0.1, 0.25, 0.5, 0.75, 0.9, 0.97, 1.0)


def main():
    import torch
    from pad.gen import config
    from pad.gen import one3 as O
    from pad.util import device
    ap = argparse.ArgumentParser()
    ap.add_argument("recipe")
    ap.add_argument("ckpt")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = device()
    r = config.load(a.recipe, O.Train, a.set)
    D = O.Data(r.data, dev, r.rej, plan=bool(r.arch.pk), pyr=r.arch.pyr, pk=r.arch.pk, text=r.text, pw=tuple(r.pw))
    if r.crop_text:
        D.crops()  # a window's caption is its own tags, as training and the eval read it
    ema = torch.optim.swa_utils.AveragedModel(O.Net(r.arch).to(dev))
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    ema.load_state_dict(ck["ema"])
    net = ema.module.eval()
    rows = O.bench(D, a.rows)
    m, pal, sig, taste, geo, plan = D.batch(rows, np.random.default_rng(0), flip=False)
    cap = D.caption(rows, np.random.default_rng(0)).to(dev)
    has = (cap.abs().sum(1) > 0).nonzero()[:, 0]
    m, pal, sig, taste, geo, cap = m[has], pal[has], sig[has], taste[has], geo[has], cap[has]
    plan = [u[has] for u in plan]
    print(f"{a.ckpt}: step {ck['step']} ({ck['t'] / 60:.0f} train-min), {len(has)} of {len(rows)} bench rows "
          f"with a caption", flush=True)
    conds = {"image": sig, "own": cap, "shuffled": cap.roll(1, 0), "none": torch.zeros_like(sig)}
    ks = [*r.arch.pyr, r.arch.pk]
    g = torch.Generator(dev).manual_seed(0)
    masks = {t: (torch.rand(m.shape, device=dev, generator=g) < t) & (m != O.PAD) for t in TS}

    def per_row(cv, x, px, qx, part):
        out = []
        with torch.autocast(dev, O.amp_dtype(dev), enabled=dev == "cuda"):
            for i in range(0, len(m), 32):
                sl = slice(i, i + 32)
                out.append(O.loss(net, m[sl], pal[sl], x[sl], px[sl], cv[sl], taste[sl], geo[sl], True,
                                  [u[sl] for u in plan], [u[sl] for u in qx])[part].float())
        return torch.cat(out)

    res = {}
    for cn, cv in conds.items():
        cells = {}
        xh, ph = torch.where(m == O.PAD, O.PAD, O.MASK), torch.full_like(pal, O.CMASK)
        for j, q in enumerate(plan):  # held()'s frontier: level j and every finer one hidden
            qx = [u if i < j else torch.where(u == kk + 1, u, kk + 2) for i, (u, kk) in enumerate(zip(plan, ks))]
            cells[f"front{q.shape[1]}"] = per_row(cv, xh, ph, qx, 3 + j)
        for t, hid in masks.items():
            cells[f"pix@{t}"] = per_row(cv, torch.where(hid, O.MASK, m), pal, plan, 0)
        res[cn] = cells
    names = list(res["own"])
    mean = lambda v: float(v.nanmean())
    print(f"{'nats':>10} " + " ".join(f"{n:>9}" for n in names))
    for cn in conds:
        print(f"{cn:>10} " + " ".join(f"{mean(res[cn][n]):9.4f}" for n in names))
    gaps = {}
    for other in ("none", "shuffled"):
        row, sev = [], []
        for n in names:
            d = res[other][n] - res["own"][n]
            d = d[~d.isnan()]
            row.append(float(d.mean()))
            sev.append(float(d.std() / max(1, len(d)) ** 0.5))
        gaps[other] = dict(zip(names, zip(row, sev)))
        print(f"{other + '-own':>10} " + " ".join(f"{v:9.4f}" for v in row))
        print(f"{'  +-1se':>10} " + " ".join(f"{v:9.4f}" for v in sev))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"ckpt": a.ckpt, "step": int(ck["step"]), "train_min": round(ck["t"] / 60, 1), "rows": len(has),
                       "ce": {cn: {n: mean(v) for n, v in c.items()} for cn, c in res.items()}, "gap": gaps}, f)


if __name__ == "__main__":
    main()
