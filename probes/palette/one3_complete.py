"""Can one3 draw objects once the layout is seeded right? Held bench rows with their real palette and a share of
their real pixels at random places given, the rest drawn (the eval's sampler); one column per share, the reals
first. Objects from a small seed put the gap in the global layout (what the plan group is for); blobs even from half
the pixels put it in the net's local structure too.

    taskset -c 8-19 env PAD_DEVICE=cpu .venv/bin/python -m probes.palette.one3_complete RECIPE CKPT OUT.png [--n 8]
"""
import argparse

import numpy as np

from probes.palette.one3_sched import clear, lone

SHARES = (0.0, 0.01, 0.05, 0.2, 0.5)


def main():
    import torch
    from PIL import Image
    from pad.gen import config, one3 as O
    from pad.util import device
    ap = argparse.ArgumentParser()
    ap.add_argument("recipe")
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--draw", default=O.EVAL_DRAW, help="';'-separated samplers, a column each per share")
    ap.add_argument("--shares", default=",".join(map(str, SHARES)))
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
    size = torch.from_numpy(D.ix[rows][:, 2:4]).to(dev)
    hw = [tuple(int(v) for v in s) for s in size]
    cols = [[O.render(m[j].numpy(), pal[j].numpy(), h, w)[0] for j, (h, w) in enumerate(hw)]]
    print(f"step {ck['step']}  real lone1 "
          f"{np.mean([lone(m[j, :h, :w].numpy()) for j, (h, w) in enumerate(hw)]):.3f}  "
          f"clear {np.mean([clear(m[j, :h, :w].numpy()) for j, (h, w) in enumerate(hw)]):.3f}", flush=True)
    g = torch.Generator(dev).manual_seed(1)
    for share, spec in ((float(s), d) for s in a.shares.split(",") for d in a.draw.split(";")):
        give = (torch.rand(m.shape, device=dev, generator=g) < share) & (m != O.PAD)
        x, p = O.draw(net, sig, taste, geo, size, O.parse_draw(spec, pe=r.pe), start=(torch.where(give, m, O.MASK), pal))
        cols.append([O.render(x[j].numpy(), p[j].numpy(), h, w)[0] for j, (h, w) in enumerate(hw)])
        print(f"share {share:.2f}  '{spec}'  lone1 {np.mean([lone(x[j, :h, :w].numpy()) for j, (h, w) in enumerate(hw)]):.3f}  "
              f"|clear gap| {np.mean([abs(clear(x[j, :h, :w].numpy()) - clear(m[j, :h, :w].numpy())) for j, (h, w) in enumerate(hw)]):.3f}  "
              f"pixels equal to the real {np.mean([float((x[j, :h, :w] == m[j, :h, :w]).float().mean()) for j, (h, w) in enumerate(hw)]):.3f}",
              flush=True)
    sheet = np.full((O.C * len(rows), O.C * len(cols), 3), 128, np.uint8)
    for c, col in enumerate(cols):
        for j, im in enumerate(col):
            sheet[j * O.C:j * O.C + im.shape[0], c * O.C:c * O.C + im.shape[1]] = im
    Image.fromarray(sheet).resize((sheet.shape[1] * 2, sheet.shape[0] * 2), Image.NEAREST).save(a.out)


if __name__ == "__main__":
    main()
