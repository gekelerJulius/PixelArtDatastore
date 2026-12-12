"""Does one3's draw gain from a slow start or more steps? The same held bench rows (image vector, own size), one
column of draws per sampler, with the reals first; prints each column's lone-pixel share (lone1: a coloured pixel
whose 4 neighbours all differ from it) and transparent share beside the reals'.

    taskset -c 8-19 env PAD_DEVICE=cpu .venv/bin/python -m probes.palette.one3_sched RECIPE CKPT OUT.png [--n 8] [--specs 'steps=32,ps=2;steps=32,ps=2,revise=0.05']
"""
import argparse

import numpy as np

SPECS = "steps=32;steps=32,ps=2;steps=128;steps=128,ps=2"  # ';'-separated Draw fields, one column each


def lone(m):
    """share of coloured pixels none of whose 4 neighbours shares its slot"""
    p = np.pad(m, 1, constant_values=-1)
    same = sum((p[1 + dy:p.shape[0] - 1 + dy, 1 + dx:p.shape[1] - 1 + dx] == m) for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)))
    col = m < 64
    return float((same[col] == 0).mean()) if col.any() else 0.0


def clear(m):
    """transparent share; a lone1 near 0 can be a draw gone empty"""
    return float((m >= 64).mean())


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
    ap.add_argument("--specs", default=SPECS)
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
    print(f"step {ck['step']}  real lone1 {np.mean([lone(m[j, :h, :w].numpy()) for j, (h, w) in enumerate(hw)]):.3f}  "
          f"clear {np.mean([clear(m[j, :h, :w].numpy()) for j, (h, w) in enumerate(hw)]):.3f}", flush=True)
    for spec in a.specs.split(";"):
        x, p = O.draw(net, sig, taste, geo, size, O.parse_draw(spec, pe=r.pe))
        cols.append([O.render(x[j].numpy(), p[j].numpy(), h, w)[0] for j, (h, w) in enumerate(hw)])
        print(f"{spec}  lone1 {np.mean([lone(x[j, :h, :w].numpy()) for j, (h, w) in enumerate(hw)]):.3f}  "
              f"clear {np.mean([clear(x[j, :h, :w].numpy()) for j, (h, w) in enumerate(hw)]):.3f}  "
              f"|clear gap| {np.mean([abs(clear(x[j, :h, :w].numpy()) - clear(m[j, :h, :w].numpy())) for j, (h, w) in enumerate(hw)]):.3f}", flush=True)
    sheet = np.full((O.C * len(rows), O.C * len(cols), 3), 128, np.uint8)
    for c, col in enumerate(cols):
        for j, im in enumerate(col):
            sheet[j * O.C:j * O.C + im.shape[0], c * O.C:c * O.C + im.shape[1]] = im
    Image.fromarray(sheet).resize((sheet.shape[1] * 2, sheet.shape[0] * 2), Image.NEAREST).save(a.out)


if __name__ == "__main__":
    main()
