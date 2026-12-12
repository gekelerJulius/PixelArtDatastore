"""Why do some one3_pyr draws come out nearly empty? (the 120 train-min sheet: castle, dragons, full-frame reals drawn
mostly transparent). For bench rows drawn from their image vector as the eval does, the CLEAR share of each drawn plan
level and of the drawn pixels against the real's. If the drawn plan is emptier than the real's, the plan draws the
emptiness (a training or plan-sampler matter); if the plan matches and the pixels are empty, the pixel stage drops it.

    .venv/bin/python probes/palette/one3_pyr_clear.py CKPT [--rows 128] [--draw SPEC] [--dev cpu]
"""
import argparse
import sys

import numpy as np

sys.path[:0] = ["."]


def main():
    import torch
    from pad.gen import config
    from pad.gen import one3 as O
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_pyr.toml")
    ap.add_argument("--rows", type=int, default=128)
    ap.add_argument("--draw", default=O.EVAL_DRAW)
    ap.add_argument("--dev", default="cuda", help="cpu: run beside a training job (cores 8-19)")
    a = ap.parse_args()
    r = config.load(a.recipe, O.Train, [])
    dev = a.dev
    torch.set_num_threads(12)
    D = O.Data(r.data, dev, r.rej, plan=True, pyr=r.arch.pyr, pk=r.arch.pk)
    net = O.Net(r.arch).to(dev)
    ema = torch.optim.swa_utils.AveragedModel(net)
    ema.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=False)["ema"])
    net = ema.module.eval()
    rows = O.bench(D)[:a.rows]
    m, pal, sig, taste, geo, plan = D.batch(rows, np.random.default_rng(0), flip=False)
    size = torch.from_numpy(D.ix[rows][:, 2:4]).to(dev)
    spec = O.parse_draw(a.draw, pe=r.pe, pp=r.pp)
    xs, kept = [], []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
        for i in range(0, len(rows), 32):
            sl = slice(i, i + 32)
            x, _ = O.draw(net, sig[sl], taste[sl], geo[sl], size[sl], spec, seed=i, keep=kept)
            xs.append(x)
    x = torch.cat(xs)
    drawn = [torch.cat(v) for v in zip(*kept)]
    clear = lambda v: (((v == O.K) & (v != O.PAD)).flatten(1).sum(1) / (v != O.PAD).flatten(1).sum(1)).float()
    px_r, px_d = clear(m), clear(x)
    print(f"{len(rows)} bench rows, draw '{a.draw}'")
    print(f"pixels CLEAR: real {px_r.mean():.3f}  drawn {px_d.mean():.3f}  (rows' corr "
          f"{float(np.corrcoef(px_r.cpu(), px_d.cpu())[0, 1]):.2f})")
    ks = [*r.arch.pyr, r.arch.pk]
    share = lambda q, k, v: ((q == v).flatten(1).float().mean(1))
    lv_d = []
    for q_r, q_d, k in zip(plan, drawn, ks):
        s = q_r.shape[1]
        cr, cd = share(q_r, k, k), share(q_d, k, k)
        orr, od = share(q_r, k, k + 1), share(q_d, k, k + 1)
        lv_d.append(cd)
        print(f"plan {s:>2} a side: CLEAR real {cr.mean():.3f} drawn {cd.mean():.3f}   OUT real {orr.mean():.3f} "
              f"drawn {od.mean():.3f}")
    empty = (px_d > 0.85) & (px_r < 0.5)
    print(f"near-empty draws of full reals (drawn CLEAR > 0.85, real < 0.5): {int(empty.sum())} of {len(rows)}")
    if empty.any():
        for (q_r, k), cd in zip(zip(plan, ks), lv_d):
            print(f"  their plan {q_r.shape[1]:>2} a side: CLEAR real {share(q_r, k, k)[empty].mean():.3f}  "
                  f"drawn {cd[empty].mean():.3f}")
        print(f"  their pixels: real {px_r[empty].mean():.3f}  drawn {px_d[empty].mean():.3f}")


if __name__ == "__main__":
    main()
