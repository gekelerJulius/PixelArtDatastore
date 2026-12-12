"""Does a one3 model use the caption? one3's draws follow their own caption barely above chance (cap_follow_top5
0.03-0.05 at 256 captions, chance 0.02, the reals 0.28), where part 18's scene prior followed at 0.30 of the reals'
gap. Teacher-forced on the bench rows that have a caption: the held CE (held(): every group and plan level, and each
level at its draw-time frontier) conditioned on the row's own caption, on another row's caption, on none, and on the
image vector (the bound). own < shuffled says the caption is read; how much of the none-to-vector gap the own caption
closes says how much it is used. Runs on the CPU while the GPU trains.

    taskset -c 8-19 .venv/bin/python probes/palette/one3_cap_use.py CKPT [--recipe R] [--rows 128]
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
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_pyr2.toml")
    ap.add_argument("--rows", type=int, default=128)
    a = ap.parse_args()
    torch.set_num_threads(12)
    r = config.load(a.recipe, O.Train, [])
    D = O.Data(r.data, "cpu", r.rej, plan=True, pyr=r.arch.pyr, pk=r.arch.pk)
    net = O.Net(r.arch)
    ema = torch.optim.swa_utils.AveragedModel(net)
    ema.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["ema"])
    net = ema.module.eval()
    rows = O.bench(D)
    cap = D.caption(rows, np.random.default_rng(0))
    has = (cap.abs().sum(1) > 0).numpy()
    rows, cap = rows[has][:a.rows], cap[has][:a.rows]
    batch = D.batch

    arms = {"vector": None, "own": cap, "shuffled": cap.roll(1, 0), "none": torch.zeros_like(cap)}
    res = {}
    for name, sig in arms.items():
        D.batch = lambda rr, rng, flip=True, sig=sig: (lambda t: t if sig is None else (*t[:2], sig, *t[3:]))(
            batch(rr, rng, flip))
        res[name] = O.held(net, D, rows, r.phase_a, r.pal_joint)
        print(name, "  ".join(f"{k[5:-3]} {v:.4f}" for k, v in res[name].items()), flush=True)
    print(f"\n{len(rows)} bench rows with a caption; CE, and the share of the none -> vector gap the own caption closes")
    print(f"{'':>10}" + "".join(f"{n:>10}" for n in arms) + f"{'own share':>11}")
    for k in res["own"]:
        v = {n: res[n][k] for n in arms}
        gap = v["none"] - v["vector"]
        share = (v["none"] - v["own"]) / gap if abs(gap) > 1e-4 else float("nan")
        print(f"{k[5:-3]:>10}" + "".join(f"{v[n]:>10.4f}" for n in arms) + f"{share:>11.2f}")


if __name__ == "__main__":
    main()
