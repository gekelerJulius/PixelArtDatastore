"""A's held link BCE by hide rate, for several checkpoints side by side (owner 2026-12-08): does training on mostly
hidden windows (a higher rp) cost the completion of almost filled ones? Low rates are the end of a draw, high the start.

    python probes/palette/a_rate_ladder.py A1.pt A2.pt ... [--out FILE.json]
"""
import argparse
import json
import sys

import numpy as np

sys.path[:0] = ["."]
RATES = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a", nargs="+")
    ap.add_argument("--out")
    args = ap.parse_args()
    import torch
    from pad.gen.edgecol import eval as E, nets as N
    from pad.util import device
    dev = torch.device(device())
    bench = E.load_bench(dev)
    pvs = [pv.to(dev) for _, _, pv in bench["held_raw"]]
    res = {}
    print("rate   " + " ".join(f"{r:>7}" for r in RATES))
    for p in args.a:
        A, step = E.load_net(p, dev)
        row = []
        for r in RATES:  # the same generator seed a rate, so every net sees the same hidden links
            g = torch.Generator(dev).manual_seed(1)
            with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                row.append(float(np.mean([float(N.a_loss(A, m, pl, g, r, pv=pv))
                                          for (m, pl), pv in zip(bench["held"], pvs)])))
        res[p] = {"step": step, "bce": dict(zip(map(str, RATES), row))}
        print(" ".join(f"{x:.4f}" for x in row) + f"   {p} @ {step}")
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
