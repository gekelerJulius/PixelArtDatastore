"""A's held links by hide rate, beyond the BCE (todo/215 reflection, 2026-12-09): is A calibrated where the draw
samples, and how noisy is its gradient there?

Per checkpoint and rate, on the bench's held batches (a_rate_ladder's masks):
  bce     the held BCE (a_rate_ladder's number)
  bias    mean p - mean y on the hidden links: > 0 A over-joins
  over    bce - mean H(p): > 0 A is more confident than it is right (sampling at temp 1 then over-commits)
  ece     expected calibration error, 15 equal-width bins
With --grad, also the gradient noise at each rate: G batch-gradients (held batch x mask seed), noise share
tr(cov)/G over |mean|^2 (> 1: one batch's gradient is mostly noise) and the mean cosine between two of them.

    taskset -c 8-19 env PAD_DEVICE=cpu python probes/palette/a_calib_ladder.py A.pt ... [--grad] [--out FILE.json]
"""
import argparse
import json
import sys

import numpy as np

sys.path[:0] = ["."]
RATES = (0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a", nargs="+")
    ap.add_argument("--grad", action="store_true")
    ap.add_argument("--gseeds", type=int, default=3, help="mask seeds a held batch for --grad")
    ap.add_argument("--rates", default=",".join(map(str, RATES)))
    ap.add_argument("--out")
    args = ap.parse_args()
    rates = [float(x) for x in args.rates.split(",")]
    import torch
    from pad.gen.edgecol import eval as E, nets as N
    from pad.util import device
    dev = torch.device(device())
    bench = E.load_bench(dev)
    pvs = [pv.to(dev) for _, _, pv in bench["held_raw"]]
    F = N.nn.functional
    orig, cap = F.binary_cross_entropy_with_logits, []

    def spy(lo, y, *a, **k):  # a_loss's last BCE call is the scored links: keep its logits and targets
        cap.append((lo.detach().float(), y.detach().float()))
        return orig(lo, y, *a, **k)

    F.binary_cross_entropy_with_logits = spy
    res = {}
    print("rate      " + " ".join(f"{r:>28}" for r in rates))
    print("          " + " ".join(f"{'bce   bias   over    ece':>28}" for _ in rates))
    for p in args.a:
        A, step = E.load_net(p, dev)
        rows = {}
        for r in rates:
            g = torch.Generator(dev).manual_seed(1)
            cap.clear()
            with torch.no_grad():
                for (m, pl), pv in zip(bench["held"], pvs):
                    N.a_loss(A, m, pl, g, r, pv=pv)
            lo, y = (torch.cat(t) for t in zip(*cap))
            q = lo.sigmoid().clamp(1e-6, 1 - 1e-6)
            bce = float(orig(lo, y))
            H = float(-(q * q.log() + (1 - q) * (1 - q).log()).mean())
            b = (q * 15).long().clamp(max=14)
            ece = float(sum((b == i).sum() * (q[b == i].mean() - y[b == i].mean()).abs()
                            for i in range(15) if (b == i).any()) / len(q))
            rows[r] = {"bce": bce, "bias": float(q.mean() - y.mean()), "over": bce - H, "ece": ece, "n": len(q)}
        if args.grad:
            ps = [x for x in A.parameters() if x.requires_grad]
            for r in rates:
                gs = []
                for s in range(args.gseeds):
                    g = torch.Generator(dev).manual_seed(100 + s)
                    for (m, pl), pv in zip(bench["held"], pvs):
                        A.zero_grad()
                        N.a_loss(A, m, pl, g, r, pv=pv).backward()
                        gs.append(torch.cat([x.grad.flatten() for x in ps if x.grad is not None]).clone())
                Gm = torch.stack(gs)
                mu = Gm.mean(0)
                noise = float(((Gm - mu) ** 2).sum(1).mean() / (mu ** 2).sum())
                cs = [float(torch.nn.functional.cosine_similarity(Gm[i], Gm[j], 0))
                      for i in range(len(Gm)) for j in range(i + 1, len(Gm))]
                rows[r].update(gnoise=noise, gcos=float(np.mean(cs)), gnorm=float(mu.norm()))
                cap.clear()
        res[p] = {"step": step, "rates": rows}
        print(f"{p} @ {step}")
        print("          " + " ".join(f"{d['bce']:.4f} {d['bias']:+.4f} {d['over']:+.4f} {d['ece']:.4f}"
                                      for d in rows.values()))
        if args.grad:
            print("  grad    " + " ".join(f"{'noise ' + format(d['gnoise'], '.2f') + ' cos ' + format(d['gcos'], '.2f'):>28}"
                                          for d in rows.values()))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
