# Is A's own draw on-model? (todo/209 arm 3.) The MDM scene prior's draws scored 1.67 nats a cell under itself against
# 1.385 for held windows (part 24), which pointed to an AR prior. Same check for A: its held link BCE at 10/50/90 %
# hidden on the bench's real links, and on the links A itself drew for the same windows (real plan, deploy sampler,
# revise 0.3). A model that samples its own distribution scores its draws as it scores real data; a higher BCE on its
# draws means they leave the model (an AR A would be worth bringing to the owner), a lower one means they are too
# regular for it (the tell is smoothness, not drift).
#   .venv/bin/python probes/palette/a_onmodel.py A.pt [--seeds 0,100,200,300]
import argparse
import dataclasses
import sys

import numpy as np

sys.path[:0] = ["."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("--seeds", default="0,100,200,300")
    ap.add_argument("--revise", type=float, default=0.3)
    args = ap.parse_args()
    import torch
    from pad.gen.edgecol import draw as D, eval as E, nets as N
    dev = "cuda"
    bench = E.load_bench(dev)
    A, _ = E.load_net(args.a, dev)
    btk, bpl = bench["btk"], bench["bpl"]
    batches = [slice(i, i + 64) for i in range(0, len(btk), 64)]
    real_alinks = N.alinks

    def bce(lk, seed):  # a_loss reads the links off the token map via N.alinks; scoring other links swaps that lookup
        out = {}
        for r in (0.1, 0.5, 0.9):
            g = torch.Generator(dev).manual_seed(seed + 1)
            ls = []
            for s in batches:
                N.alinks = (lambda m, nl, x=lk[s]: x) if lk is not None else real_alinks
                with torch.no_grad():
                    ls.append(float(N.a_loss(A, btk[s], bpl[s], g, r)))
            out[r] = float(np.mean(ls))
        N.alinks = real_alinks
        return out

    rows = []
    for seed in (int(s) for s in args.seeds.split(",")):
        spec = dataclasses.replace(D.ADraw(), revise=args.revise)
        with torch.no_grad():
            lk = torch.cat([D.draw_a(A, btk[s], bpl[s], spec, seed=s.start + seed) for s in batches]).float()
        re, dr = bce(None, seed), bce(lk, seed)
        rows.append([dr[r] - re[r] for r in (0.1, 0.5, 0.9)])
        print(f"seed {seed}: " + "  ".join(f"bce{int(r * 100)} real {re[r]:.4f} drawn {dr[r]:.4f}" for r in re), flush=True)
    d = np.array(rows)
    print("drawn - real, mean over seeds: " + "  ".join(f"bce{p} {m:+.4f} (sd {s:.4f})" for p, m, s in
                                                       zip((10, 50, 90), d.mean(0), d.std(0))), flush=True)


if __name__ == "__main__":
    main()
