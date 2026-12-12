"""Does a share-reading B paint its errors late? (bshare1, 2026-11-26.) In training B's known regions carry their real
colours, so the share still owed (shares() minus what is painted) is exact: the hidden regions' colours sum to it. At
draw time B's own earlier errors break that sum, and an exactness-trusting B would push the colours left owed onto the
last regions it paints. bshare1's draws scatter owed colours over small regions, which fits. Here: B on the bench's
real links (16 steps, as deployed), each step's pixel-weighted accuracy against the real colour, its share of rare
colours (under 0.5 % of the window) against the regions' real rare share, and how much of the window's share is
over-painted once the draw is done.

taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.palette.b_step_acc B.pt [B.pt ...]"""
import sys

import numpy as np


def main(paths):
    import torch
    from pad.gen.edgecol import draw as D, nets as N
    from pad.gen.edgecol.eval import load_bench, load_net
    torch.set_num_threads(12)
    bench = load_bench("cpu")
    btk, bins, bpv, bpl = bench["btk"], bench["bins"], bench["bpv"], bench["bpl"]
    d = D.BDraw()
    for p in paths:
        B = load_net(p, "cpu")[0]
        acc, rare, rare_real, px = (np.zeros(d.steps) for _ in range(4))
        over = []
        for i in range(0, len(btk), 64):
            m0, ins, pv, pl = btk[i:i + 64], bins[i:i + 64], bpv[i:i + 64], bpl[i:i + 64]
            allow = N.colstats(m0)
            sh = N.shares(m0)
            israre = (sh > 0) & (sh < 0.005)
            b = len(m0)
            g = torch.Generator().manual_seed(i)
            R = N.regions(N.alinks(m0, 4).float(), ins, g)  # as draw_b, on the real links
            n = b * N.GG
            score = torch.rand(n, generator=g)
            rank = score.masked_fill(~R["isreg"], float("inf")).view(b, N.GG).argsort(1).argsort(1).flatten()
            nreg = R["isreg"].view(b, N.GG).sum(1).repeat_interleave(N.GG)
            tcol = torch.zeros(n, dtype=torch.long)
            tcol[R["gl"][ins]] = m0[ins]
            win = torch.arange(n) // N.GG
            m, known = torch.where(ins, 0, N.OUTT), torch.zeros_like(ins)
            col = torch.full((n,), -1, dtype=torch.long)
            with torch.no_grad():
                for st in range(d.steps):
                    q = (R["isreg"] & (rank >= nreg * st // d.steps) & (rank < nreg * (st + 1) // d.steps)).nonzero()[:, 0]
                    if not len(q):
                        continue
                    lo = B(m, pv, known, allow, pl, R, q).float()
                    col[q] = torch.multinomial((lo / d.temp).softmax(-1), 1, generator=g)[:, 0]
                    w = R["size"][q].float()
                    acc[st] += float((w * (col[q] == tcol[q])).sum())
                    rare[st] += float((w * israre[win[q], col[q]]).sum())
                    rare_real[st] += float((w * israre[win[q], tcol[q]]).sum())
                    px[st] += float(w.sum())
                    got = (col[R["gl"]] >= 0) & ins
                    m, known = torch.where(got, col[R["gl"]].clamp(min=0), m), got
            over.append((N.shares(torch.where(ins, m, N.OUTT)) - sh).clamp(min=0).sum(1).numpy())
        print(p)
        print("  step " + " ".join(f"{s:5d}" for s in range(d.steps)))
        print("  acc  " + " ".join(f"{v:.3f}" for v in acc / px))
        print("  rare " + " ".join(f"{v:.3f}" for v in rare / px))
        print("  real " + " ".join(f"{v:.3f}" for v in rare_real / px))
        print(f"  over-painted share of the window, mean {np.concatenate(over).mean():.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
