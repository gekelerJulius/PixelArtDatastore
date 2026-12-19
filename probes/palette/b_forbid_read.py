# Region B with the region map's own rule enforced (2026-11-22, deploy_gap_read.py): two touching regions are two
# regions only if their colours differ, so a region may not take a committed neighbour's colour, and same-step
# neighbours that drew one colour are redrawn from their own logits under the updated mask (no extra pass). gap1: B
# merged 1.5% of A's cuts at 16 steps and 1.0% at 256 (real 0.02%). A forced pick (every colour forbidden) stays
# allowed. FORBID=0 is plain b_region.draw. Runs probes/palette/fixed_links_read.py with that env.
import os
import runpy
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b_region as BR  # noqa: E402
import mdm  # noqa: E402


@torch.no_grad()
def draw(net, pv, ins, allow, pl, steps=mdm.STEPS, temp=mdm.TEMP, seed=0, lk=None):
    dev, b = ins.device, len(ins)
    g = torch.Generator(dev).manual_seed(seed)
    R = BR.regions(lk, ins, g)
    N, src, nbr = b * BR.GG, R["src"], R["nbr"]
    rank = torch.rand(N, device=dev, generator=g).masked_fill(~R["isreg"], float("inf")).view(b, BR.GG).argsort(1).argsort(1).flatten()
    nreg = R["isreg"].view(b, BR.GG).sum(1).repeat_interleave(BR.GG)
    m, known = torch.where(ins, 0, BR.OUTT), torch.zeros_like(ins)
    col = torch.full((N,), -1, dtype=torch.long, device=dev)
    fixes = 0
    for st in range(steps):
        q = (R["isreg"] & (rank >= nreg * st // steps) & (rank < nreg * (st + 1) // steps)).nonzero()[:, 0]
        if not len(q):
            continue
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            lo = (net(m, pv, known, allow, pl, R, q).float() / temp)
        pos = torch.full((N,), -1, dtype=torch.long, device=dev)
        pos[q] = torch.arange(len(q), device=dev)
        todo = q
        for _ in range(8):
            C = lo.shape[1]
            c = col[nbr]
            ok = (c >= 0) & (c < C)
            forb = torch.zeros(N, C, dtype=torch.bool, device=dev)
            forb[src[ok], c[ok]] = True
            f = forb[todo]
            f &= ~f.all(1, keepdim=True)  # a forced pick
            col[todo] = torch.multinomial(lo[pos[todo]].masked_fill(f, -1e9).softmax(-1), 1, generator=g)[:, 0]
            new = torch.zeros(N, dtype=torch.bool, device=dev)
            new[todo] = True
            bad = new[src] & new[nbr] & (col[src] == col[nbr]) & (src > nbr)  # one loser per same-step pair
            if not bad.any():
                break
            todo = src[bad].unique()
            fixes += len(todo)
            col[todo] = -1
        got = (col[R["gl"]] >= 0) & ins
        m, known = torch.where(got, col[R["gl"]].clamp(min=0), m), got
    print(f"FORBID: {fixes} same-step redraws", flush=True)
    return m


if __name__ == "__main__":
    if os.environ.get("FORBID", "1") == "1":
        BR.draw = draw
    sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixed_links_read.py")]
    runpy.run_path(sys.argv[0], run_name="__main__")
