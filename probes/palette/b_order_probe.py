# B's commit order under region fill (docs .../8-any-vs-raster/16-region-b-and-dither.md). draw_c commits pixels in a
# random order, so a 1-px region drawn early is coloured before anything around it is known: on the real links 68% of
# B's small regions take a colour that appears nowhere within 2 px, against 44% real (dither_probe.py, AUC 0.80).
# BORDER=size commits by region size, largest first and dots last, so each dot sees its surroundings. BORDER=dots keeps
# the random order for regions over 4 px and commits the dots after them (size order cost 0.9 DINO FD on seed 100).
# Runs links_mdm5's eval with draw_c swapped (env as for scratchpad/cpu_an/oracle/chain.sh, ORACLE=1 for real links).
import os
import runpy
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import links_diag as D  # noqa: E402


@torch.no_grad()
def draw_sized(net, pv, ins, allow, pl, lk, steps=None, seed=0):
    """links_diag.draw_c with the commit order by region size; ponytail: a copy of draw_c's loop, merge into it once
    no running job imports links_diag"""
    steps = steps or D.mdm.STEPS
    dev = ins.device
    g = torch.Generator(dev).manual_seed(seed)
    b, G, OUTT = len(ins), D.G, D.OUTT
    m, known = torch.where(ins, 0, OUTT), torch.zeros_like(ins)
    lab = torch.zeros(b, G, G, dtype=torch.long)
    for k, sz in enumerate(D.regions(lk, ins, labels=True)):
        lab[k] = torch.from_numpy(sz) + k * G * G
    lab = lab.to(dev)
    size = torch.bincount(lab.flatten(), minlength=b * G * G)[lab].float()
    bo = os.environ.get("BORDER")  # size: largest first; dots: random, but regions of at most 4 px after all others
    score = torch.rand(ins.shape, generator=g, device=dev) - (size if bo == "size" else 0) + ((size <= 4).float() if bo == "dots" else 0)
    rank = score.masked_fill(~ins, float("inf")).flatten(1).argsort(1).argsort(1).view(ins.shape)
    n = ins.flatten(1).sum(1)[:, None, None]
    v = torch.zeros(lk.shape, dtype=torch.bool, device=dev)
    for ch, (dy, dx) in enumerate(D.OFFS[:lk.shape[-1]]):
        sp, sq = D.pq(dy, dx)
        v[sp + (ch,)] = ins[sp] & ins[sq]
    cut = (lk == 0) & v
    for st in range(steps):
        sel = ins & ~known & (rank >= n * st // steps) & (rank < n * (st + 1) // steps)
        at = sel.nonzero()
        if not len(at):
            continue
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            lo = net(m, pv, known, allow, pl, at, lk[..., :2]).float()
        w, y, x = at.unbind(1)
        forb = torch.zeros(b * G * G, lo.shape[1] + 1, dtype=torch.bool, device=dev)
        for ch, (dy, dx) in enumerate(D.OFFS[:lk.shape[-1]]):
            sp, sq = D.pq(dy, dx)
            ct = cut[sp + (ch,)]
            for P, Q in ((sp, sq), (sq, sp)):
                ok = ct & known[Q] & (lab[P] != lab[Q])
                forb[lab[P][ok], m[Q][ok].clamp(max=lo.shape[1])] = True
        lo = lo.masked_fill(forb[lab[w, y, x]][:, :lo.shape[1]], -1e9)
        c = torch.multinomial(lo.softmax(-1), 1, generator=g)[:, 0]
        col = torch.full((b * G * G,), -1, dtype=torch.long, device=dev)
        col[lab[w, y, x]] = c
        got = col[lab] >= 0
        m = torch.where(got & ins, col[lab].clamp(min=0), m)
        known = known | (got & ins)
    return m


D.draw_c = draw_sized
sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "links_mdm5.py"), "train"]
runpy.run_path(sys.argv[0], run_name="__main__")
