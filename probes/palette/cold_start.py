# Cold-start temperature for the scene read (docs .../8-any-vs-raster/18-the-plan-read-and-the-scene-prior.md): the
# link ladder put A's error in its early decisions (KEEP 0.3 closes 70% of the gap), and a flat T 0.9 on the prior
# trades DINO for the image-stats tell. So cool only the first decisions: COLD_A / COLD_P = "T0:FRAC[:B]" draw at T0 until
# FRAC of a window's decisions are committed, then at the read's own T. Env as scene_read.py; runs it.
import os
import runpy
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import link_ladder as LL  # noqa: E402
import links_mdm3 as L3  # noqa: E402
import scene_prior as SP  # noqa: E402


def cold(spec):
    """"T0:FRAC[:B]" -> T(done, temp), with T.bias(done): B is a logit bias in the cold phase only (A's links), as an
    every-step bias compounds (part 12); done is the committed share per window"""
    t0, fr, b0 = ([float(x) for x in (spec or "1:0").split(":")] + [0.0])[:3]
    T = lambda done, temp: torch.where(done < fr, t0, temp)  # noqa: E731
    T.bias = lambda done: torch.where(done < fr, b0, 0.0)
    return T


TA, TP = cold(os.environ.get("COLD_A")), cold(os.environ.get("COLD_P"))
# the prior's palette slots apart from its plan cells: a cooled palette loses colours (13 against 20.4 real)
TPAL = cold(os.environ["COLD_PAL"]) if "COLD_PAL" in os.environ else TP


@torch.no_grad()
def draw_p(net, cells_real, geo, c, keep, temp=1.0, seed=0, steps=32, sched="pow:2"):
    """scene_prior.draw with TP's per-window temperature; ponytail: a copy of its loop, a `temp` callable merges it"""
    from draw_order_probe import schedule
    dev, b, NS, NCELL = cells_real.device, len(cells_real), SP.NS, SP.NCELL
    g = torch.Generator(dev).manual_seed(seed)
    pal = torch.full((b, NS), SP.PMASK, device=dev)
    cells = torch.where(cells_real == SP.PK, SP.PK, SP.CMASK)
    free = torch.cat([torch.ones_like(pal, dtype=torch.bool), cells == SP.CMASK], 1)
    rank = torch.rand(free.shape, generator=g, device=dev).masked_fill(~free, 2).argsort(1).argsort(1)
    cum = torch.tensor([[0, *schedule(int(k), steps, sched)] for k in free.sum(1).tolist()], device=dev)
    for k in range(steps):
        lp, lc = net(pal, cells, geo, c, keep)
        done = cum[:, k] / cum[:, -1]
        t, tp = TP(done, temp)[:, None, None], TPAL(done, temp)[:, None, None]
        sel = free & (rank >= cum[:, k, None]) & (rank < cum[:, k + 1, None])
        pp = torch.multinomial((lp.float() / tp).softmax(-1).flatten(0, 1), 1, generator=g).view(b, NS)
        pc = torch.multinomial((lc.float() / t).softmax(-1).flatten(0, 1), 1, generator=g).view(b, NCELL)
        pal, cells = torch.where(sel[:, :NS], pp, pal), torch.where(sel[:, NS:], pc, cells)
    return pal, cells


@torch.no_grad()
def draw_a(net, ins_m, pl, steps=L3.STEPS, temp=1.0, seed=0, bias=0.0):
    """link_ladder.draw_kept at KEEP 0 with TA's per-window temperature (a copy of its loop, as draw_p)"""
    from draw_order_probe import schedule
    assert LL.KEEP == 0 and LL.SCHED != "linear"
    dev = ins_m.device
    g = torch.Generator(dev).manual_seed(seed)
    v = L3.valid(ins_m)
    soft, cnt = None, L3.ncol(ins_m) if L3.CNT else None
    rank = torch.rand(v.shape, generator=g, device=dev).masked_fill(~v, 2).flatten(1).argsort(1).argsort(1).view(v.shape)
    n = v.flatten(1).sum(1)
    cum = torch.tensor([[0, *schedule(int(k), steps, LL.SCHED)] for k in n.tolist()], device=dev)
    kn = torch.zeros_like(v, dtype=torch.float)
    lk = torch.zeros_like(kn)
    for st in range(steps):
        sel = v & (rank >= cum[:, st, None, None, None]) & (rank < cum[:, st + 1, None, None, None])
        at = (v & (kn == 0)).any(-1).nonzero() if L3.SELF else sel.any(-1).nonzero()
        if not len(at):
            continue
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            lo = net(lk, kn, ins_m != L3.OUTT, pl, at, soft, cnt).float()
        if L3.SELF:
            soft = torch.zeros_like(lk)
            soft[at[:, 0], at[:, 1], at[:, 2]] = lo.sigmoid() * (1 - kn[at[:, 0], at[:, 1], at[:, 2]])
        s = sel[at[:, 0], at[:, 1], at[:, 2]]
        done = cum[:, st] / n.clamp(min=1)
        t, cb = TA(done, torch.tensor(float(temp), device=dev))[at[:, 0], None], TA.bias(done)[at[:, 0], None]
        b = (torch.rand(lo.shape, generator=g, device=dev) < ((lo + bias + cb) / t).sigmoid()).float()
        lk[at[:, 0], at[:, 1], at[:, 2]] = torch.where(s, b, lk[at[:, 0], at[:, 1], at[:, 2]])
        kn = kn + sel.float()
    return lk


if __name__ == "__main__":
    print(f"cold start: A {os.environ.get('COLD_A', 'off')}, prior {os.environ.get('COLD_P', 'off')}, palette "
          f"{os.environ.get('COLD_PAL', 'as prior')}", flush=True)
    SP.draw, LL.draw_kept = draw_p, draw_a
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "scene_read.py"), run_name="__main__")
