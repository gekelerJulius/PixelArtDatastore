# Is the carried map's over-confidence part of its gain? (docs .../8-any-vs-raster/22-a-drifts-on-its-own-draws.md)
# map_chain_read.py: on teacher-forced chains the carried map makes A's guesses over-confident (ECE 0.03 at steps
# 64-128, fresh 0.004) and lifts p(join) at step 1 (0.698, map-free 0.685), while the carried draw is worth DINO FD 15
# -> 6.3 over a fresh map. This fits a per-step-band temperature and bias to the carried logits on teacher-forced chains
# of the HELD windows (the ones the held BCE uses, never the bench), then draws the bench with them:
#   CAL=fit                  the held chains -> CAL_FILE (npz: band edges, temperature, bias), prints the fit's ECE
#   CAL=apply CAL_ARM=sample sampling reads sigmoid(lo / T + b); the map stays A's raw output, as trained
#   CAL=apply CAL_ARM=both   the map is made from the calibrated logits too
#   CAL=apply CAL_ARM=none   the plain deploy draw on this code path (the paired control)
# Env as probes/palette/link_ladder.py with SWEEP=512:1.0 KEEP=0 SCHED=sq.
import os
import runpy
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import link_ladder as LL  # noqa: E402
from draw_order_probe import schedule  # noqa: E402

L3 = LL.L3
CAL, ARM, FILE = os.environ.get("CAL", "fit"), os.environ.get("CAL_ARM", "sample"), os.environ.get("CAL_FILE")
EDGES = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128, 192, 256, 320, 384, 448, 512])  # bands of draw steps
NSUB = 4096  # links kept per window batch and step for the fit
HELD, KEEP, CALLS = [], [], [0]
_loss = L3.loss


def held_loss(net, m, pl, *a, **k):  # the evaluate's held BCE runs first: keep its held windows
    if len(HELD) < 4 and not any(m is h[0] for h in HELD):
        HELD.append((m, pl))
    return _loss(net, m, pl, *a, **k)


def fit_band(lo, y):
    """temperature and bias minimising BCE of sigmoid(lo / T + b)"""
    a, b = torch.zeros(1, requires_grad=True), torch.zeros(1, requires_grad=True)  # T = exp(a)
    opt = torch.optim.LBFGS([a, b], max_iter=100, line_search_fn="strong_wolfe")

    def f():
        opt.zero_grad()
        ls = torch.nn.functional.binary_cross_entropy_with_logits(lo / a.exp() + b, y)
        ls.backward()
        return ls
    opt.step(f)
    return float(a.exp()), float(b)


def ece(p, y):
    bn = (p * 10).long().clamp(max=9)
    return float(sum(abs(p[bn == i].sum() - y[bn == i].sum()) for i in range(10)) / len(p))


@torch.no_grad()
def draw(net, ins_m, pl, steps=L3.STEPS, temp=1.0, seed=0, bias=0.0):
    if CAL == "fit":
        ins_m, pl = HELD[CALLS[0]]
        ins_m, pl = ins_m.clone(), pl.clone()
    else:
        z = np.load(FILE)
        TT, BB = torch.tensor(z["temp"]), torch.tensor(z["bias"])
    dev = ins_m.device
    g = torch.Generator(dev).manual_seed(seed)
    v, real = L3.valid(ins_m), L3.alinks(ins_m)
    soft, cnt = None, (L3.ncol(ins_m) if L3.CNT else None)
    rank = torch.rand(v.shape, generator=g, device=dev).masked_fill(~v, 2).flatten(1).argsort(1).argsort(1).view(v.shape)
    cum = torch.tensor([[0, *schedule(int(k), steps, "sq")] for k in v.flatten(1).sum(1).tolist()], device=dev)
    kn, lk = torch.zeros_like(real), torch.zeros_like(real)
    for st in range(steps):
        sel = v & (rank >= cum[:, st, None, None, None]) & (rank < cum[:, st + 1, None, None, None])
        at = (v & (kn == 0)).any(-1).nonzero()
        if not len(at):
            continue
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            lo = net(lk, kn, ins_m != L3.OUTT, pl, at, soft, cnt).float()
        w, y_, x_ = at.unbind(1)
        if CAL == "fit":
            hm = (v & (kn == 0))[w, y_, x_]
            lh, yh = lo[hm], real[w, y_, x_][hm]
            i = torch.randperm(len(lh), generator=g, device=dev)[:NSUB]
            KEEP.append((st, lh[i].cpu(), yh[i].cpu()))
            lc = lo
        elif ARM != "none":
            k = int(np.searchsorted(EDGES, st, "right")) - 1
            lc = lo / TT[k].to(dev) + BB[k].to(dev)
        else:
            lc = lo
        mp = lc if ARM == "both" else lo
        soft = torch.zeros_like(lk)
        soft[w, y_, x_] = mp.sigmoid() * (1 - kn[w, y_, x_])
        s = sel[w, y_, x_]
        val = real[w, y_, x_] if CAL == "fit" else (torch.rand(lc.shape, generator=g, device=dev) < ((lc + bias) / temp).sigmoid()).float()
        lk[w, y_, x_] = torch.where(s, val, lk[w, y_, x_])
        kn = kn + sel.float()
    CALLS[0] += 1
    if CAL == "fit" and CALLS[0] == 4:
        st = np.array([k[0] for k in KEEP])
        lo_all, y_all = torch.cat([k[1] for k in KEEP]), torch.cat([k[2] for k in KEEP])
        n_ = np.array([len(k[1]) for k in KEEP])
        band = np.repeat(np.searchsorted(EDGES, st, "right") - 1, n_)
        TT, BB = np.ones(len(EDGES) - 1), np.zeros(len(EDGES) - 1)
        print("step_cal fit on the held windows' teacher-forced chains: band | links | T, b | ECE before -> after | "
              "mean p before / after / real", flush=True)
        for k in range(len(EDGES) - 1):
            m_ = torch.from_numpy(band == k)
            if m_.sum() < 1000:
                continue
            lo_k, y_k = lo_all[m_], y_all[m_]
            TT[k], BB[k] = fit_band(lo_k, y_k)
            p0, p1 = lo_k.sigmoid(), (lo_k / TT[k] + BB[k]).sigmoid()
            print(f"  steps {EDGES[k]:3d}-{EDGES[k + 1] - 1:3d} | {int(m_.sum()):8d} | T {TT[k]:.3f} b {BB[k]:+.3f} | "
                  f"{ece(p0, y_k):.4f} -> {ece(p1, y_k):.4f} | {float(p0.mean()):.3f} / {float(p1.mean()):.3f} / "
                  f"{float(y_k.mean()):.3f}", flush=True)
        np.savez(FILE, edges=EDGES, temp=TT, bias=BB)
        print(f"saved {FILE}", flush=True)
        raise SystemExit(0)
    return lk


if __name__ == "__main__":
    LL.D.draw_c = LL.draw_reg
    L3.loss, L3.draw = held_loss, draw
    sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "links_mdm6.py"), "train"]
    runpy.run_path(sys.argv[0], run_name="__main__")
