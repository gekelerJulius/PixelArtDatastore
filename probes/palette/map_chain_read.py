# Why A's carried soft map helps, and whether it is calibrated (docs .../8-any-vs-raster/22-a-drifts-on-its-own-draws.md).
# soft1/soft2: the map carried through the 512-step draw is worth DINO FD 18.6 -> 6.5, mostly as memory; but deploy
# draws join 0.737 of links against real 0.683 (0.704 with the map off), while A is calibrated on real context with a
# first-guess map, which is all training shows. This walks A's deploy order (sq, 512 steps) on the bench windows and, at
# a few steps, scores three predictions for the still-hidden links at the same mask:
#   carried - the chain's own pass (its map made by the previous step's pass, as deployed)
#   fresh   - a map-free pass, then one on its map (as trained, 50% of batches)
#   off     - a map-free pass (the other 50%)
# against the window's real links: BCE, mean p(join) against the real join share, p(join) on real cuts and on real
# joins, ECE (10 bins), entropy. CHAIN=tf commits the real links (teacher forced: inference quality given true
# context, the state chain_soft.py trained on); CHAIN=free commits A's own samples (deploy). In free mode a hidden
# link's real value is a different layout's, so only the shares (mean p, committed join share) compare.
# Env as probes/palette/link_ladder.py with SWEEP=512:1.0 KEEP=0 SCHED=sq; exits after the link draw (no B, no images).
# The latent fork: .venv/bin/python probes/palette/latent_carry.py probes/palette/map_chain_read.py (its carry is
# saved and restored around the extra passes, so the chain is undisturbed).
import os
import runpy
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import link_ladder as LL  # noqa: E402
from draw_order_probe import schedule  # noqa: E402

L3 = LL.L3
MODE = os.environ.get("CHAIN", "tf")
CK = (1, 16, 64, 128, 192, 256, 320, 384, 448, 500)
NCHUNK = int(os.environ.get("NCHUNK", "4"))  # the bench's 256 windows come in 4 draw calls of 64
ACC = defaultdict(lambda: np.zeros(31))  # n, bce, p, y, p(1-y), 1-y, py, y, ent, committed joins, committed, ece counts, ece sum p
CALLS = [0]


def acc(key, lo, y, kn_real=None):
    p = lo.sigmoid().double()
    y = y.double()
    a = ACC[key]
    a[0] += len(p)
    a[1] += float(torch.nn.functional.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), y, reduction="sum"))
    a[2] += float(p.sum()); a[3] += float(y.sum())
    a[4] += float((p * (1 - y)).sum()); a[5] += float((1 - y).sum())
    a[6] += float((p * y).sum()); a[7] += float(y.sum())
    q = p.clamp(1e-6, 1 - 1e-6)
    a[8] += float(-(q * q.log2() + (1 - q) * (1 - q).log2()).sum())
    if kn_real is not None:
        a[9] += kn_real[0]; a[10] += kn_real[1]
    b = (p * 10).long().clamp(max=9)
    for i in range(10):  # ece bins: count, sum p, sum y
        m = b == i
        a[11 + i] += float(m.sum()); a[21 + i] += float(p[m].sum())
        ACC[key + ("y",)][i] += float(y[m].sum())


def report():
    print(f"map_chain_read CHAIN={MODE}: step, arm | hidden links, BCE, mean p(join) vs real share, p on real cuts, "
          "p on real joins, ECE, entropy bits | committed join share", flush=True)
    for key in sorted(k for k in ACC if len(k) == 2):
        a, ys = ACC[key], ACC[key + ("y",)]
        n = a[0]
        ece = sum(abs(a[21 + i] - ys[i]) for i in range(10)) / n
        cj = f"{a[9] / a[10]:.3f}" if a[10] else "-"
        print(f"chain {MODE} step {key[0]:3d} {key[1]:7s} | n {n:.0f}  bce {a[1] / n:.4f}  p {a[2] / n:.3f} vs {a[3] / n:.3f}"
              f"  cut {a[4] / a[5]:.3f}  join {a[6] / a[7]:.3f}  ece {ece:.4f}  ent {a[8] / n:.3f} | committed {cj}", flush=True)


@torch.no_grad()
def draw(net, ins_m, pl, steps=L3.STEPS, temp=1.0, seed=0, bias=0.0):
    dev = ins_m.device
    g = torch.Generator(dev).manual_seed(seed)
    v = L3.valid(ins_m)
    real = L3.alinks(ins_m)
    soft = None
    cnt = L3.ncol(ins_m) if L3.CNT else None
    rank = torch.rand(v.shape, generator=g, device=dev).masked_fill(~v, 2).flatten(1).argsort(1).argsort(1).view(v.shape)
    n = v.flatten(1).sum(1)
    cum = torch.tensor([[0, *schedule(int(k), steps, "sq")] for k in n.tolist()], device=dev)
    kn, lk = torch.zeros_like(real), torch.zeros_like(real)
    b0 = net.blocks[0]
    ins = ins_m != L3.OUTT

    def run(sf):
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            return net(lk, kn, ins, pl, at, sf, cnt).float()

    for st in range(steps):
        sel = v & (rank >= cum[:, st, None, None, None]) & (rank < cum[:, st + 1, None, None, None])
        at = (v & (kn == 0)).any(-1).nonzero()
        if not len(at):
            continue
        lo = run(soft)
        w, y_, x_ = at.unbind(1)
        if st in CK:
            hm = (v & (kn == 0))[w, y_, x_]
            yt = real[w, y_, x_][hm]
            com = v & (kn > 0)
            kr = (float(lk[com].sum()), float(com.sum()))
            acc((st, "carried"), lo[hm], yt, kr)
            keep = getattr(b0, "prev", None)  # the latent carry: extra passes must not overwrite the chain's tokens
            lo_off = run(None)
            lo_fr = run(torch.zeros_like(lk).index_put_((w, y_, x_), lo_off.sigmoid() * (1 - kn[w, y_, x_])))
            if hasattr(b0, "prev"):
                b0.prev = keep
            acc((st, "fresh"), lo_fr[hm], yt)
            acc((st, "off"), lo_off[hm], yt)
        soft = torch.zeros_like(lk)
        soft[w, y_, x_] = lo.sigmoid() * (1 - kn[w, y_, x_])
        s = sel[w, y_, x_]
        if MODE == "tf":
            val = real[w, y_, x_]
        else:
            val = (torch.rand(lo.shape, generator=g, device=dev) < ((lo + bias) / temp).sigmoid()).float()
        lk[w, y_, x_] = torch.where(s, val, lk[w, y_, x_])
        kn = kn + sel.float()
    CALLS[0] += 1
    if CALLS[0] == NCHUNK:
        report()
        raise SystemExit(0)
    return lk


if __name__ == "__main__":
    LL.D.draw_c = LL.draw_reg
    L3.draw = draw
    sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "links_mdm6.py"), "train"]
    runpy.run_path(sys.argv[0], run_name="__main__")
