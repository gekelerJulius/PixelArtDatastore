# Where does stage A's loss sit (2026-11-22, part 21)? A's held BCE moved 0.0582 to 0.0576 over 9 train-hours while
# DINO FD bounced 7.1-7.9, and the image tell is its layout and shapes (part 19). If the BCE is spent on easy links
# (inside big regions), the loss barely sees what the critics see; if the early decisions (99% hidden) are badly
# calibrated, A commits confident errors it never revises. On the 256 bench windows' real links and plans, at 50 / 90 /
# 99% hidden, A sees its own first guess as the soft map (as every deploy step does). Per real link class:
#   deep  a join whose two pixels touch no cut (region interior)
#   edge  a join with a pixel on a region boundary
#   cut   a cut (the two pixels differ)
#   small either pixel in a real region of at most 4 px (overrides the others)
# PLANDROP=1 feeds the plan's dropout token instead; RATES=0.5,0.9,0.99 the hide rates.
# share of hidden links, mean BCE, share of the total BCE, mean p against mean y, and ECE (10 bins).
# usage: taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD:$PWD/scratchpad CUDA_VISIBLE_DEVICES= <A env as
#        queue_rp3.sh> CK=scratchpad/linksrp3/best.pt .venv/bin/python probes/palette/loss_split_read.py
import json
import os
import pickle
import sys

import numpy as np
import torch
from torch import nn

os.environ.setdefault("LINKS", "1")
sys.path[:0] = [".", "scratchpad", os.path.dirname(os.path.abspath(__file__))]
import links_mdm3 as L3  # noqa: E402
from mdm import OUTT, PK, G, RP  # noqa: E402


def classes(lk, v, ins):
    """(b, G, G, NL) long: 0 deep, 1 edge, 2 cut, 3 small; -1 where the link does not exist"""
    from links_reg import labels, OFF
    lab = labels((lk > 0.5) & v, ins)
    b = len(lk)
    gl = lab + torch.arange(b)[:, None, None] * G * G
    size = torch.bincount(gl[ins], minlength=b * G * G)[gl]  # (b, G, G) region size of each pixel
    four = (lk[..., :2] > 0.5) | ~v[..., :2]  # right, down: joined or absent
    p = nn.functional.pad(four.permute(0, 3, 1, 2).float(), (1, 1, 1, 1), value=1.0).permute(0, 2, 3, 1) > 0.5
    interior = four.all(-1) & p[:, 1:-1, :-2, 0] & p[:, :-2, 1:-1, 1]  # pixel's right, down, left, up all joined
    c = torch.full(lk.shape, -1, dtype=torch.long)
    for ch, (dy, dx) in enumerate(OFF[:lk.shape[-1]]):
        ys, xs = slice(0, G - dy), slice(max(0, -dx), G - max(0, dx))
        ye, xe = slice(dy, G), slice(max(0, dx), G - max(0, -dx))
        both_int = interior[:, ys, xs] & interior[:, ye, xe]
        small = (size[:, ys, xs] <= 4) | (size[:, ye, xe] <= 4)
        y = lk[:, ys, xs, ch] > 0.5
        k = torch.where(y, torch.where(both_int, 0, 1), 2)
        k = torch.where(small, 3, k)
        c[:, ys, xs, ch] = torch.where(v[:, ys, xs, ch], k, -1)
    return c


def ece(p, y, nb=10):
    i = (p * nb).long().clamp(max=nb - 1)
    n = torch.bincount(i, minlength=nb).float()
    sp, sy = torch.zeros(nb).index_add_(0, i, p), torch.zeros(nb).index_add_(0, i, y)
    return float(((sp - sy).abs()).sum() / len(p))


def main():
    import g10e_flow as F
    import l2_ar as L2
    import tok as T
    from links_reg import make_net
    from pad.gen.colour import from_oklab
    sys.path[:0] = [".", "scratchpad"]
    torch.set_num_threads(int(os.environ.get("THREADS", "12")))
    b, _ = L2.bench("cpu")
    data_ = {r[0]: r[1] for r in pickle.load(open(f"{F.G.BENCH}/data.pkl", "rb"))}
    btk = np.full((len(b["real"]), G, G), OUTT, np.int64)
    for j, i in enumerate(json.load(open(F.G.BENCH_IDS))):  # count_use_read.py's bench windows
        h, w = data_[i].shape[:2]
        ch, cw = min(h, G) // 2 * 2, min(w, G) // 2 * 2
        y, x = (h - ch) // 2, (w - cw) // 2
        btk[j, :ch, :cw] = T.tokens(np.ascontiguousarray(data_[i][..., :3]))[0][y:y + ch, x:x + cw]
    del data_
    bins = b["ins"].repeat_interleave(2, 1).repeat_interleave(2, 2).cpu()
    btk = torch.where(bins, torch.from_numpy(btk), OUTT)
    dino = F.Dino("cpu")
    KC = nn.functional.normalize(torch.from_numpy(np.load(os.environ["PLAN_K"])).float(), dim=-1)
    bpv = b["pv"][..., 1:].float().cpu()

    def plan(tk, ins, pv):  # links_mdm6.train's plan
        lab = pv[torch.arange(len(tk))[:, None, None], tk.clamp(max=OUTT - 1)]
        im = torch.where(ins[..., None], (from_oklab(lab) + 1) / 2, 0.5).permute(0, 3, 1, 2)
        c = (nn.functional.normalize(dino(im).float(), dim=-1) @ KC.T).argmax(-1).view(-1, 16, 16)
        return torch.where(nn.functional.avg_pool2d(ins[:, None].float(), G // 16)[:, 0] > 0.5, c, PK)

    with torch.no_grad():
        bpl = torch.cat([plan(btk[i:i + 64], bins[i:i + 64], bpv[i:i + 64]) for i in range(0, len(btk), 64)])
    del dino
    if os.environ.get("PLANDROP"):  # the plan's dropout token (training drops it 10% of the time): how much layout
        bpl = torch.full_like(bpl, PK + 1)  # the plan carries
    net = make_net().eval()
    ck = torch.load(os.environ["CK"], map_location="cpu")
    net.load_state_dict({k[7:]: v for k, v in ck["ema"].items() if k.startswith("module.")})
    lk_all, v_all, ins_all = L3.alinks(btk), L3.valid(btk), btk != OUTT
    cls_all = classes(lk_all, v_all, ins_all)
    names = ["deep", "edge", "cut", "small"]
    print(f"A {os.environ['CK']} (step {ck['step']}, {ck['t'] / 60:.0f} train-min), RP {RP}; {len(btk)} bench windows; "
          "real link classes " + "  ".join(f"{n} {float((cls_all == k).sum() / v_all.sum()):.3f}" for k, n in enumerate(names)),
          flush=True)
    for rate in (float(r) for r in os.environ.get("RATES", "0.5,0.9,0.99").split(",")):
        P, Y, C = [], [], []
        for s in range(2):
            g = torch.Generator().manual_seed(100 + s)
            for i in range(0, len(btk), 64):
                lk, v, ins = lk_all[i:i + 64], v_all[i:i + 64], ins_all[i:i + 64]
                hid = v & (torch.rand(v.shape, generator=g) < rate)
                kn = (v & ~hid).float()
                cnt = L3.ncol(btk[i:i + 64]) if L3.CNT else None
                with torch.no_grad():
                    soft = net(lk, kn, ins, bpl[i:i + 64], None, cnt=cnt).float().sigmoid() * (1 - kn) if L3.SELF else None
                    lo = net(lk, kn, ins, bpl[i:i + 64], None, soft, cnt).float()
                P.append(lo.sigmoid()[hid]); Y.append(lk[hid]); C.append(cls_all[i:i + 64][hid])
        p, y, c = torch.cat(P).clamp(1e-6, 1 - 1e-6), torch.cat(Y), torch.cat(C)
        bce = -(y * p.log() + (1 - y) * (1 - p).log())
        print(f"{rate:.0%} hidden: BCE {float(bce.mean()):.4f} over {len(p)} links, ECE {ece(p, y):.4f}", flush=True)
        for k, n in enumerate(names):
            m = c == k
            print(f"  {n:5s} share {float(m.float().mean()):.3f}  BCE {float(bce[m].mean()):.4f}  of total "
                  f"{float(bce[m].sum() / bce.sum()):.3f}  mean p {float(p[m].mean()):.3f} y {float(y[m].mean()):.3f}  "
                  f"ECE {ece(p[m], y[m]):.4f}", flush=True)


if __name__ == "__main__":
    main()
