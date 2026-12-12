# Does stage A use the colour count it is given (owner 2026-11-21)? A gets the window's colour count as a global token
# (links_mdm3 CNT=1; the chain feeds it the scene prior's drawn count), but its eval reads held BCE at 50% hidden 0.0576
# with the count and 0.0573 without: at 50% the known links already say the detail density. The count can only pay
# where little is known, where A's error is made (part 17). On the 256 bench windows' real links and plans:
#   1. held BCE at 50/90/99/100% hidden with the real count, none (0, trained 15% of the time), half and double, paired
#      (one generator per rate, so every arm hides the same links);
#   2. draws from all hidden (KEEP 0, A's 512 steps, T 1) of the first NDRAW windows under each count: does the drawn
#      region count (components of all four link kinds, B's regions) follow the count it was given?
# DRAWONLY=1 skips part 1. COLD_A set (with SCHED, e.g. sq): part 2 draws with cold_start.draw_a, the deploy sampler.
# ARMS=real,none limits the count arms. Part 2 also prints the share of single-pixel regions and the median region
# size, drawn against real.
# Env as scratchpad/queue_rp3.sh's A (REGF=1 CNT=1 NL=4 SELF=1 ...) plus CK (A checkpoint, EMA used), NDRAW.
# usage: taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD:$PWD/scratchpad CUDA_VISIBLE_DEVICES= DEV=cpu <A env>
#        CK=scratchpad/linksrp3/best.pt .venv/bin/python probes/palette/count_use_read.py
import json
import os
import pickle
import sys

import numpy as np
import torch
from torch import nn

os.environ.setdefault("LINKS", "1")
os.environ.setdefault("KEEP", "0")
sys.path[:0] = [".", "scratchpad", os.path.dirname(os.path.abspath(__file__))]
import links_mdm3 as L3  # noqa: E402
from mdm import OUTT, PK, G  # noqa: E402


def main():
    import g10e_flow as F
    import l2_ar as L2
    import link_ladder as LL
    import tok as T
    from links_reg import labels, make_net
    from pad.gen.colour import from_oklab
    sys.path[:0] = [".", "scratchpad"]  # link_ladder put probes/palette first, whose g10_flow / l2_ar are the old 128 px ones
    torch.set_num_threads(int(os.environ.get("THREADS", "12")))
    dev, NDRAW = "cpu", int(os.environ.get("NDRAW", "64"))
    b, _ = L2.bench(dev)
    data_ = {r[0]: r[1] for r in pickle.load(open(f"{F.G.BENCH}/data.pkl", "rb"))}
    btk = np.full((len(b["real"]), G, G), OUTT, np.int64)
    for j, i in enumerate(json.load(open(F.G.BENCH_IDS))):
        h, w = data_[i].shape[:2]
        ch, cw = min(h, G) // 2 * 2, min(w, G) // 2 * 2
        y, x = (h - ch) // 2, (w - cw) // 2
        btk[j, :ch, :cw] = T.tokens(np.ascontiguousarray(data_[i][..., :3]))[0][y:y + ch, x:x + cw]
    del data_
    bins = b["ins"].repeat_interleave(2, 1).repeat_interleave(2, 2)
    btk = torch.where(bins, torch.from_numpy(btk), OUTT)
    dino = F.Dino(dev)
    KC = nn.functional.normalize(torch.from_numpy(np.load(os.environ["PLAN_K"])).float(), dim=-1)
    bpv = b["pv"][..., 1:].float()

    def plan(tk, ins, pv):  # links_mdm6.train's plan
        lab = pv[torch.arange(len(tk))[:, None, None], tk.clamp(max=OUTT - 1)]
        im = torch.where(ins[..., None], (from_oklab(lab) + 1) / 2, 0.5).permute(0, 3, 1, 2)
        c = (nn.functional.normalize(dino(im).float(), dim=-1) @ KC.T).argmax(-1).view(-1, 16, 16)
        return torch.where(nn.functional.avg_pool2d(ins[:, None].float(), G // 16)[:, 0] > 0.5, c, PK)

    with torch.no_grad():
        bpl = torch.cat([plan(btk[i:i + 64], bins[i:i + 64], bpv[i:i + 64]) for i in range(0, len(btk), 64)])
    del dino
    net = make_net().eval()
    ck = torch.load(os.environ["CK"], map_location=dev)
    net.load_state_dict({k[7:]: v for k, v in ck["ema"].items() if k.startswith("module.")})
    print(f"A {os.environ['CK']} (step {ck['step']}, {ck['t'] / 60:.0f} train-min); {len(btk)} bench windows", flush=True)
    ncol = L3.ncol
    real_cnt = ncol(btk)
    arms = {"real": lambda c: c, "none": lambda c: torch.zeros_like(c), "half": lambda c: (c // 2).clamp(1, 64),
            "double": lambda c: (c * 2).clamp(1, 64)}
    arms = {k: arms[k] for k in os.environ.get("ARMS", ",".join(arms)).split(",")}  # e.g. ARMS=real for a T sweep

    def nreg(lk, ins):
        lab = labels(lk > 0.5, ins)
        return ((lab.flatten(1) == torch.arange(G * G)) & ins.flatten(1)).sum(1).float()

    print(f"real colour count {float(real_cnt.float().mean()):.1f}, real regions a window "
          f"{float(nreg(L3.alinks(btk), btk != OUTT).mean()):.1f}", flush=True)
    for rate in () if os.environ.get("DRAWONLY") else (0.5, 0.9, 0.99, 1.0):
        out = {}
        for name, f in arms.items():
            L3.ncol = lambda m, f=f: f(ncol(m))
            with torch.no_grad():
                out[name] = np.array([[float(L3.loss(net, btk[i:i + 64], bpl[i:i + 64], torch.Generator().manual_seed(s), rate))
                                       for i in range(0, len(btk), 64)] for s in range(4)]).ravel()
        d = {k: out[k] - out["real"] for k in arms if k != "real"}
        print(f"held BCE at {rate:.0%} hidden: real count {out['real'].mean():.4f}; minus real (mean +- 95% CI over "
              f"{len(out['real'])} batches): " + "  ".join(f"{k} {v.mean():+.4f}+-{1.96 * v.std() / len(v) ** .5:.4f}" for k, v in d.items()),
              flush=True)
    tk, pl = btk[:NDRAW], bpl[:NDRAW]
    ins = tk != OUTT
    base = None
    draw = LL.draw_kept
    if "COLD_A" in os.environ:
        import cold_start as CS
        draw = CS.draw_a
    print(f"draw: {'cold_start.draw_a COLD_A ' + os.environ['COLD_A'] if 'COLD_A' in os.environ else 'draw_kept T 1'}, "
          f"SCHED {LL.SCHED}", flush=True)

    def sizes(lk, ins):  # share of 1-px regions, median region size (pooled over windows)
        lab = labels(lk > 0.5, ins)
        sz = torch.cat([torch.bincount(lab[i][ins[i]].flatten(), minlength=G * G) for i in range(len(lab))])
        sz = sz[sz > 0].float()
        return float((sz == 1).float().mean()), float(sz.median())

    rs1, rmed = sizes(L3.alinks(tk), ins)
    print(f"real regions: share 1 px {rs1:.3f}, median size {rmed:.0f}", flush=True)
    for name, f in arms.items():
        L3.ncol = lambda m, f=f: f(ncol(m))
        # A's steps are ASTEPS (links_mdm6.evaluate); the draw's default L3.STEPS is DSTEPS, B's 16 steps, which
        # fragmented every region read before 2026-11-21 20:00 (259 regions against 161 at 512 steps)
        lks = torch.cat([draw(net, tk[i:i + 16], pl[i:i + 16], steps=int(os.environ["ASTEPS"]), seed=i) for i in range(0, NDRAW, 16)])
        r = nreg(lks, ins)
        s1, med = sizes(lks, ins)
        lreal = nreg(L3.alinks(tk), ins).clamp(min=1).log()
        lr = r.clamp(min=1).log() - lreal
        # a constant link bias moves every window alike; a slope below 1 means A over-draws simple windows and
        # under-draws busy ones, which only a per-window input (the region count) can fix
        sl = np.polyfit(lreal.numpy(), r.clamp(min=1).log().numpy(), 1)[0]
        print(f"  per window: slope of log drawn on log real regions {sl:.3f}, corr {float(np.corrcoef(lreal, r.clamp(min=1).log())[0, 1]):.3f}", flush=True)
        base = r if base is None else base
        print(f"draws ({NDRAW} windows), count {name}: regions a window {float(r.mean()):.1f}, log(drawn / real regions) "
              f"{float(lr.mean()):+.3f}+-{1.96 * float(lr.std()) / NDRAW ** .5:.3f}, log(drawn / real-count draw) "
              f"{float((r.clamp(min=1).log() - base.clamp(min=1).log()).mean()):+.3f}; share 1 px {s1:.3f}, median size {med:.0f}", flush=True)
    L3.ncol = ncol


if __name__ == "__main__":
    main()
