# Inference speed read (owner 2026-11-22): where a deploy step of A goes, and which speedups give identical outputs.
# A's step = links_reg.regfeat (label propagation, a GPU sync an iteration) + the trunk. Inputs: real links of sched3's
# bench dump with the sq known set at a given step (plans and counts random: the trunk's cost does not depend on them).
#  1. per step at a few draw steps: regfeat ms, label iterations, full forward ms (batch 64, and 128 / 256)
#  2. labels warm-started from the previous step's labels (A's known joins only grow, so components only merge and the
#     fixed point - each pixel's smallest component index - is the same): equality and ms over 64 consecutive steps
#  3. torch.compile on the trunk: ms and max |logit| difference against eager
# Env as the A runs (NL=4 SELF=1 CNT=1 REGF=1); CKPT (default scratchpad/linksrp3/best.pt), LNPZ (an npz with real/valid).
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [".", "scratchpad", "probes/palette"]
os.environ.setdefault("LINKS", "1")
import links_mdm3 as L3  # noqa: E402
import links_reg as LR  # noqa: E402
from draw_order_probe import schedule  # noqa: E402
from mdm import PK  # noqa: E402

dev = "cuda"


def ms(f, n=5):
    f(); torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return (time.time() - t) / n * 1000


def labels_warm(j, ins, init, cap=1000):
    """links_reg.labels from init labels instead of arange -> (labels, iterations)"""
    b, G = j.shape[:2]
    lab = init.clone()
    for it in range(cap):
        old = lab
        lab = lab.clone()
        for ch, (dy, dx) in enumerate(LR.OFF):
            sa, sb = LR._sl(dy, dx)
            m = j[..., ch][sa]
            mn = torch.minimum(lab[sa], lab[sb])
            lab[sa] = torch.where(m, torch.minimum(lab[sa], mn), lab[sa])
            lab[sb] = torch.where(m, torch.minimum(lab[sb], mn), lab[sb])
        f = lab.view(b, -1)
        for _ in range(3):
            f = f.gather(1, f)
        lab = f.view(b, G, G)
        if torch.equal(lab, old):
            return lab, it + 1
    raise RuntimeError


def main():
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    z = np.load(os.environ.get("LNPZ", "scratchpad/gap1/links_45852_b16_s0.npz"))
    real, v = torch.from_numpy(z["real"]).float().to(dev), torch.from_numpy(z["valid"]).to(dev)
    ins = v.any(-1)
    ins[:, 1:] |= v[:, :-1, :, 1]
    ins[:, :, 1:] |= v[:, :, :-1, 0]
    B = len(real)
    net = LR.make_net().to(dev).eval()
    ck = torch.load(os.environ.get("CKPT", "scratchpad/linksrp3/best.pt"), map_location=dev)["ema"]
    net.load_state_dict({k[7:]: x for k, x in ck.items() if k.startswith("module.")})
    g = torch.Generator(dev).manual_seed(0)
    pl = torch.randint(0, PK, (B, 16, 16), device=dev, generator=g)
    cnt = torch.randint(1, 65, (B,), device=dev, generator=g)
    rank = torch.rand(v.shape, generator=g, device=dev).masked_fill(~v, 2).flatten(1).argsort(1).argsort(1).view(v.shape)
    n = v.flatten(1).sum(1)
    cum = torch.tensor(np.stack([np.r_[0, schedule(int(k), 512, "sq")] for k in n.tolist()]), device=dev)
    vv = L3.valid(torch.where(ins, 0, L3.OUTT))

    def state(t, sl=slice(0, 64)):
        kn = (v[sl] & (rank[sl] < cum[sl, t, None, None, None])).float()
        lk = real[sl] * kn
        soft = torch.rand(lk.shape, device=dev, generator=g) * (1 - kn)
        at = (v[sl] & (kn == 0)).any(-1).nonzero()
        return lk, kn, ins[sl], pl[sl], at, soft, cnt[sl]

    ac = torch.autocast("cuda", torch.bfloat16)
    print("1. one A step (batch 64): regfeat / full forward ms, label iterations from arange", flush=True)
    with torch.no_grad(), ac:
        for t in (1, 64, 128, 256, 384, 500):
            lk, kn, i_, p_, at, soft, c_ = state(t)
            _, it = labels_warm((lk > 0.5) & (kn > 0.5) & vv[:64], i_, torch.arange(64 * 64, device=dev).view(1, 64, 64).expand(64, 64, 64))
            rf = ms(lambda: LR.regfeat(lk, kn, i_, vv[:64]))
            fw = ms(lambda: net(lk, kn, i_, p_, at, soft, c_))
            print(f"  step {t}: known {float(kn.sum() / v[:64].sum()):.3f}  regfeat {rf:.1f} ms ({it} iterations)  forward {fw:.1f} ms", flush=True)
        for bs in (128, 256):
            lk, kn, i_, p_, at, soft, c_ = state(256, slice(0, bs))
            fw = ms(lambda: net(lk, kn, i_, p_, at, soft, c_), 3)
            print(f"  batch {bs} at step 256: forward {fw:.1f} ms = {fw * 64 / bs:.1f} ms per 64 windows", flush=True)

    print("2. labels warm-started over consecutive sq steps (64 windows)", flush=True)
    with torch.no_grad():
        for t0 in (0, 100, 300):
            prev, same, tc, tw, ic, iw = None, True, 0.0, 0.0, 0, 0
            for t in range(t0, t0 + 64):
                kn = (v[:64] & (rank[:64] < cum[:64, t, None, None, None]))
                j = (real[:64] > 0.5) & kn & vv[:64]
                torch.cuda.synchronize(); a = time.time()
                cold, i1 = labels_warm(j, ins[:64], torch.arange(64 * 64, device=dev).view(1, 64, 64).expand(64, 64, 64))
                torch.cuda.synchronize(); bb = time.time()
                warm, i2 = labels_warm(j, ins[:64], cold if prev is None else prev)
                torch.cuda.synchronize(); c = time.time()
                same &= torch.equal(cold, warm) and torch.equal(cold, LR.labels(j, ins[:64]))
                prev, tc, tw, ic, iw = warm, tc + bb - a, tw + c - bb, ic + i1, iw + i2
            print(f"  steps {t0}-{t0 + 63}: identical {same}  cold {tc / 64 * 1000:.1f} ms ({ic / 64:.0f} it)  warm {tw / 64 * 1000:.1f} ms ({iw / 64:.1f} it)", flush=True)

    print("3. torch.compile of the trunk blocks", flush=True)
    with torch.no_grad(), ac:
        lk, kn, i_, p_, at, soft, c_ = state(256)
        ref = net(lk, kn, i_, p_, at, soft, c_).float()
        e0 = ms(lambda: net(lk, kn, i_, p_, at, soft, c_))
        for blk in net.blocks:
            blk.forward = torch.compile(blk.forward)
        out = net(lk, kn, i_, p_, at, soft, c_).float()
        e1 = ms(lambda: net(lk, kn, i_, p_, at, soft, c_))
        print(f"  eager {e0:.1f} ms  compiled blocks {e1:.1f} ms  max |dlogit| {float((out - ref).abs().max()):.4f}  "
              f"decisions flipped {float(((out > 0) != (ref > 0)).float().mean()):.5f}", flush=True)
        for blk in net.blocks:
            del blk.forward

    print("4. the full sq 512 draw (link_ladder.draw_kept, 64 windows): plain against fast.py's labels", flush=True)
    os.environ.setdefault("KEEP", "0"); os.environ.setdefault("SCHED", "sq")
    import link_ladder
    from mdm import OUTT
    m = torch.where(ins[:64], 0, OUTT)  # draw_kept reads only the inside flag at KEEP 0, and the count from ncol
    res = {}
    for name in ("plain", "fast"):
        if name == "fast":
            import fast  # noqa: F401  patches LR.labels
        torch.manual_seed(7)  # regfeat's region ids come from the global generator
        torch.cuda.synchronize(); t = time.time()
        res[name] = link_ladder.draw_kept(net, m, pl[:64], steps=512, seed=3)
        torch.cuda.synchronize(); res[name + "_s"] = time.time() - t
    print(f"  plain {res['plain_s']:.1f} s  fast {res['fast_s']:.1f} s  identical {torch.equal(res['plain'], res['fast'])}", flush=True)


if __name__ == "__main__":
    main()
