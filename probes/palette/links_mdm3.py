# links_mdm2 + CNT=1: the window's colour count (1-64, 0 = unknown, dropped 15% of training) is added to the trunk as a global
# token. Why: the count predicts a window's detail density (held-out R2 0.36, about the plan's 0.33) and A is palette-free,
# so it regresses to the mean detail (docs .../12-model-state-and-options.md). INIT_FULL=<links_mdm2 last.pt> forks from it.
# Edge-then-colour, stage A (docs .../8-any-vs-raster/11-stall-diagnosis.md): a masked-diffusion net over the window's
# SAME-COLOUR LINKS (pixel == right neighbour, pixel == down neighbour), palette-free, plan-conditioned. The links are
# the region partition, i.e. where all the edge/speckle decisions live. Stage B (mdm.py LINKS=1, trained on the real
# links) then colours the pixels given the links. Rule 11 holds: a few link variables per step, spread, random order.
#   ./gpu-job.sh links scratchpad/queue129.sh      CUDA_VISIBLE_DEVICES= .venv/bin/python probes/palette/links_mdm.py check
import os, sys, time
import numpy as np
import torch
from torch import nn

os.environ.setdefault("LINKS", "1")  # stage B's net is loaded for the end-to-end eval
sys.path[:0] = [".", "scratchpad", "probes/palette"]
import mdm
from mdm import Block, links, OUTT, PK, G, D, DEPTH, W, RP, used

STEPS = int(os.environ.get("DSTEPS", "256"))
NL = int(os.environ.get("NL", "2"))  # link kinds a pixel: right, down (2), plus down-right, down-left (4: dither, thin diagonals)
CNT = int(os.environ.get("CNT", "0"))  # the colour count as input
SELF = int(os.environ.get("SELF", "0"))  # self-conditioning: the net also sees its own previous link probabilities
OFF = [(0, 1), (1, 0), (1, 1), (1, -1)][:NL]  # (dy, dx) of the pixel each link kind joins to


def alinks(m):
    """(b, 64, 64, NL): mdm.links' right/down, then down-right and down-left when NL is 4"""
    o = links(m)
    if NL == 2:
        return o
    ins = m != OUTT
    d = torch.zeros(*m.shape, 2, device=m.device)
    d[:, :-1, :-1, 0] = ((m[:, :-1, :-1] == m[:, 1:, 1:]) & ins[:, :-1, :-1] & ins[:, 1:, 1:]).float()
    d[:, :-1, 1:, 1] = ((m[:, :-1, 1:] == m[:, 1:, :-1]) & ins[:, :-1, 1:] & ins[:, 1:, :-1]).float()
    return torch.cat([o, d], -1)


class LinkNet(nn.Module):
    """mdm.Net's trunk on (known links, known mask, inside) + the plan; per pixel NL logits"""

    def __init__(s):
        super().__init__()
        s.stem = nn.Conv2d(2 * NL + 1 + NL * SELF, W, 3, padding=1)
        s.c1 = nn.ModuleList([nn.Conv2d(W, W, 3, padding=d, dilation=d) for d in (1, 2, 1)])
        s.down = nn.Conv2d(W, D, 2, 2)
        s.pos = nn.Parameter(torch.randn(1, (G // 2) ** 2, D) * 0.02)
        s.plan = nn.Embedding(PK + 2, D)
        if CNT:
            s.cnt = nn.Embedding(66, D)  # 0 unknown, 1-64 colours; zero start, so a fork from a count-free net begins identical
            nn.init.zeros_(s.cnt.weight)
        s.blocks = nn.ModuleList([Block() for _ in range(DEPTH)])
        s.norm = nn.LayerNorm(D)
        s.up = nn.ConvTranspose2d(D, W, 2, 2)
        s.c2 = nn.ModuleList([nn.Conv2d(W, W, 3, padding=d, dilation=d) for d in (1, 2, 4, 1)])
        s.out = nn.Sequential(nn.GELU(), nn.Linear(W, W), nn.GELU(), nn.Linear(W, NL))

    def forward(s, lk, kn, ins, pl, at, soft=None, cnt=None):
        """lk (b, 64, 64, NL) link values, kn (b, 64, 64, NL) which are known, ins (b, 64, 64), pl (b, 16, 16), at (n, 3)
        or None for every pixel, soft (b, 64, 64, NL) the previous probabilities of the hidden links (SELF)
        -> (n, NL) logits, or (b, 64, 64, NL)"""
        x = [lk * kn, kn, ins[..., None].float()]
        if SELF:
            x.append(torch.zeros_like(lk) if soft is None else soft)
        h = s.stem(torch.cat(x, -1).permute(0, 3, 1, 2))
        for c in s.c1:
            h = h + nn.functional.gelu(c(nn.functional.gelu(h)))
        z = s.down(h).flatten(2).transpose(1, 2) + s.pos
        z = z + s.plan(pl).repeat_interleave(2, 1).repeat_interleave(2, 2).flatten(1, 2)
        if CNT and cnt is not None:
            z = z + s.cnt(cnt)[:, None, :]
        for blk in s.blocks:
            z = blk(z)
        h = h + s.up(s.norm(z).transpose(1, 2).reshape(len(lk), D, G // 2, G // 2))
        for c in s.c2:
            h = h + nn.functional.gelu(c(nn.functional.gelu(h)))
        h = h.permute(0, 2, 3, 1)
        if at is None:
            return s.out(h)
        w, y, x = at.unbind(1)
        return s.out(h[w, y, x])


def ncol(m):
    """(b,) distinct colours among each window's inside pixels"""
    h = torch.zeros(len(m), OUTT + 1, device=m.device)
    h.scatter_(1, m.flatten(1).clamp(max=OUTT), 1.0)
    return h[:, :OUTT].sum(1).long().clamp(1, 64)


def valid(m):
    """(b, 64, 64, NL) the link variables that exist: both pixels inside the window"""
    ins = m != OUTT
    v = torch.zeros(*m.shape, NL, dtype=torch.bool, device=m.device)
    v[:, :, :-1, 0] = ins[:, :, :-1] & ins[:, :, 1:]
    v[:, :-1, :, 1] = ins[:, :-1] & ins[:, 1:]
    if NL == 4:
        v[:, :-1, :-1, 2] = ins[:, :-1, :-1] & ins[:, 1:, 1:]
        v[:, :-1, 1:, 3] = ins[:, :-1, 1:] & ins[:, 1:, :-1]
    return v


def loss(net, m, pl, g=None, rate=None, nmax=16384, cdrop=0.0):
    lk, v = alinks(m), valid(m)
    cnt = ncol(m).masked_fill(torch.rand(len(m), device=m.device, generator=g) < cdrop, 0) if CNT else None
    r = torch.rand(len(m), 1, 1, 1, device=m.device, generator=g) ** (1 / RP) if rate is None else rate
    hid = v & (torch.rand(v.shape, device=m.device, generator=g) < r)
    at4 = hid.nonzero()  # (n, 4): window, y, x, which link
    if len(at4) > nmax:
        at4 = at4[torch.randperm(len(at4), device=m.device, generator=g)[:nmax]]
    kn, soft = (v & ~hid).float(), None
    with torch.autocast(m.device.type, torch.bfloat16, enabled=m.device.type == "cuda"):
        if SELF and torch.rand(1, generator=g, device=m.device) < 0.5:  # self-conditioning: a first, gradient-free guess
            with torch.no_grad():
                soft = net(lk, kn, m != OUTT, pl, None, cnt=cnt).float().sigmoid() * (1 - kn)
        lo = net(lk, kn, m != OUTT, pl, at4[:, :3], soft, cnt).float()
    lo = lo.gather(1, at4[:, 3:])[:, 0]
    return nn.functional.binary_cross_entropy_with_logits(lo, lk[at4[:, 0], at4[:, 1], at4[:, 2], at4[:, 3]])


@torch.no_grad()
def draw(net, ins_m, pl, steps=STEPS, temp=1.0, seed=0, bias=0.0):
    """ins_m (b, 64, 64) tokens only for their inside flag -> (b, 64, 64, 2) drawn links; a linear share of the link
    variables committed per step in a random order per window"""
    dev = ins_m.device
    g = torch.Generator(dev).manual_seed(seed)
    v = valid(ins_m)
    lk, kn = torch.zeros(v.shape, device=dev), torch.zeros(v.shape, device=dev)
    soft = None
    cnt = ncol(ins_m) if CNT else None  # the real window's count (deploy needs a count prior)
    rank = torch.rand(v.shape, generator=g, device=dev).masked_fill(~v, 2).flatten(1).argsort(1).argsort(1).view(v.shape)
    n = v.flatten(1).sum(1)[:, None, None, None]
    for st in range(steps):
        sel = v & (rank >= n * st // steps) & (rank < n * (st + 1) // steps)
        at = (v & (kn == 0)).any(-1).nonzero() if SELF else sel.any(-1).nonzero()  # SELF: every hidden link is re-guessed
        if not len(at):
            continue
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            lo = net(lk, kn, ins_m != OUTT, pl, at, soft, cnt).float()
        if SELF:
            soft = torch.zeros_like(lk)
            soft[at[:, 0], at[:, 1], at[:, 2]] = lo.sigmoid() * (1 - kn[at[:, 0], at[:, 1], at[:, 2]])
        s = sel[at[:, 0], at[:, 1], at[:, 2]]  # (n, NL)
        b = (torch.rand(lo.shape, generator=g, device=dev) < ((lo + bias) / temp).sigmoid()).float()
        cur = lk[at[:, 0], at[:, 1], at[:, 2]]
        lk[at[:, 0], at[:, 1], at[:, 2]] = torch.where(s, b, cur)
        kn = kn + sel.float()
    return lk


def stats(lk, v):
    """link share, and the share of inside pixels with no link at all (a lone pixel: nothing shares its colour)"""
    lk, v = lk[..., :2], v[..., :2]  # the 4-neighbour links, whatever NL is
    ins = v.any(-1)
    p = nn.functional.pad(lk, (0, 0, 1, 1, 1, 1))
    nbl = torch.stack([lk[..., 0], lk[..., 1], p[:, 1:-1, :-2, 0], p[:, :-2, 1:-1, 1]], -1)  # right, down, left, up links
    lone = ins & (nbl.sum(-1) == 0)
    return float(lk[v].mean()), float(lone.sum() / ins.sum())


def warm_start(net, path, dev):
    """load a 2-link, no-SELF stage A's EMA weights: the new stem channels and output rows start at zero"""
    old = {k[7:]: v for k, v in torch.load(path, map_location=dev)["ema"].items() if k.startswith("module.")}
    sd = net.state_dict()
    for k, v in old.items():
        if k == "stem.weight":  # old channels: lk*kn (2), kn (2), inside; new: lk*kn (NL), kn (NL), inside, soft (NL)
            sd[k].zero_()
            for o, n_ in ((0, 0), (1, 1), (2, NL), (3, NL + 1), (4, 2 * NL)):
                sd[k][:, n_] = v[:, o]
        elif k in ("out.3.weight", "out.3.bias"):
            sd[k][:2] = v
        else:
            sd[k] = v
    net.load_state_dict(sd)


def check():
    torch.manual_seed(0)
    net = LinkNet()
    m = torch.randint(0, 8, (2, G, G)); m[1, 40:] = OUTT
    pl = torch.randint(0, PK, (2, 16, 16))
    l = loss(net, m, pl); l.backward()
    d = draw(net.eval(), m, pl, steps=4)
    assert l.isfinite() and (d[~valid(m)] == 0).all() and set(d.unique().tolist()) <= {0.0, 1.0}
    print(f"check ok: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params, loss {float(l):.3f}")


def train():
    import json, pickle
    import l4_ar as L4, l2_ar as L2
    import g10e_flow as F
    import tok as T
    from pad.gen.colour import from_oklab
    torch.set_float32_matmul_precision("high")
    dev, OUT = "cuda", os.environ["LINKS_OUT"]
    TRAIN_S, BATCH = float(os.environ.get("TRAIN_S", "7200")), int(os.environ.get("BATCH", "32"))
    os.makedirs(OUT, exist_ok=True)
    maps, n1, ids, TASTE, PARTS, PV, tr2 = L4.load(dev)
    perm = np.random.default_rng(0).permutation(n1)
    ev, tr = perm[:max(n1 // 100, 64)], perm[max(n1 // 100, 64):]
    pool = np.concatenate([tr, tr2]) if tr2 is not None else tr
    dino = F.Dino(dev)
    KC = nn.functional.normalize(torch.from_numpy(np.load(os.environ["PLAN_K"])).float().to(dev), dim=-1)

    def plan(tk, ins, pv):
        lab = pv[torch.arange(len(tk), device=dev)[:, None, None], tk.clamp(max=OUTT - 1)]
        im = torch.where(ins[..., None], (from_oklab(lab) + 1) / 2, 0.5).permute(0, 3, 1, 2)
        c = (nn.functional.normalize(dino(im).float(), dim=-1) @ KC.T).argmax(-1).view(-1, 16, 16)
        return torch.where(nn.functional.avg_pool2d(ins[:, None].float(), G // 16)[:, 0] > 0.5, c, PK)

    def batch(idx, r):
        tk, ins, _, _ = L4.canvas([maps[i] for i in idx], r, True)
        tk, ins = torch.from_numpy(tk).to(dev), torch.from_numpy(ins).to(dev)
        pv = PV[idx][..., 1:].float()
        return torch.where(ins, tk, OUTT), plan(tk, ins, pv)

    rh = np.random.default_rng(1)
    HB = [batch(ev[i:i + 64], rh) for i in range(0, 256, 64)]
    b, _ = L2.bench(dev)
    reals = [np.asarray(v.convert("RGB") if hasattr(v, "convert") else v)[..., :3] for v in b["real"]]
    clip = L4.Clip(dev, reals)
    data_ = {r_[0]: r_[1] for r_ in pickle.load(open(f"{F.G.BENCH}/data.pkl", "rb"))}
    btk = np.full((len(reals), G, G), OUTT, np.int64)
    for j, i in enumerate(json.load(open(F.G.BENCH_IDS))):
        h, w = data_[i].shape[:2]
        ch, cw = min(h, G) // 2 * 2, min(w, G) // 2 * 2
        y, x = (h - ch) // 2, (w - cw) // 2
        btk[j, :ch, :cw] = T.tokens(np.ascontiguousarray(data_[i][..., :3]))[0][y:y + ch, x:x + cw]
    del data_
    bins = b["ins"].repeat_interleave(2, 1).repeat_interleave(2, 2)
    btk = torch.where(bins, torch.from_numpy(btk).to(dev), OUTT)
    bpv = b["pv"][..., 1:].float()
    bpl = torch.cat([plan(btk[i:i + 64], bins[i:i + 64], bpv[i:i + 64]) for i in range(0, len(btk), 64)])
    ball = used(btk)
    blk, bv = alinks(btk), valid(btk)
    netB = mdm.Net().to(dev).eval()  # stage B (LINKS=1), the trained oracle net
    netB.load_state_dict({k[7:]: v for k, v in torch.load(os.environ["STAGE_B"], map_location=dev)["ema"].items() if k.startswith("module.")})

    net = LinkNet().to(dev)
    if os.environ.get("INIT") and not os.path.exists(f"{OUT}/last.pt"):  # warm start from a 2-link, no-SELF stage A
        warm_start(net, os.environ["INIT"], dev)
        print(f"warm start from {os.environ['INIT']} (NL {NL}, SELF {SELF})", flush=True)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    if os.environ.get("INIT_FULL") and not os.path.exists(f"{OUT}/last.pt"):  # fork: weights only, a fresh optimiser, the clock at 0
        ck0 = torch.load(os.environ["INIT_FULL"], map_location=dev)
        net.load_state_dict(ck0["net"], strict=False); ema.load_state_dict(ck0["ema"], strict=False)
        print(f"fork from {os.environ['INIT_FULL']} (step {ck0['step']}, {ck0['t'] / 60:.0f} train-min), CNT {CNT}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, betas=(0.9, 0.95), weight_decay=0.05)
    step, t_train, best = 0, 0.0, 9e9
    if os.path.exists(f"{OUT}/last.pt"):
        ck = torch.load(f"{OUT}/last.pt", map_location=dev)
        net.load_state_dict(ck["net"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        step, t_train, best = ck["step"], ck["t"], ck["best"]
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params (stage A), batch {BATCH}, real link share "
          f"{float(blk[bv].mean()):.3f}, real lone-pixel share {stats(blk, bv)[1]:.4f}", flush=True)

    def evaluate(bias=0.0, constrained=os.environ.get("CONSTRAINED", "1") == "1"):
        e = ema.module.eval()
        g = torch.Generator(dev).manual_seed(1)
        with torch.no_grad():
            ce = {r_: np.mean([float(loss(e, *hb[:1], hb[1], g, r_)) for hb in HB]) for r_ in (0.1, 0.5, 0.9)}
        print(f"eval step {step} ({t_train / 60:.0f} train-min): held-out link bce at 10/50/90% hidden "
              + " / ".join(f"{v:.4f}" for v in ce.values()), flush=True)
        if CNT:
            with torch.no_grad():
                c0 = np.mean([float(loss(e, hb[0], hb[1], torch.Generator(dev).manual_seed(1), 0.5, cdrop=1.0)) for hb in HB])
            print(f"  count dropped: bce at 50% hidden {c0:.4f}", flush=True)
        t0 = time.time()
        lk = torch.cat([draw(e, btk[i:i + 64], bpl[i:i + 64], seed=i, bias=bias) for i in range(0, len(btk), 64)])
        if os.environ.get("ORACLE"):  # the real links instead: the ceiling of a perfect link generator
            lk = blk
        share, lone = stats(lk, bv)
        np.savez_compressed(f"{OUT}/links_{step}.npz", drawn=lk.bool().cpu().numpy(), real=blk.bool().cpu().numpy(), valid=bv.cpu().numpy())  # for CPU diagnosis
        ts = time.time() - t0
        from links_diag import draw_c  # the links enforced while drawing (CPU diagnosis: 99% obeyed, real partition)
        colour = draw_c if constrained else mdm.draw
        dm = torch.cat([colour(netB, bpv[i:i + 64], bins[i:i + 64], ball[i:i + 64], bpl[i:i + 64], seed=i, lk=lk[i:i + 64, ..., :2] if not constrained else lk[i:i + 64])
                        for i in range(0, len(btk), 64)]).cpu().numpy()
        ims = [T.fill(dm[j, :r_.shape[0], :r_.shape[1]].astype(np.uint8), b["own"][j]) for j, r_ in enumerate(reals)]
        s = b["suite"].cheap(ims)[0]
        s = {"dino_fd32": s["dino_fd32"], "clip_fd32": clip.fd(ims), "struct_auc": F.struct_auc(ims, b["real_f"]),
             "stat_gap": s["stat_gap"], "lone1": L4.lone1(ims)}
        s["clip_probe"], s["dino_probe"] = clip.probe(ims)
        print(f"suite A+B{' constrained' if constrained else ''} bias {bias} step {step}: " + "  ".join(f"{k} {v:.4f}" if k == "lone1" else f"{k} {v:.3f}" for k, v in s.items())
              + f"  (links: share {share:.3f}, lone-pixel {lone:.4f}; real {float(blk[bv].mean()):.3f} / {stats(blk, bv)[1]:.4f}; "
              f"link draw {ts:.0f} s)", flush=True)
        net.train()
        return s["dino_fd32"]

    def save(name):
        torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "t": t_train, "best": best}, f"{OUT}/{name}")

    if os.environ.get("EVAL_ONLY"):  # EVAL_ONLY=bias,bias,...: each with the plain and the constrained colour draw
        for bias in (float(x) for x in os.environ["EVAL_ONLY"].split(",")):
            for c in (False, True):
                evaluate(bias, c)
        return
    rng = np.random.default_rng(step + 7)
    last_save, next_ev = t_train, (1800 if t_train < 1800 else (t_train // 3600 + 1) * 3600)
    net.train()
    while True:
        t0 = time.time()
        m, pl = batch(rng.choice(pool, BATCH), rng)
        l = loss(net, m, torch.where(torch.rand(len(pl), 1, 1, device=dev) < 0.1, PK + 1, pl), cdrop=0.15)
        opt.zero_grad(set_to_none=True); l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); ema.update_parameters(net)
        step += 1; t_train += time.time() - t0
        if step % 100 == 0:
            print(f"step {step} ({t_train / 60:.1f} train-min): loss {float(l):.4f}", flush=True)
        stop = os.path.exists(f"{OUT}/stop") or t_train >= TRAIN_S
        if t_train - last_save >= 1800 or stop or t_train >= next_ev:  # saved before the eval, so an eval crash loses no training
            save("last.pt"); last_save = t_train
        if t_train >= next_ev or stop:
            fd = evaluate()
            next_ev = (t_train // 3600 + 1) * 3600
            if fd < best:
                best = fd; save("best.pt")
        if stop:
            print(f"done at step {step}, best A+B dino_fd32 {best:.3f}", flush=True)
            return


if __name__ == "__main__":
    check() if sys.argv[1] == "check" else train()
