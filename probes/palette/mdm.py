# Masked discrete diffusion over pixels (owner, 2026-11-18, 08-the-head-s-view.md): one bidirectional net that
# starts from an all-hidden 64 px window and commits a few pixels per step in a random spread order, so every edge
# is decided with context on all four sides, coarse structure first by construction (early steps see little).
# Trained MaskGIT/MDLM-style: a U(0, 1) share of the inside pixels hidden, CE on them. The DINO plan stays an input
# (dropped 10%), so it compares with the raster chain's oracle arm (real plan) and, dropped, with its prior arm.
# Rule 11: few pixels a step, spread apart, never a block at once. Data, bench, judges: l4_ar's.
#   ./gpu-job.sh mdm scratchpad/queue120.sh    (the env is the trainer's)
#   CUDA_VISIBLE_DEVICES= .venv/bin/python probes/palette/mdm.py check
import os, sys, time
import numpy as np
import torch
from torch import nn

OUTT, PK = 64, int(os.environ.get("PK", "1024"))
D, DEPTH, W = int(os.environ.get("MD", "384")), int(os.environ.get("MDEPTH", "8")), 96
STEPS, TEMP = int(os.environ.get("DSTEPS", "256")), float(os.environ.get("TEMP", "1"))
NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
G = 64  # window
LINKS = int(os.environ.get("LINKS", "0"))  # 1: the real same-colour links (right, down) are an input channel pair, the stage-B oracle of edge-then-colour (part 11)
RP = float(os.environ.get("RP", "1"))  # hide share = U^(1/RP): 1 is the uniform U(0, 1), 2 skews to the high-hidden steps (diagnosis, part 11)


def nbrs(m):
    p = nn.functional.pad(m, (1, 1, 1, 1), value=OUTT)
    return torch.stack([p[:, 1 + dy:1 + dy + G, 1 + dx:1 + dx + G] for dy, dx in NB8], -1)


def used(m):
    u = torch.zeros(len(m), OUTT + 1, dtype=torch.bool, device=m.device)
    u.scatter_(1, m.flatten(1), True)
    return u[:, :OUTT]


def links(m):
    """(b, 64, 64) tokens -> (b, 64, 64, 2) float: the pixel's colour equals its right / down neighbour's, both inside"""
    o = torch.zeros(*m.shape, 2, device=m.device)
    ins = m != OUTT
    o[:, :, :-1, 0] = ((m[:, :, :-1] == m[:, :, 1:]) & ins[:, :, :-1] & ins[:, :, 1:]).float()
    o[:, :-1, :, 1] = ((m[:, :-1] == m[:, 1:]) & ins[:, :-1] & ins[:, 1:]).float()
    return o


class Block(nn.Module):
    """pre-norm attention + MLP through SDPA: nn.TransformerEncoderLayer keeps 1024^2 weights a head in training"""

    def __init__(s, h=6):
        super().__init__()
        s.h, s.n1, s.n2 = h, nn.LayerNorm(D), nn.LayerNorm(D)
        s.qkv, s.o = nn.Linear(D, 3 * D), nn.Linear(D, D)
        s.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(s, z):
        q, k, v = s.qkv(s.n1(z)).view(*z.shape[:2], 3, s.h, -1).permute(2, 0, 3, 1, 4)
        z = z + s.o(nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        return z + s.mlp(s.n2(z))


class Net(nn.Module):
    """full-res dilated convs -> 2x2 patches -> transformer (plan code added per 4x4 block) -> full-res convs ->
    each candidate colour scored with its Oklab and which known neighbours share it (infill.py's head)"""

    def __init__(s):
        super().__init__()
        s.stem = nn.Conv2d(5 + 2 * LINKS, W, 3, padding=1)
        s.c1 = nn.ModuleList([nn.Conv2d(W, W, 3, padding=d, dilation=d) for d in (1, 2, 1)])
        s.down = nn.Conv2d(W, D, 2, 2)
        s.pos = nn.Parameter(torch.randn(1, (G // 2) ** 2, D) * 0.02)
        s.plan = nn.Embedding(PK + 2, D)  # PK: outside, PK + 1: dropped
        s.blocks = nn.ModuleList([Block() for _ in range(DEPTH)])
        s.norm = nn.LayerNorm(D)
        s.up = nn.ConvTranspose2d(D, W, 2, 2)
        s.c2 = nn.ModuleList([nn.Conv2d(W, W, 3, padding=d, dilation=d) for d in (1, 2, 4, 1)])
        s.cand = nn.Sequential(nn.Linear(3 + 8, W), nn.GELU(), nn.Linear(W, W))
        s.out = nn.Sequential(nn.GELU(), nn.Linear(W, W), nn.GELU(), nn.Linear(W, 1))

    def forward(s, m, pv, known, allow, pl, at, lk=None):
        """m (b, 64, 64) tokens (OUTT outside), pv (b, 64, 3) Oklab, known (b, 64, 64), allow (b, 64), pl (b, 16, 16)
        plan codes, at (n, 3) -> logits (n, 64)"""
        ins = m != OUTT
        lab = torch.gather(pv, 1, m.clamp(max=OUTT - 1).flatten(1)[..., None].expand(-1, -1, 3)).view(*m.shape, 3)
        k = (known & ins)[..., None].float()
        h = s.stem(torch.cat([lab * k, ins[..., None].float(), k] + ([lk] if LINKS else []), -1).permute(0, 3, 1, 2))
        for c in s.c1:
            h = h + nn.functional.gelu(c(nn.functional.gelu(h)))
        z = s.down(h).flatten(2).transpose(1, 2) + s.pos
        z = z + s.plan(pl).repeat_interleave(2, 1).repeat_interleave(2, 2).flatten(1, 2)
        for blk in s.blocks:
            z = blk(z)
        h = h + s.up(s.norm(z).transpose(1, 2).reshape(len(m), D, G // 2, G // 2))
        for c in s.c2:
            h = h + nn.functional.gelu(c(nn.functional.gelu(h)))
        w, y, x = at.unbind(1)
        h = h.permute(0, 2, 3, 1)[w, y, x]
        nb = nbrs(torch.where(known, m, OUTT + 1))[w, y, x]  # hidden neighbours match no candidate
        eq = nb[:, None, :] == torch.arange(OUTT, device=m.device)[:, None]
        return s.out(h[:, None] + s.cand(torch.cat([pv[w], eq.float()], -1)))[..., 0].masked_fill(~allow[w], -1e4)


@torch.no_grad()
def draw(net, pv, ins, allow, pl, steps=STEPS, temp=TEMP, seed=0, lk=None):
    """all inside pixels hidden, then a linear share committed each step in a random order per window"""
    dev = ins.device
    g = torch.Generator(dev).manual_seed(seed)
    m = torch.where(ins, 0, OUTT)
    known = torch.zeros_like(ins)
    key = torch.rand(ins.shape, generator=g, device=dev).masked_fill(~ins, 2)
    rank = key.flatten(1).argsort(1).argsort(1).view(ins.shape)
    n = ins.flatten(1).sum(1)[:, None, None]
    for st in range(steps):
        sel = ins & (rank >= n * st // steps) & (rank < n * (st + 1) // steps)
        at = sel.nonzero()
        if not len(at):
            continue
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            lo = net(m, pv, known, allow, pl, at, lk).float()
        m[at[:, 0], at[:, 1], at[:, 2]] = torch.multinomial((lo / temp).softmax(-1), 1, generator=g)[:, 0]
        known = known | sel
    return m


def loss(net, m, pv, pl, g=None, rate=None, nmax=8192):
    ins = m != OUTT
    r = torch.rand(len(m), 1, 1, device=m.device, generator=g) ** (1 / RP) if rate is None else torch.full((len(m), 1, 1), rate, device=m.device)
    hid = ins & (torch.rand(m.shape, device=m.device, generator=g) < r)
    at = hid.nonzero()
    if len(at) > nmax:
        at = at[torch.randperm(len(at), device=m.device, generator=g)[:nmax]]
    with torch.autocast(m.device.type, torch.bfloat16, enabled=m.device.type == "cuda"):
        lo = net(m, pv, ~hid, used(m), pl, at, links(m)).float()
    return nn.functional.cross_entropy(lo, m[at[:, 0], at[:, 1], at[:, 2]])


def check():
    torch.manual_seed(0)
    net = Net()
    m = torch.randint(0, 8, (2, G, G)); m[1, 40:] = OUTT
    pv, pl = torch.randn(2, OUTT, 3), torch.randint(0, PK, (2, 16, 16))
    l = loss(net, m, pv, pl); l.backward()
    assert l.isfinite() and net.stem.weight.grad is not None
    d = draw(net.eval(), pv, m != OUTT, used(m), pl, steps=4, lk=links(m))
    assert ((d == OUTT) == (m == OUTT)).all() and (d[m != OUTT] < 8).all(), "draw fills the inside, from allowed colours"
    print(f"check ok: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params, loss {float(l):.3f}")


def train():
    sys.path[:0] = [".", "scratchpad"]
    import l4_ar as L4, l2_ar as L2
    import g10e_flow as F
    import tok as T
    from pad.gen.colour import from_oklab
    import json, pickle
    torch.set_float32_matmul_precision("high")
    dev, OUT = "cuda", os.environ["MDM_OUT"]
    TRAIN_S, BATCH = float(os.environ.get("TRAIN_S", "14400")), int(os.environ.get("BATCH", "64"))
    os.makedirs(OUT, exist_ok=True)
    maps, n1, ids, TASTE, PARTS, PV, tr2 = L4.load(dev)
    perm = np.random.default_rng(0).permutation(n1)
    ev, tr = perm[:max(n1 // 100, 64)], perm[max(n1 // 100, 64):]  # l4_ar's split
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
        return torch.where(ins, tk, OUTT), pv, plan(tk, ins, pv)

    rh = np.random.default_rng(1)
    HB = [batch(ev[i:i + 64], rh) for i in range(0, 256, 64)]
    # the bench as l4_ar builds it: centre windows of the 256 scenes, top-left on the canvas, their real plans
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
    bins = b["ins"].repeat_interleave(2, 1).repeat_interleave(2, 2)  # l4_ar's in1
    btk = torch.where(bins, torch.from_numpy(btk).to(dev), OUTT)
    bpv = b["pv"][..., 1:].float()
    bpl = torch.cat([plan(btk[i:i + 64], bins[i:i + 64], bpv[i:i + 64]) for i in range(0, len(btk), 64)])
    ball = used(btk)

    net = Net().to(dev)
    if os.environ.get("INIT") and not os.path.exists(f"{OUT}/last.pt"):  # warm start from another run's EMA; a new stem input is zero
        sd = {k[7:]: v for k, v in torch.load(os.environ["INIT"], map_location=dev)["ema"].items() if k.startswith("module.")}
        w = net.stem.weight.data.clone().zero_(); w[:, :sd["stem.weight"].shape[1]] = sd["stem.weight"]; sd["stem.weight"] = w
        net.load_state_dict(sd); print(f"warm start from {os.environ['INIT']}", flush=True)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    opt = torch.optim.AdamW(net.parameters(), 3e-4, betas=(0.9, 0.95), weight_decay=0.05)
    step, t_train, best = 0, 0.0, 9e9
    if os.path.exists(f"{OUT}/last.pt"):
        ck = torch.load(f"{OUT}/last.pt", map_location=dev)
        net.load_state_dict(ck["net"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        step, t_train, best = ck["step"], ck["t"], ck["best"]
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params, {len(pool)} train rows, batch {BATCH}, "
          f"draw {STEPS} steps at T {TEMP:g}; floor (queue119, n 256): dino_fd32 3.55, clip_fd32 1.21", flush=True)

    def evaluate():
        e = ema.module.eval()
        g = torch.Generator(dev).manual_seed(1)
        with torch.no_grad():
            ce = {r_: np.mean([float(loss(e, *hb, g, r_)) for hb in HB]) for r_ in (0.1, 0.5, 0.9)}
        print(f"eval step {step} ({t_train / 60:.0f} train-min): held-out ce at 10/50/90% hidden "
              + " / ".join(f"{v:.4f}" for v in ce.values()), flush=True)
        out = {}
        for arm, pl_ in (("plan", bpl), ("noplan", torch.full_like(bpl, PK + 1))):
            t0 = time.time()
            dm = torch.cat([draw(e, bpv[i:i + 64], bins[i:i + 64], ball[i:i + 64], pl_[i:i + 64], seed=i, lk=links(btk[i:i + 64]))
                            for i in range(0, len(btk), 64)]).cpu().numpy()
            ims = [T.fill(dm[j, :r_.shape[0], :r_.shape[1]].astype(np.uint8), b["own"][j]) for j, r_ in enumerate(reals)]
            ts = time.time() - t0
            s = b["suite"].cheap(ims)[0]
            s = {"dino_fd32": s["dino_fd32"], "clip_fd32": clip.fd(ims), "struct_auc": F.struct_auc(ims, b["real_f"]),
                 "stat_gap": s["stat_gap"], "named_auc": s["named_auc"], "lone1": L4.lone1(ims)}
            s["clip_probe"], s["dino_probe"] = clip.probe(ims)
            print(f"suite {arm} step {step}: " + "  ".join(f"{k} {v:.4f}" if k == "lone1" else f"{k} {v:.3f}" for k, v in s.items())
                  + f"  (real lone1 {L4.lone1(reals):.4f}; draw {ts:.0f} s)", flush=True)
            try:
                from PIL import Image
                pad_ = lambda x: np.pad(np.asarray(x)[..., :3], ((2, 2 + G - x.shape[0]), (2, 2 + G - x.shape[1]), (0, 0)), constant_values=40)
                Image.fromarray(np.concatenate([np.concatenate([pad_(x) for x in ims[r_:r_ + 8]], 1) for r_ in range(0, 32, 8)], 0)).save(f"{OUT}/draws_{arm}_{step}.png")
            except Exception as e_:
                print(f"sheet failed: {e_!r}", flush=True)
            out[arm] = s
        net.train()
        return out["plan"]["dino_fd32"]

    def save(name):
        torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "t": t_train, "best": best}, f"{OUT}/{name}")

    rng = np.random.default_rng(step + 7)
    last_save, next_ev = t_train, (1800 if t_train < 1800 else (t_train // 3600 + 1) * 3600)
    net.train()
    while True:
        t0 = time.time()
        m, pv, pl = batch(rng.choice(pool, BATCH), rng)
        pl = torch.where(torch.rand(len(pl), 1, 1, device=dev) < 0.1, PK + 1, pl)
        l = loss(net, m, pv, pl)
        opt.zero_grad(set_to_none=True); l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); ema.update_parameters(net)
        step += 1; t_train += time.time() - t0
        if step % 100 == 0:
            print(f"step {step} ({t_train / 60:.1f} train-min): loss {float(l):.4f}", flush=True)
        stop = os.path.exists(f"{OUT}/stop") or t_train >= TRAIN_S
        if t_train - last_save >= 1800 or stop or t_train >= next_ev or step % 50 == 0 and os.path.exists(f"{OUT}/stop"):  # saved before the eval, so an eval crash loses no training
            save("last.pt"); last_save = t_train
        if t_train >= next_ev or stop:
            fd = evaluate()
            next_ev = (t_train // 3600 + 1) * 3600
            if fd < best:
                best = fd; save("best.pt")
        if stop:
            print(f"done at step {step}, best plan-arm dino_fd32 {best:.3f}", flush=True)
            return


if __name__ == "__main__":
    check() if sys.argv[1] == "check" else train()
