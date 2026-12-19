"""One model, end to end (part 36, todo/219): one masked discrete-diffusion net over a window's palette slots, its
16 x 16 plan cells and its 64 x 64 pixel pointers, conditioned on the caption and the window's place. G1 trains the
pixel level with the palette given and the plan given (dropped as a group 10% of the time, so plan guidance comes
free), on s64b's windows (pad.gen.edgecol.data), and reads the bench as `edgecol.eval` reads A + B on real inputs.

    python -m pad.gen.one RECIPE --out DIR [--hours 6] [--set train.batch=24 ...]

The net is an hourglass: dilated convs at 64 x 64, 2 x 2 patches to a 32 x 32 transformer that also holds the 64
palette slots, the caption and the place as tokens (the plan added on its 2 x 2 tokens), back up to 64 x 64 with a
skip. A pixel's output is a pointer: its feature scored against the 64 slots' outputs, only the window's used slots
allowed. Auxiliary heads: the 4 link kinds at 64 x 64 (A's target, part 11) and the plan codes at 16 x 16 when the
plan is dropped."""
import argparse
import dataclasses
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pad.gen.edgecol import nets as N

G, NS = N.G, N.OUTT  # window side; palette slots (a token map's OUTT marks outside)
CAP = 1152           # the pooled SigLIP2 caption vector (pad.gen.prior.Captions)


@dataclasses.dataclass(frozen=True)
class Arch:
    d: int = 512      # transformer width
    depth: int = 12
    heads: int = 8
    w: int = 128      # 64 x 64 conv width
    pk: int = 1024    # plan codes; pk is 'outside', pk + 1 'dropped'


class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.h, s.n1, s.n2 = h, nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(s, z):
        q, k, v = s.qkv(s.n1(z)).view(*z.shape[:2], 3, s.h, -1).permute(2, 0, 3, 1, 4)
        z = z + s.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        return z + s.mlp(s.n2(z))


def _convs(w, dil):
    return nn.ModuleList([nn.Conv2d(w, w, 3, padding=d, dilation=d) for d in dil])


class OneNet(nn.Module):
    def __init__(s, a: Arch):
        super().__init__()
        s.arch, d = a, a.d
        s.stem = nn.Conv2d(5, a.w, 3, padding=1)  # Oklab of the known pixel's slot, known, inside
        s.c1, s.c2 = _convs(a.w, (1, 2, 1)), _convs(a.w, (1, 2, 4, 1))
        s.down, s.up = nn.Conv2d(a.w, d, 2, 2), nn.ConvTranspose2d(d, a.w, 2, 2)
        s.pos = nn.Parameter(torch.randn(1, (G // 2) ** 2, d) * 0.02)
        s.plan = nn.Embedding(a.pk + 2, d)
        s.slot = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))  # Oklab, used
        s.cap, s.nocap = nn.Linear(CAP, d), nn.Parameter(torch.zeros(d))
        s.geo = nn.Linear(4, d)
        s.kind = nn.Parameter(torch.randn(3, d) * 0.02)  # pixel / slot / condition tokens
        s.blocks = nn.ModuleList([Block(d, a.heads) for _ in range(a.depth)])
        s.norm = nn.LayerNorm(d)
        s.q, s.k = nn.Conv2d(a.w, 128, 1), nn.Linear(d, 128)  # the pointer
        s.links = nn.Conv2d(a.w, 4, 1)
        s.planh = nn.Linear(d, a.pk)

    def forward(s, x, known, pv, used, pl, cap, geo):
        """x (b, G, G) slots (any value where unknown, OUTT outside), known (b, G, G) bools, pv (b, NS, 3) Oklab,
        used (b, NS) bools, pl (b, 16, 16) codes (pk + 1 dropped), cap (b, CAP) zeros for none, geo (b, 4)
        -> (pointer logits (b, G, G, NS), link logits (b, G, G, 4), plan logits (b, 16, 16, pk))"""
        b, ins = len(x), x != NS
        col = pv[torch.arange(b, device=x.device)[:, None, None], x.clamp(max=NS - 1)] * known[..., None]
        h = s.stem(torch.cat([col, known[..., None], ins[..., None]], -1).permute(0, 3, 1, 2).to(s.stem.weight.dtype))
        for c in s.c1:
            h = h + F.gelu(c(F.gelu(h)))
        z = s.down(h).flatten(2).transpose(1, 2) + s.pos + s.kind[0]
        z = z + s.plan(pl).repeat_interleave(2, 1).repeat_interleave(2, 2).flatten(1, 2)
        sl = s.slot(torch.cat([pv, used[..., None]], -1).to(z.dtype)) + s.kind[1]
        has = cap.abs().sum(1, keepdim=True) > 0
        c = torch.where(has, s.cap(cap.to(z.dtype)), s.nocap) + s.kind[2]
        z = torch.cat([z, sl, c[:, None], (s.geo(geo.to(z.dtype)) + s.kind[2])[:, None]], 1)
        for blk in s.blocks:
            z = torch.utils.checkpoint.checkpoint(blk, z, use_reentrant=False) if s.training and s.grad_ckpt else blk(z)
        z = s.norm(z)
        zp, zs = z[:, :(G // 2) ** 2], z[:, (G // 2) ** 2:(G // 2) ** 2 + NS]
        h = h + s.up(zp.transpose(1, 2).reshape(b, -1, G // 2, G // 2))
        for c in s.c2:
            h = h + F.gelu(c(F.gelu(h)))
        lg = torch.einsum("bchw,bsc->bhws", s.q(h), s.k(zs)).float() / math.sqrt(128)
        lg = lg.masked_fill(~used[:, None, None], -1e4)
        cells = zp.view(b, G // 4, 2, G // 4, 2, -1).mean((2, 4))
        return lg, s.links(h).permute(0, 2, 3, 1).float(), s.planh(cells).float()

    grad_ckpt = False


def hide(m, rng, rp):
    """-> known (b, G, G): each window keeps a 1 - U^(1/rp) share of its inside pixels (rp > 1 leans to mostly hidden)"""
    r = torch.from_numpy(rng.random(len(m)) ** (1 / rp)).float().to(m.device)
    return (torch.rand(m.shape, device=m.device) >= r[:, None, None]) & (m != NS)


def loss(net, m, pv, pl, cap, geo, known, w_links=0.5, w_plan=0.1, per=False, pl_true=None):
    """masked CE on the hidden inside pixels, links BCE where either end is hidden, plan CE (against pl_true) on the
    dropped plans' inside cells"""
    used = N.used(m)
    lg, lk, plg = net(m, known, pv, used, pl, cap, geo)
    hid = (m != NS) & ~known
    ce = F.cross_entropy(lg.permute(0, 3, 1, 2), m.clamp(max=NS - 1), reduction="none")
    win = (ce * hid).sum((1, 2)) / hid.sum((1, 2)).clamp(min=1)
    if per:
        return win
    v = N.valid(m, 4)
    h4 = hid[..., None].expand_as(v).clone()
    for ch, (dy, dx) in enumerate(N.OFF):  # a link is hidden when its far end is too
        sa, sb = N._sl(dy, dx)
        h4[..., ch][sa] |= hid[sb]
    sel = v & h4
    bce = F.binary_cross_entropy_with_logits(lk[sel], N.alinks(m, 4)[sel]) if sel.any() else lk.sum() * 0
    drop = (pl == net.arch.pk + 1) & (pl_true < net.arch.pk) if pl_true is not None else pl < 0
    pce = F.cross_entropy(plg[drop], pl_true[drop]) if drop.any() else plg.sum() * 0
    return win.mean() + w_links * bce + w_plan * pce, (win.mean().detach(), bce.detach(), pce.detach())


@dataclasses.dataclass(frozen=True)
class Draw:
    steps: int = 32
    temp: float = 1.0
    cfg: float = 1.0       # caption guidance: uncond + cfg (cond - uncond)
    pcfg: float = 1.0      # plan guidance: plan dropped + pcfg (plan - dropped)
    revise: float = 0.0    # a share of each step's committed pixels re-hidden and redrawn the next step


@torch.no_grad()
def draw(net, pv, used, pl, ins, cap, geo, spec=Draw(), seed=0):
    """-> (b, G, G) slots, OUTT outside: all hidden, a random order, committed on the pow:2 schedule"""
    dev = pv.device
    g = torch.Generator(dev).manual_seed(seed)
    x = torch.where(ins, 0, NS)
    known = torch.zeros_like(ins)
    rank = torch.rand(ins.shape, device=dev, generator=g).masked_fill(~ins, 2.0).flatten(1).argsort(1).argsort(1)
    n = ins.flatten(1).sum(1)
    drop = torch.full_like(pl, net.arch.pk + 1)

    def logits():
        lc = net(x, known, pv, used, pl, cap, geo)[0]
        out = lc
        if spec.cfg != 1:
            out = out + (spec.cfg - 1) * (lc - net(x, known, pv, used, pl, cap * 0, geo)[0])
        if spec.pcfg != 1:
            out = out + (spec.pcfg - 1) * (lc - net(x, known, pv, used, drop, cap, geo)[0])
        return out.masked_fill(~used[:, None, None], -1e4)

    for k in range(spec.steps):
        pr = (logits() / spec.temp).softmax(-1)
        smp = torch.multinomial(pr.flatten(0, 2), 1, generator=g).view(ins.shape)
        upto = (n * ((k + 1) / spec.steps) ** 2).ceil().long()
        new = (rank.view(ins.shape) < upto[:, None, None]) & ~known & ins
        x = torch.where(new, smp, x)
        known = known | new
        if spec.revise and k < spec.steps - 1:
            back = new & (torch.rand(ins.shape, device=dev, generator=g) < spec.revise)
            known = known & ~back
            rank = torch.where(back.flatten(1), -1, rank)  # first in line at the next step
    return torch.where(ins, x, NS)


# ---- the read on the bench (edgecol.eval's bench, judges and sheet)

def read(net, bench, judges, spec, seed=0, cap=None, geo=None):
    """-> harness.Eval: the bench's 256 windows drawn with their real palette and plan, painted with the bench's own
    palette, judged; plus the held per-window CE at 10/50/90% hidden"""
    from pad.gen import harness
    from pad.gen import tokens as T
    btk, bpv, bpl, bins = bench["btk"], bench["bpv"], bench["bpl"], bench["bins"]
    dev = btk.device
    used = N.used(btk)
    out = []
    with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        for i in range(0, len(btk), 64):
            sl = slice(i, i + 64)
            out.append(draw(net, bpv[sl], used[sl], bpl[sl], bins[sl], cap[sl], geo[sl], spec, seed=i + seed))
        dm = torch.cat(out).cpu().numpy()
        m = held(net, bench, cap, geo)
    reals = bench["reals"]
    ims = [np.asarray(T.fill(dm[j, :r.shape[0], :r.shape[1]].astype(np.uint8), bench["own"][j]))[..., :3].astype(np.uint8)
           for j, r in enumerate(reals)]
    m.update(judges(ims))
    lk, rl, v = N.alinks(torch.from_numpy(dm).to(dev), 4), N.alinks(btk, 4), N.valid(btk, 4)
    m["link_share"], m["link_lone"] = N.stats(lk, v)
    m["real_share"], m["real_lone"] = N.stats(rl, v)
    n = min(len(reals), harness.SHEET_ROWS)
    return harness.Eval(m, "dino_fd32", {"real": reals[:n], "draw": ims[:n]}, ("clip_fd32", "ce50")), ims


@torch.no_grad()
def held(net, bench, cap, geo):
    """the bench's 256 windows at 10/50/90% hidden, one fixed mask each: the mean per-window CE"""
    btk, bpv, bpl = bench["btk"], bench["bpv"], bench["bpl"]
    g = torch.Generator(btk.device).manual_seed(1)
    u = torch.rand(btk.shape, device=btk.device, generator=g)
    return {f"ce{int(r * 100)}": float(torch.cat([loss(net, btk[i:i + 64], bpv[i:i + 64], bpl[i:i + 64], cap[i:i + 64],
                                                       geo[i:i + 64], (u[i:i + 64] >= r) & (btk[i:i + 64] != NS),
                                                       per=True) for i in range(0, len(btk), 64)]).mean())
            for r in (0.1, 0.5, 0.9)}


# ---- training

@dataclasses.dataclass(frozen=True)
class Train:
    arch: Arch
    data: str
    plan_k: str
    caps: str
    batch: int
    lr: float
    betas: tuple
    wd: float
    clip: float
    ema: float
    warmup: int    # linear LR warmup steps
    rp: float      # hidden share U^(1/rp)
    plan_drop: float
    cap_drop: float
    w_links: float
    w_plan: float
    decay_from: int = 0   # the step the LR starts to fall, linearly, to 0 over decay_steps (a fork's anneal; 0 = flat)
    decay_steps: int = 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("recipe")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--init", default="", help="a checkpoint to fork when OUT has no last.pt (harness.run)")
    args = ap.parse_args()
    from pad.gen import config, harness
    from pad.gen import prior as P
    from pad.gen.edgecol import eval as E
    from pad.gen.edgecol.data import Data
    from pad.gen.judges import Judges
    r = config.load(args.recipe, Train, args.set)
    torch.set_float32_matmul_precision("high")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = Data(r.data, r.plan_k, dev)
    caps = P.Captions(r.caps)
    net = OneNet(r.arch).to(dev)
    net.grad_ckpt = args.grad_ckpt
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(r.ema))
    opt = torch.optim.AdamW(net.parameters(), r.lr, betas=r.betas, weight_decay=r.wd)
    bench = E.load_bench(dev)
    bc = torch.load("scratchpad/edgecol/bench_cond.pt", map_location=dev)  # probes/palette/bench_cond.py
    J = Judges(bench["reals"], dev, real_f=bench["real_f"])
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params, {len(D.pool)} train rows, batch {r.batch}",
          flush=True)
    logs = []

    def step(i):
        rng = np.random.default_rng(1000003 * i + 11)
        rows = rng.choice(D.pool, r.batch)
        m, pv, pl, geo = D.batch(rows, rng, geo=True)
        c, has = caps.compose(rows, rng)
        c = torch.from_numpy(c).to(dev) * torch.from_numpy(rng.random(len(rows)) >= r.cap_drop).to(dev)[:, None]
        pt = pl
        pl = torch.where(torch.from_numpy(rng.random(len(rows)) < r.plan_drop).to(dev)[:, None, None], r.arch.pk + 1, pl)
        for pg in opt.param_groups:
            pg["lr"] = r.lr * min(1.0, (i + 1) / r.warmup) * (min(1.0, max(0.0, 1 - (i - r.decay_from) / r.decay_steps))
                                                              if r.decay_steps else 1.0)
        with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            lo, parts = loss(net, m, pv, pl, c, geo, hide(m, rng, r.rp), r.w_links, r.w_plan, pl_true=pt)
        opt.zero_grad(set_to_none=True)
        lo.backward()
        nn.utils.clip_grad_norm_(net.parameters(), r.clip)
        opt.step()
        ema.update_parameters(net)
        logs.append(torch.stack(parts))
        if len(logs) == 500:
            ce, bce, pce = torch.stack(logs).mean(0).tolist()
            print(f"parts step {i}: pixel ce {ce:.4f}  links bce {bce:.4f}  plan ce {pce:.3f}", flush=True)
            logs.clear()
        return lo

    def evaluate(i, t):
        e, _ = read(ema.module.eval(), bench, J, Draw(), cap=bc["c"], geo=bc["geo"])
        print(f"eval step {i} ({t / 60:.0f} train-min): " + "  ".join(f"{k} {v:.4f}" for k, v in e.metrics.items()
                                                                       if isinstance(v, float)), flush=True)
        return e

    harness.run(args.out, args.hours * 3600, config.as_dict(r), net, ema, opt, step=step, evaluate=evaluate, init=args.init)


if __name__ == "__main__":
    main()
