# Where does the MDM stall, and which change follows? (docs .../8-any-vs-raster/11-stall-diagnosis.md)
# One checkpoint (EMA weights), three modes, each answering one fork of the decision tree:
#   ce      held-out vs train CE by hide rate, edge vs flat pixels, plan vs no plan vs wrong plan, calibration.
#           Needs no card (DEV=cpu, N small). Tells: data-limited or capacity-limited, is the plan used, is it
#           miscalibrated, do edges lag flat.
#   ladder  redraw a real bench window from hide rate r (1.0 = the eval's own draw) and score each r: where along the
#           draw does speckle (lone1) arise, and are lone pixels outliers chosen with full context (late, head's
#           fault) or leftovers of neighbours that joined later (order's fault).
#   sweep   samplers on the same net at r 1: random vs confidence order, T, steps. Card, ~10 min each at n 256.
# Env as scratchpad/queue120.sh (diag.sh sets it). CKPT (default scratchpad/mdm1/best.pt), DEV, N, DIAG_OUT.
#   ./gpu-job.sh mdmdiag scratchpad/diag.sh ladder        CPU: DEV=cpu N=16 scratchpad/diag.sh ce
import json, os, sys, time
import numpy as np
import torch
from torch import nn

sys.path[:0] = [".", "scratchpad", "probes/palette"]
import mdm
from mdm import Net, OUTT, PK, G, nbrs, used

DEV, N = os.environ.get("DEV", "cuda"), int(os.environ.get("N", "256"))
CKPT, OUT = os.environ.get("CKPT", "scratchpad/mdm1/best.pt"), os.environ.get("DIAG_OUT", "scratchpad/mdm1/diag")
RATES = [float(r) for r in os.environ.get("RATES", "0.02,0.05,0.1,0.2,0.3,0.5,0.7,0.9,0.98").split(",")]


def load_net():
    ck = torch.load(CKPT, map_location=DEV)
    net = Net().to(DEV).eval()
    net.load_state_dict({k[7:]: v for k, v in ck["ema"].items() if k.startswith("module.")})
    print(f"{CKPT}: step {ck['step']}, {ck['t'] / 60:.0f} train-min", flush=True)
    return net, ck


def data():
    """held-out windows (the trainer's HB) and train windows, as (tokens, palette, plan) batches of 64"""
    import l4_ar as L4
    import g10e_flow as F
    from pad.gen.colour import from_oklab
    maps, n1, ids, TASTE, PARTS, PV, tr2 = L4.load(DEV)
    perm = np.random.default_rng(0).permutation(n1)
    ev, tr = perm[:max(n1 // 100, 64)], perm[max(n1 // 100, 64):]
    pool = np.concatenate([tr, tr2]) if tr2 is not None else tr
    dino = F.Dino(DEV)
    KC = nn.functional.normalize(torch.from_numpy(np.load(os.environ["PLAN_K"])).float().to(DEV), dim=-1)

    def plan(tk, ins, pv):
        lab = pv[torch.arange(len(tk), device=DEV)[:, None, None], tk.clamp(max=OUTT - 1)]
        im = torch.where(ins[..., None], (from_oklab(lab) + 1) / 2, 0.5).permute(0, 3, 1, 2)
        c = (nn.functional.normalize(dino(im).float(), dim=-1) @ KC.T).argmax(-1).view(-1, 16, 16)
        return torch.where(nn.functional.avg_pool2d(ins[:, None].float(), G // 16)[:, 0] > 0.5, c, PK)

    def batch(idx, r):
        tk, ins, _, _ = L4.canvas([maps[i] for i in idx], r, True)
        tk, ins = torch.from_numpy(tk).to(DEV), torch.from_numpy(ins).to(DEV)
        pv = PV[idx][..., 1:].float()
        return torch.where(ins, tk, OUTT), pv, plan(tk, ins, pv)

    bs = 64 if DEV == "cuda" else 8
    rh = np.random.default_rng(1)
    held = [batch(ev[i:i + bs], rh) for i in range(0, min(N, len(ev)), bs)]
    rt = np.random.default_rng(3)
    train = [batch(rt.choice(tr, bs), rt) for _ in range(0, N, bs)]  # v1 rows only, like the held-out split
    train2 = [batch(rt.choice(tr2, bs), rt) for _ in range(0, N, bs)] if tr2 is not None else []  # the v2 rows
    return held, train, train2


def pix(net, m, pv, pl, rate, g):
    """every hidden pixel's NLL, confidence, hit, entropy, edge flag (a 4-neighbour of the truth differs)"""
    ins = m != OUTT
    hid = ins & (torch.rand(m.shape, device=DEV, generator=g) < rate)
    at = hid.nonzero()
    with torch.no_grad(), torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
        lo = net(m, pv, ~hid, used(m), pl, at).float()
    y = m[at[:, 0], at[:, 1], at[:, 2]]
    lp = lo.log_softmax(-1)
    p = lp.exp()
    nb = nbrs(m)[..., [1, 3, 4, 6]]
    edge = ((nb != m[..., None]) & (nb != OUTT)).any(-1)[at[:, 0], at[:, 1], at[:, 2]]
    return [t.cpu().numpy() for t in (-lp.gather(1, y[:, None])[:, 0], p.max(-1)[0], lo.argmax(-1) == y, -(p * lp).sum(-1), edge)]


def ce_mode():
    net, ck = load_net()
    held, train, train2 = data()
    res = {}
    for name, sets in (("held", held), ("train1", train), ("train2", train2)):
        for arm in (("plan", "noplan", "wrongplan") if name == "held" else ("plan", "noplan")):
            for r in RATES:
                g = torch.Generator(DEV).manual_seed(5)
                cols = [[] for _ in range(5)]
                for m, pv, pl in sets:
                    if arm == "noplan":
                        pl = torch.full_like(pl, PK + 1)
                    elif arm == "wrongplan":
                        pl = pl.roll(1, 0)
                    for c, v in zip(cols, pix(net, m, pv, pl, r, g)):
                        c.append(v)
                nll, conf, hit, ent, edge = (np.concatenate(c) for c in cols)
                bins = np.minimum((conf * 10).astype(int), 9)  # ECE over 10 confidence bins
                ece = sum(abs(conf[bins == b].mean() - hit[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
                res[f"{name}/{arm}/{r}"] = d = dict(ce=nll.mean(), ce_edge=nll[edge].mean(), ce_flat=nll[~edge].mean(), edge_share=edge.mean(),
                                                  acc=hit.mean(), ent=ent.mean(), ece=ece, n=len(nll))
                print(f"{name:5s} {arm:9s} r {r:4.2f}: ce {d['ce']:.4f} (edge {d['ce_edge']:.3f}, flat {d['ce_flat']:.3f}, edge share "
                      f"{d['edge_share']:.2f}) acc {d['acc']:.3f} entropy {d['ent']:.4f} ece {d['ece']:.4f}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/ce_{ck['step']}.json", "w"), default=float, indent=1)


@torch.no_grad()
def draw(net, pv, ins, allow, pl, m0=None, known0=None, steps=mdm.STEPS, temp=1.0, seed=0, order="random", temps=None):
    """mdm.draw plus: a start state (m0 with known0 visible), commit step per pixel (-1 when visible at the start),
    order 'random' (the trainer's) or 'conf' (the surest hidden pixels first), temps(step/steps) -> T"""
    g = torch.Generator(DEV).manual_seed(seed)
    m = torch.where(ins, 0, OUTT) if m0 is None else m0.clone()
    known = torch.zeros_like(ins) if known0 is None else known0.clone()
    m = torch.where(known, m, torch.where(ins, 0, OUTT))
    t_at = torch.full(ins.shape, -1, device=DEV)
    unk = ins & ~known
    n = unk.flatten(1).sum(1)[:, None, None]
    rank = torch.rand(ins.shape, generator=g, device=DEV).masked_fill(~unk, 2).flatten(1).argsort(1).argsort(1).view(ins.shape)
    for st in range(steps):
        k = n * (st + 1) // steps - n * st // steps
        T = temp if temps is None else temps(st / steps)
        if order == "random":
            sel = unk & (rank >= n * st // steps) & (rank < n * (st + 1) // steps)
            at = sel.nonzero()
            if not len(at):
                continue
            with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
                lo = net(m, pv, known, allow, pl, at).float()
        else:
            hid = unk & ~known
            at = hid.nonzero()
            if not len(at):
                continue
            with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
                lo = net(m, pv, known, allow, pl, at).float()
            cf = torch.full(ins.shape, -1.0, device=DEV)
            cf[at[:, 0], at[:, 1], at[:, 2]] = (lo / T).softmax(-1).max(-1)[0]
            r_ = (-cf).flatten(1).argsort(1).argsort(1).view(ins.shape)
            sel = hid & (r_ < k)
            keep = sel[at[:, 0], at[:, 1], at[:, 2]]
            at, lo = at[keep], lo[keep]
        m[at[:, 0], at[:, 1], at[:, 2]] = torch.multinomial((lo / T).softmax(-1), 1, generator=g)[:, 0]
        known = known | sel
        t_at[sel] = st
    return m, t_at


def lone_by_time(m, t_at, ins, steps):
    """lone pixels (no 4-neighbour shares the colour) by commit decile, and the share of lone pixels committed
    after all four neighbours (the pixel chose to be an outlier with full context)"""
    nb = nbrs(m)[..., [1, 3, 4, 6]]
    lone = ins & ~((nb == m[..., None]) & (nb != OUTT)).any(-1)
    tp = nn.functional.pad(t_at, (1, 1, 1, 1), value=-1)
    tn = torch.stack([tp[:, 1 + dy:1 + dy + G, 1 + dx:1 + dx + G] for dy, dx in ((-1, 0), (0, -1), (0, 1), (1, 0))], -1)
    last = (t_at[..., None] > tn).all(-1)  # later than every in-window neighbour; outside / pre-known count as earlier
    dec = (t_at.clamp(min=0) * 10 // steps)
    per = [float(lone[(dec == d) & (t_at >= 0)].float().mean()) if ((dec == d) & (t_at >= 0)).any() else float("nan") for d in range(10)]
    ll = lone & (t_at >= 0)
    return per, float(last[ll].float().mean()) if ll.any() else float("nan"), float(last[ins & (t_at >= 0)].float().mean())


def bench():
    """the trainer's bench: centre windows of the 256 scenes with their real plans, as mdm.train builds them"""
    import l4_ar as L4, l2_ar as L2
    import g10e_flow as F
    import tok as T
    import pickle
    from mdm import PK
    b, _ = L2.bench(DEV)
    reals = [np.asarray(v.convert("RGB") if hasattr(v, "convert") else v)[..., :3] for v in b["real"]]
    clip = L4.Clip(DEV, reals)
    data_ = {r_[0]: r_[1] for r_ in pickle.load(open(f"{F.G.BENCH}/data.pkl", "rb"))}
    btk = np.full((len(reals), G, G), OUTT, np.int64)
    for j, i in enumerate(json.load(open(F.G.BENCH_IDS))):
        h, w = data_[i].shape[:2]
        ch, cw = min(h, G) // 2 * 2, min(w, G) // 2 * 2
        y, x = (h - ch) // 2, (w - cw) // 2
        btk[j, :ch, :cw] = T.tokens(np.ascontiguousarray(data_[i][..., :3]))[0][y:y + ch, x:x + cw]
    del data_
    bins = b["ins"].repeat_interleave(2, 1).repeat_interleave(2, 2)
    btk = torch.where(bins, torch.from_numpy(btk).to(DEV), OUTT)
    return b, reals, clip, btk, bins, b["pv"][..., 1:].float()


def score(b, reals, clip, dm):
    import l4_ar as L4, g10e_flow as F
    import tok as T
    ims = [T.fill(dm[j, :r_.shape[0], :r_.shape[1]].astype(np.uint8), b["own"][j]) for j, r_ in enumerate(reals)]
    s = b["suite"].cheap(ims)[0]
    return dict(dino_fd32=s["dino_fd32"], clip_fd32=clip.fd(ims), struct_auc=F.struct_auc(ims, b["real_f"]), stat_gap=s["stat_gap"],
                lone1=L4.lone1(ims))


def run(net, b, reals, clip, btk, bins, bpv, bpl, ball, start=1.0, **kw):
    t0 = time.time()
    g = torch.Generator(DEV).manual_seed(11)
    known0 = bins & (torch.rand(btk.shape, device=DEV, generator=g) >= start)
    steps = kw.get("steps", mdm.STEPS)
    ms, ts = [], []
    bs = 16 if kw.get("order") == "conf" else 64
    for i in range(0, len(btk), bs):
        m, t = draw(net, bpv[i:i + bs], bins[i:i + bs], ball[i:i + bs], bpl[i:i + bs], btk[i:i + bs], known0[i:i + bs], seed=i, **kw)
        ms.append(m); ts.append(t)
    m, t = torch.cat(ms), torch.cat(ts)
    s = score(b, reals, clip, m.cpu().numpy())
    per, last_lone, last_all = lone_by_time(m, t, bins, steps)
    s.update(lone_by_decile=per, lone_is_last=last_lone, any_is_last=last_all, secs=time.time() - t0)
    return s


def bench_mode(mode):
    net, ck = load_net()
    b, reals, clip, btk, bins, bpv = bench()
    n = min(N, len(btk))
    btk, bins, bpv = btk[:n], bins[:n], bpv[:n]
    reals, b = reals[:n], dict(b, own=b["own"][:n], real=b["real"][:n])
    pl, ball = bench_plan(btk, bins, bpv), used(btk)
    runs = ([(f"start{r}", dict(start=r)) for r in (1.0, 0.9, 0.7, 0.5, 0.3, 0.1)] if mode == "ladder" else
            ([(f"T{t}", dict(temp=t)) for t in (0.8, 0.85, 0.9)] + [(f"ramp{a}", dict(temps=lambda f, a=a: a + (1 - a) * f)) for a in (0.6, 0.7, 0.8)]
             + [(f"ramp{a}_T{c}", dict(temps=lambda f, a=a, c=c: min(1.0, a + (c - a) * f * 2) if f < 0.5 else c)) for a, c in ((0.5, 0.85), (0.6, 0.9))]) if mode == "tgrid" else
            [("random", {}), ("conf", dict(order="conf")), ("T0.7", dict(temp=0.7)), ("steps2x", dict(steps=2 * mdm.STEPS)),
             ("Tramp", dict(temps=lambda f: 0.5 + 0.5 * f)), ("conf_T0.7", dict(order="conf", temp=0.7))])
    out = {}
    for name, kw in runs:
        s = out[name] = run(net, b, reals, clip, btk, bins, bpv, pl, ball, **kw)
        print(f"{mode} {name}: " + "  ".join(f"{k} {s[k]:.3f}" for k in ("dino_fd32", "clip_fd32", "struct_auc", "stat_gap", "lone1"))
              + f"  lone-is-last {s['lone_is_last']:.2f} (any pixel {s['any_is_last']:.2f})  lone by commit decile "
              + " ".join(f"{v:.3f}" for v in s["lone_by_decile"]) + f"  ({s['secs']:.0f} s)", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f"{OUT}/{mode}_{ck['step']}.json", "w"), default=float, indent=1)


def bench_plan(btk, bins, bpv):
    import l4_ar  # noqa: F401  (the trainer's plan fn lives in its closure, so it is rebuilt here)
    import g10e_flow as F
    from pad.gen.colour import from_oklab
    dino = F.Dino(DEV)
    KC = nn.functional.normalize(torch.from_numpy(np.load(os.environ["PLAN_K"])).float().to(DEV), dim=-1)
    out = []
    for i in range(0, len(btk), 64):
        tk, ins, pv = btk[i:i + 64], bins[i:i + 64], bpv[i:i + 64]
        lab = pv[torch.arange(len(tk), device=DEV)[:, None, None], tk.clamp(max=OUTT - 1)]
        im = torch.where(ins[..., None], (from_oklab(lab) + 1) / 2, 0.5).permute(0, 3, 1, 2)
        c = (nn.functional.normalize(dino(im).float(), dim=-1) @ KC.T).argmax(-1).view(-1, 16, 16)
        out.append(torch.where(nn.functional.avg_pool2d(ins[:, None].float(), G // 16)[:, 0] > 0.5, c, PK))
    return torch.cat(out)


if __name__ == "__main__":
    ce_mode() if sys.argv[1] == "ce" else bench_mode(sys.argv[1])
