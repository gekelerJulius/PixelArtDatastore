# Plan prior: stage A's recipe on the 16x16 DINO-code plan instead of the links. A masked-diffusion transformer over the 256 plan
# cells (1024 codes + 'outside') and the colour count; it draws a plan from all-masked, so A and B can run with no real image.
# The caption slot is a learned null token (a caption vector would be projected into it; unused here). Trains on plan_cache.py's
# parts, on the shared harness; the eval's memorisation guard is the nearest-train-plan agreement of held reals vs drawn plans.
# CPU: DEV=cpu PLAN_OUT=scratchpad/plan_prior/cache PRIOR_OUT=scratchpad/plan_prior/run1 PLAN_K=... scratchpad/plan_prior.sh
import glob, os, sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as Fn

PK = int(os.environ.get("PK", "1024"))
D, NL_, HEADS = int(os.environ.get("D", "256")), int(os.environ.get("L", "6")), 8
DROP = float(os.environ.get("DROP", "0.0"))  # dropout: the 30-min eval overfit (held 5.52 vs train 4.63 NLL, 37 epochs of 93k plans)
NC, NCELL = 64, 256  # colour counts 1..64; cells of the 16x16 plan
MASK, CMASK = PK + 1, NC  # mask ids: cell vocab is the PK codes, PK = outside, PK + 1 = hidden; count vocab 0..63, 64 = hidden


class PlanNet(nn.Module):
    def __init__(s):
        super().__init__()
        s.cell, s.cnt = nn.Embedding(PK + 2, D), nn.Embedding(NC + 1, D)
        s.pos, s.null = nn.Parameter(torch.randn(NCELL + 2, D) * 0.02), nn.Parameter(torch.zeros(D))  # null: the dropped caption
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, HEADS, 4 * D, DROP, "gelu", batch_first=True, norm_first=True), NL_)
        s.out, s.ocnt, s.norm = nn.Linear(D, PK + 1), nn.Linear(D, NC), nn.LayerNorm(D)

    def forward(s, cells, cnt, cap=None):
        """cells (b, 256) ids, cnt (b,) ids -> cell logits (b, 256, PK + 1), count logits (b, 64); cap (b, D) or None"""
        b = len(cells)
        c0 = (s.null if cap is None else cap).expand(b, D)[:, None]
        x = torch.cat([c0, s.cell(cells), s.cnt(cnt)[:, None]], 1) + s.pos
        h = s.norm(s.enc(x))
        return s.out(h[:, 1:-1]), s.ocnt(h[:, -1])


def loss(net, cells, cnt, g=None, rate=None):
    """masked-diffusion loss: every window hides cells and its count with probability r, the net predicts them"""
    b = len(cells)
    r = torch.rand(b, 1, generator=g, device=cells.device) if rate is None else torch.full((b, 1), float(rate), device=cells.device)
    hid = torch.rand(cells.shape, generator=g, device=cells.device) < r
    hid[:, 0] |= ~hid.any(1)  # at least one hidden cell
    hc = torch.rand(b, generator=g, device=cells.device) < r[:, 0]
    lo, lc = net(cells.masked_fill(hid, MASK), cnt.masked_fill(hc, CMASK))
    l = Fn.cross_entropy(lo[hid].float(), cells[hid])
    return l + (Fn.cross_entropy(lc[hc].float(), cnt[hc]) if hc.any() else 0.0)


@torch.no_grad()
def draw(net, n, steps=32, temp=1.0, seed=0):
    """-> cells (n, 256), counts (n,): all masked, a random order of the 257 positions revealed in `steps` chunks"""
    dev = next(net.parameters()).device
    g = torch.Generator(device=dev).manual_seed(seed)
    cells, cnt = torch.full((n, NCELL), MASK, device=dev), torch.full((n,), CMASK, device=dev)
    rank = torch.rand(n, NCELL + 1, generator=g, device=dev).argsort(1).argsort(1)
    for k in range(steps):
        lo, lc = net(cells, cnt)
        sel = (rank >= k * (NCELL + 1) // steps) & (rank < (k + 1) * (NCELL + 1) // steps)
        pc = torch.multinomial((lo.float() / temp).softmax(-1).flatten(0, 1), 1, generator=g).view(n, NCELL)
        cells = torch.where(sel[:, :NCELL], pc, cells)
        pn = torch.multinomial((lc.float() / temp).softmax(-1), 1, generator=g)[:, 0]
        cnt = torch.where(sel[:, NCELL], pn, cnt)
    return cells, cnt


@torch.no_grad()
def inpaint(net, real, cnt, temp=1.0, seed=0, steps=32, sched="linear"):
    """real (b, 16, 16) plans, cnt (b,) colour counts 1..64 -> (b, 16, 16): the inside cells drawn given the real outside cells
    and count, in a random order; sched is a draw_order_probe schedule of the cells committed per step (the link draw's u²
    beat linear by a third on FD, docs .../8-any-vs-raster/17-the-link-ladder.md)"""
    from draw_order_probe import schedule
    dev = real.device
    g = torch.Generator(dev).manual_seed(seed)
    cells = torch.where(real == PK, PK, MASK).flatten(1)
    free, c = cells == MASK, (cnt - 1).clamp(0, NC - 1)
    rank = torch.rand(cells.shape, generator=g, device=dev).masked_fill(~free, 2).argsort(1).argsort(1)
    cum = torch.tensor([[0, *schedule(int(k), steps, sched)] if k else [0] * (steps + 1) for k in free.sum(1).tolist()], device=dev)
    for k in range(steps):
        lo = net(cells, c)[0].float()
        lo[..., PK] = -float("inf")  # an inside cell stays inside
        sel = free & (rank >= cum[:, k, None]) & (rank < cum[:, k + 1, None])
        pc = torch.multinomial((lo / temp).softmax(-1).flatten(0, 1), 1, generator=g).view(cells.shape)
        cells = torch.where(sel, pc, cells)
    return cells.view(-1, 16, 16)


def retrieve(ins, cnt, pool_p, pool_c, seed=0, k=8):
    """ins (b, 256) inside flags, cnt (b,) count ids -> (b, 256): a random one of the k train plans whose inside mask agrees
    best, among those within 2 of the count; a target inside cell that is outside in the source takes the nearest source
    inside cell's code. A copy, so a control for the prior, never a deploy sampler"""
    from scipy.ndimage import distance_transform_edt
    pi, t = (pool_p != PK).float(), ins.float()
    agree = (t @ pi.T + (1 - t) @ (1 - pi).T).masked_fill((pool_c[None] - cnt[:, None]).abs() > 2, -1)
    top = agree.topk(k, 1).indices
    j = top[torch.arange(len(top)), torch.randint(k, (len(top),), generator=torch.Generator().manual_seed(seed)).to(top.device)]
    out = []
    for s, m in zip(pool_p[j].view(-1, 16, 16).cpu().numpy(), ins.view(-1, 16, 16).cpu().numpy()):
        ix = distance_transform_edt(s == PK, return_indices=True)[1]
        out.append(np.where(m, s[ix[0], ix[1]], PK))
    return torch.from_numpy(np.stack(out)).to(ins.device).flatten(1)


class Fixed(nn.Module):
    """stands in for PlanNet in links_mdm6's PLAN_PRIOR path (which draws linearly at PRIOR_T): on its first call it makes
    the plans once (FIX=retr: retrieve from cache dir PLAN_RETR; else inpaint with PLAN_PRIOR, PRIOR_T, PRIOR_SCHED) and then
    always answers them one-hot, so that path returns them unchanged. Patch it in with plan_prior.PlanNet = plan_prior.Fixed"""
    Net = PlanNet  # the real prior, bound before the patch

    def __init__(s):
        super().__init__()
        s.plans = None

    def load_state_dict(s, *a, **k):  # links_mdm6 loads the prior's weights into it; Fixed loads its own in forward
        pass

    def forward(s, cells, c):
        if s.plans is None:
            seed, dev = int(os.environ.get("SEED", "0")), cells.device
            if os.environ.get("FIX") == "retr":
                _, (p, pc) = load_cache(os.environ["PLAN_RETR"])
                s.plans = retrieve(cells != PK, c, torch.from_numpy(p).to(dev), torch.from_numpy(pc).to(dev), seed)
            else:
                P = Fixed.Net().to(dev).eval()
                P.load_state_dict({k[7:]: v for k, v in torch.load(os.environ["PLAN_PRIOR"], map_location=dev)["ema"].items() if k.startswith("module.")})
                s.plans = inpaint(P, cells.view(-1, 16, 16), c + 1, float(os.environ.get("PRIOR_T", "1.0")), seed,
                                  sched=os.environ.get("PRIOR_SCHED", "linear")).flatten(1)
        lo = torch.full((*s.plans.shape, PK + 1), -1e4, device=cells.device)
        return lo.scatter_(2, s.plans[..., None], 0.0), None


def load_cache(path):
    """-> held (plans, counts), train (plans, counts) from every finished part; counts as ids 0..63"""
    P, C, H = [], [], []
    for f in sorted(f for d in path.split(":") for f in glob.glob(f"{d}/part_*.npz")):  # PLAN_OUT may list several cache dirs
        z = np.load(f)
        P.append(z["plan"].reshape(len(z["plan"]), -1).astype(np.int64)); C.append(z["cnt"].astype(np.int64) - 1); H.append(z["held"])
    P, C, H = np.concatenate(P), np.concatenate(C), np.concatenate(H)
    return (P[H], C[H]), (P[~H], C[~H])


def plan_stats(cells):
    """outside share, distinct codes per plan, share of equal 4-neighbour cell pairs among inside pairs"""
    g = cells.view(-1, 16, 16)
    ins = g != PK
    eq = [((g[:, :, :-1] == g[:, :, 1:]) & ins[:, :, :-1] & ins[:, :, 1:]).sum(), ((g[:, :-1] == g[:, 1:]) & ins[:, :-1] & ins[:, 1:]).sum()]
    pairs = (ins[:, :, :-1] & ins[:, :, 1:]).sum() + (ins[:, :-1] & ins[:, 1:]).sum()
    distinct = float(np.mean([len(np.unique(r[r != PK])) for r in g.flatten(1).cpu().numpy()]))
    return float(1 - ins.float().mean()), distinct, float(sum(eq) / pairs.clamp(min=1))


def nn_agree(x, pool, skip_self=False):
    """per plan, the best cell agreement with any pool plan (cells inside in either): 1.0 = an identical train plan exists"""
    best, nb = [], []
    for i in range(0, len(x), 64):
        a = x[i:i + 64]
        eq = ((a[:, None] == pool[None]) & (a[:, None] != PK)).sum(-1).float() / (a != PK).sum(-1, keepdim=True).clamp(min=1)
        if skip_self:
            eq[torch.arange(len(a)), torch.arange(i, i + len(a))] = -1
        v, j = eq.max(1)
        best.append(v); nb.append(j)
    return torch.cat(best), torch.cat(nb)


def train():
    from pad.gen import harness
    dev, OUT = os.environ.get("DEV", "cuda"), os.environ["PRIOR_OUT"]
    TRAIN_S, BATCH, STEPS = float(os.environ.get("TRAIN_S", "7200")), int(os.environ.get("BATCH", "64")), int(os.environ.get("STEPS", "32"))
    AMP = os.environ.get("AMP", "1" if dev == "cuda" else "0") == "1"
    torch.set_float32_matmul_precision("high")
    (hp, hc), (tp, tc) = (tuple(torch.from_numpy(a).to(dev) for a in ab) for ab in load_cache(os.environ["PLAN_OUT"]))
    print(f"cache: {len(hp)} held, {len(tp)} train plans", flush=True)
    net = PlanNet().to(dev)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    opt = torch.optim.AdamW(net.parameters(), 3e-4, betas=(0.9, 0.95), weight_decay=0.05)
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params (plan prior), batch {BATCH}, amp {AMP}", flush=True)
    KC = torch.nn.functional.normalize(torch.from_numpy(np.load(os.environ["PLAN_K"])).float(), dim=-1)
    lut = (KC - KC.mean(0)) @ torch.linalg.svd(KC - KC.mean(0), full_matrices=False)[2][:3].T  # PCA colours: similar codes look alike
    lut = ((lut - lut.min(0)[0]) / (lut.max(0)[0] - lut.min(0)[0])).numpy()
    pool = tp[:4096]
    ac = lambda: torch.autocast(dev, torch.bfloat16, enabled=AMP)

    def img(c):  # a plan as a 64 x 64 uint8 image, grey outside
        a = np.where((c.view(16, 16) != PK).cpu().numpy()[..., None], lut[c.view(16, 16).clamp(max=PK - 1).cpu().numpy()], 0.5)
        return (a.repeat(4, 0).repeat(4, 1) * 255).astype(np.uint8)

    def evaluate(step, t):
        net.eval(); m = {}
        e = ema.module.eval()
        g = torch.Generator(device=dev).manual_seed(5)
        for name, (p_, c_) in (("held", (hp[:512], hc[:512])), ("train", (tp[-512:], tc[-512:]))):
            with ac():
                ls = [float(loss(e, p_, c_, g=g, rate=r)) for r in (0.1, 0.5, 0.9, 1.0)]
            m[f"{name}_nll"] = float(np.mean(ls))
            if name == "held": m["held_nll_r1"] = ls[-1]
        m["gap"] = m["held_nll"] / m["train_nll"] - 1
        with ac():
            dc, dn = draw(e, 256, STEPS, seed=1)
        for name, c in (("real", hp[:256]), ("drawn", dc)):
            m[f"{name}_outside"], m[f"{name}_distinct"], m[f"{name}_nbr_eq"] = plan_stats(c)
        m["real_count"], m["drawn_count"] = float(hc[:256].float().mean() + 1), float(dn.float().mean() + 1)
        bh, _ = nn_agree(hp[:256], pool); bd, nb = nn_agree(dc, pool); bt, _ = nn_agree(tp[:256], pool, skip_self=True)
        m["nn_held"], m["nn_train"], m["nn_drawn"] = float(bh.mean()), float(bt.mean()), float(bd.mean())
        m["nn_drawn_over_0.9"] = float((bd > 0.9).float().mean())
        print("eval step", step, f"({t / 60:.0f} train-min):", "  ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
        n = harness.SHEET_ROWS
        sheet = {"real plan": [img(hp[i]) for i in range(n)], "drawn plan": [img(dc[i]) for i in range(n)],
                 "nearest train plan": [img(pool[nb[i]]) for i in range(n)]}
        return harness.Eval(m, "held_nll", sheet)

    recipe = {k: os.environ.get(k) for k in ("D", "L", "BATCH", "PLAN_K", "PK", "DROP")}

    def step(i):
        if i % 2000 == 0 and i:  # a cache that is still growing: reload the train plans
            nonlocal tp, tc
            _, (p2, c2) = load_cache(os.environ["PLAN_OUT"]); tp, tc = torch.from_numpy(p2).to(dev), torch.from_numpy(c2).to(dev)
        ix = torch.randint(len(tp), (BATCH,), device=dev)
        with ac():
            l = loss(net, tp[ix], tc[ix])
        opt.zero_grad(set_to_none=True); l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); ema.update_parameters(net)
        return l

    harness.run(OUT, TRAIN_S, recipe, net, ema, opt, step=step, evaluate=evaluate)


if __name__ == "__main__":
    sys.path[:0] = ["."]
    train()
