# Scene prior (owner 2026-11-20): one masked-diffusion transformer draws a window's palette and plan together, conditioned on
# the scene caption and the window's place in the scene. The plan read (docs .../8-any-vs-raster/18-...) found the drawn plan's
# cost was its pairing: a real plan of another window (retrieval) cost as much as the plan prior's, because B coloured a plan
# with a palette it was never drawn with. Drawing both together removes that, and the colour count is the used-slot count.
# Tokens: a condition slot (caption or vector projected, plus geo; the learned null when dropped), the 64 palette slots of
# tok.py's lightness-band layout (a colour code from a k-means of slot Oklab, or 'unused'), the 256 plan cells (as
# plan_prior.py; outside cells are given, the window's shape is known at deploy). Data: plan_cache.py's plans plus
# cond_cache.py's conditions. COND: cap (the scene caption composed per visit as pad.gen.captions does, the deploy input),
# vec (the window's own SigLIP2 vector: the ceiling, never a deploy input), none. CPU: scratchpad/scene_prior.sh
import glob, os, sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as Fn

sys.path[:0] = [".", "probes/palette"]
from plan_prior import PK, plan_stats

D, NL_, HEADS = int(os.environ.get("D", "256")), int(os.environ.get("L", "6")), 8
NK = int(os.environ.get("NK", "1024"))  # palette colour codes
NS, NCELL = 64, 256
UNUSED, PMASK, CMASK = NK, NK + 1, PK + 1  # palette vocab: NK codes, unused, hidden; cell vocab: PK codes, outside, hidden
COND, DROP_C = os.environ.get("COND", "cap"), float(os.environ.get("DROP_C", "0.1"))
SETS = os.environ.get("SETS", "scratchpad/plan_prior/cache:scratchpad/plan_prior/cache_b:scratchpad/plan_prior/cache_c:"
                      "scratchpad/plan_prior/cache_v2").split(":")
CAPS, PALS = os.environ.get("CAPS", "scratchpad/plan_prior/caps.npz"), os.environ.get("PALS", "scratchpad/s64b/pals.npy")
KEEP = {0: 0.9, 1: 0.7, 2: 0.5, 3: 0.4, 4: 0.4}  # pad.gen.captions.KEEP by cond_cache.SEG_KEYS index; 5 (style) always kept


class SceneNet(nn.Module):
    def __init__(s):
        super().__init__()
        s.pal, s.cell = nn.Embedding(NK + 2, D), nn.Embedding(PK + 2, D)
        s.cond, s.geo, s.null = nn.Linear(1152, D), nn.Linear(4, D), nn.Parameter(torch.zeros(D))
        s.pos = nn.Parameter(torch.randn(1 + NS + NCELL, D) * 0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, HEADS, 4 * D, 0.0, "gelu", batch_first=True, norm_first=True), NL_)
        s.norm, s.opal, s.ocell = nn.LayerNorm(D), nn.Linear(D, NK + 1), nn.Linear(D, PK)

    def forward(s, pal, cells, geo, c=None, keep=None):
        """pal (b, 64), cells (b, 256) ids; geo (b, 4); c (b, 1152) or None, keep (b,) bools (False: the null) ->
        palette logits (b, 64, NK + 1), cell logits (b, 256, PK)"""
        b = len(pal)
        c0 = s.null.expand(b, D) if c is None else torch.where(keep[:, None], s.cond(c), s.null)
        x = torch.cat([(c0 + s.geo(geo))[:, None], s.pal(pal), s.cell(cells)], 1) + s.pos
        h = s.norm(s.enc(x))
        return s.opal(h[:, 1:1 + NS]), s.ocell(h[:, 1 + NS:])


def loss(net, pal, cells, geo, c, keep, g=None, rate=None):
    """-> (palette CE, cell CE): each window hides its palette slots and inside cells with probability r"""
    b, dev = len(pal), pal.device
    r = torch.rand(b, 1, generator=g, device=dev) if rate is None else torch.full((b, 1), float(rate), device=dev)
    hp = torch.rand(pal.shape, generator=g, device=dev) < r
    hc = (torch.rand(cells.shape, generator=g, device=dev) < r) & (cells != PK)
    hp[:, 0] |= ~(hp.any(1) | hc.any(1))
    lp, lc = net(pal.masked_fill(hp, PMASK), cells.masked_fill(hc, CMASK), geo, c, keep)
    return Fn.cross_entropy(lp[hp].float(), pal[hp]), (Fn.cross_entropy(lc[hc].float(), cells[hc]) if hc.any() else lp.sum() * 0)


@torch.no_grad()
def draw(net, cells_real, geo, c, keep, temp=1.0, seed=0, steps=32, sched="pow:2"):
    """the palette and the inside cells from all hidden, given the outside cells, geo and condition, in one random order over
    both, committed on draw_order_probe's schedule -> pal (b, 64), cells (b, 256)"""
    from draw_order_probe import schedule
    dev, b = cells_real.device, len(cells_real)
    g = torch.Generator(dev).manual_seed(seed)
    pal = torch.full((b, NS), PMASK, device=dev)
    cells = torch.where(cells_real == PK, PK, CMASK)
    free = torch.cat([torch.ones_like(pal, dtype=torch.bool), cells == CMASK], 1)
    rank = torch.rand(free.shape, generator=g, device=dev).masked_fill(~free, 2).argsort(1).argsort(1)
    cum = torch.tensor([[0, *schedule(int(k), steps, sched)] for k in free.sum(1).tolist()], device=dev)
    for k in range(steps):
        lp, lc = net(pal, cells, geo, c, keep)
        sel = free & (rank >= cum[:, k, None]) & (rank < cum[:, k + 1, None])
        pp = torch.multinomial((lp.float() / temp).softmax(-1).flatten(0, 1), 1, generator=g).view(b, NS)
        pc = torch.multinomial((lc.float() / temp).softmax(-1).flatten(0, 1), 1, generator=g).view(b, NCELL)
        pal, cells = torch.where(sel[:, :NS], pp, pal), torch.where(sel[:, NS:], pc, cells)
    return pal, cells


class Data:
    """every cached window: plan, row, held flag, geo, used slots, own vector; palettes and caption segments by row"""

    def __init__(s):
        P, R, H, Gx, U, V, HV = ([] for _ in range(7))
        for d in SETS:
            for f in sorted(glob.glob(f"{d}/part_*.npz")):
                cf = f"{d}_cond/{os.path.basename(f)}"
                if not os.path.exists(cf):
                    continue
                z, y = np.load(f), np.load(cf)
                assert (z["idx"] == y["idx"]).all(), cf
                P.append(z["plan"].reshape(len(z["plan"]), -1)); R.append(z["idx"]); H.append(z["held"])
                Gx.append(y["geo"]); U.append(y["used"]); V.append(y["vec"]); HV.append(y["has_vec"])
        s.plan, s.row, s.held, s.geo, s.used, s.vec, s.has_vec = (np.concatenate(a) for a in (P, R, H, Gx, U, V, HV))
        s.pals = np.load(PALS, mmap_mode="r")
        z = np.load(CAPS)
        s.crow, s.cvec, s.seg, s.part, s.off = z["rows"], z["vecs"], z["seg"], z["part"], z["off"]
        import pickle  # which rows have a real caption: the rest were tagged by the noun head off their own stored vector
        P = pickle.load(open(os.environ.get("PARTS", "scratchpad/s64b/parts_7ae789c9b7.pkl"), "rb"))
        s.realcap = np.array([r < len(P) and P[r] is not None and any(P[r].get(k) for k in ("title", "view", "desc", "tags", "author"))
                              for r in s.row])
        del P
        print(f"{int(s.realcap.sum())} windows with a real caption; data: {len(s.plan)} windows ({int(s.held.sum())} held), {int(s.has_vec.sum())} with their own vector, "
              f"{len(s.crow)} captioned rows", flush=True)

    def caption(s, rows, rng, full=False):
        """(b, 1152): per row a caption composed as pad.gen.captions.compose keeps parts (full: every part), pooled as
        Text.enc pools segments (normalised sum)"""
        out = np.zeros((len(rows), 1152), np.float32)
        j = np.searchsorted(s.crow, rows).clip(max=len(s.crow) - 1)
        assert (s.crow[j] == rows).all(), "a window's scene has no caption in CAPS"
        for k, jj in enumerate(j):
            a, b = s.off[jj], s.off[jj + 1]
            parts = s.part[a:b]
            content = [p for p in np.unique(parts) if p < 5]
            for _ in range(100):
                kept = {p for p in content if full or rng.random() < KEEP[int(p)]}
                if kept or not content:
                    break
            m = np.isin(parts, list(kept | {5}))
            out[k] = s.cvec[s.seg[a:b][m]].astype(np.float32).sum(0)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)

    def batch(s, ix, KC, dev, rng, full=False):
        """-> pal ids (b, 64), cells (b, 256), geo (b, 4), condition (b, 1152) or None, colour Oklab (b, 64, 3)"""
        rows = s.row[ix]
        lab = torch.from_numpy(s.pals[rows][..., 1:].astype(np.float32))
        used = torch.from_numpy(s.used[ix])
        pal = torch.where(used, torch.cdist(lab, KC[None].expand(len(ix), -1, -1)).argmin(-1), UNUSED)
        c = None if COND == "none" else torch.from_numpy(s.vec[ix].astype(np.float32) if COND == "vec" else s.caption(rows, rng, full))
        return (pal.to(dev), torch.from_numpy(s.plan[ix].astype(np.int64)).to(dev), torch.from_numpy(s.geo[ix].astype(np.float32)).to(dev),
                None if c is None else c.to(dev), lab)


def kmeans(x, k, it=20, seed=0):
    g = torch.Generator().manual_seed(seed)
    C = x[torch.randperm(len(x), generator=g)[:k]].clone()
    for _ in range(it):
        a = torch.cdist(x, C).argmin(1)
        n = torch.bincount(a, minlength=k).float()
        s_ = torch.zeros_like(C).index_add_(0, a, x)
        C = torch.where(n[:, None] > 0, s_ / n.clamp(min=1)[:, None], C)
    return C


def train():
    from pad.gen import harness
    from pad.gen.colour import from_oklab
    dev, OUT = os.environ.get("DEV", "cpu"), os.environ["PRIOR_OUT"]
    TRAIN_S, BATCH = float(os.environ.get("TRAIN_S", "7200")), int(os.environ.get("BATCH", "64"))
    torch.set_num_threads(int(os.environ.get("THREADS", "12")))
    os.makedirs(OUT, exist_ok=True)
    S = Data()
    tr = np.flatnonzero(~S.held & (S.has_vec if COND == "vec" else True))
    ev = np.flatnonzero(S.held)[:512]
    rng = np.random.default_rng(0)
    kp = f"{OUT}/colour_k{NK}.npy"
    if not os.path.exists(kp):
        smp = rng.choice(tr, min(20000, len(tr)), replace=False)
        lab = torch.from_numpy(S.pals[S.row[smp]][..., 1:].astype(np.float32))[torch.from_numpy(S.used[smp])]
        np.save(kp, kmeans(lab, NK).numpy())
    KC = torch.from_numpy(np.load(kp))
    net = SceneNet().to(dev)
    if (warm := os.environ.get("WARM")) and not os.path.exists(f"{OUT}/last.pt"):  # the plan prior's EMA: cells, body, null slot
        w = {k[7:]: v for k, v in torch.load(warm, map_location=dev)["ema"].items() if k.startswith("module.")}
        sd = net.state_dict()
        for k in sd:
            if k.startswith(("enc.", "norm.", "cell.")) or k == "null":
                sd[k] = w[k]
        sd["ocell.weight"], sd["ocell.bias"] = w["out.weight"][:PK], w["out.bias"][:PK]
        sd["pos"][0], sd["pos"][1 + NS:] = w["pos"][0], w["pos"][1:1 + NCELL]
        net.load_state_dict(sd)
        print(f"warm start from {warm}", flush=True)
    ac = lambda: torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda")
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    opt = torch.optim.AdamW(net.parameters(), 3e-4, betas=(0.9, 0.95), weight_decay=0.05)
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params (scene prior), COND {COND}, batch {BATCH}, "
          f"{len(tr)} train windows", flush=True)
    re = np.random.default_rng(5)
    EB = S.batch(ev, KC, dev, re, full=True)
    ql = EB[4][torch.from_numpy(S.used[ev])]
    print(f"palette quantisation: mean Oklab error {float(torch.cdist(ql, KC).min(1)[0].mean()):.4f} "
          f"(median distance between a window's used slots {float(torch.pdist(EB[4][0][torch.from_numpy(S.used[ev[0]])]).median()):.4f})", flush=True)
    PLAN_K = os.environ.get("PLAN_K", "scratchpad/plan_k1024_s64.npy")
    PKC = Fn.normalize(torch.from_numpy(np.load(PLAN_K)).float(), dim=-1)
    lut = (PKC - PKC.mean(0)) @ torch.linalg.svd(PKC - PKC.mean(0), full_matrices=False)[2][:3].T
    lut = ((lut - lut.min(0)[0]) / (lut.max(0)[0] - lut.min(0)[0])).numpy()

    def plan_img(c):
        c = c.view(16, 16).cpu().numpy()
        return (np.where((c != PK)[..., None], lut[np.minimum(c, PK - 1)], 0.5).repeat(4, 0).repeat(4, 1) * 255).astype(np.uint8)

    def pal_img(p):  # the 64 slots as an 8 x 8 grid of 8 px swatches, grey where unused
        lab = KC[p.clamp(max=NK - 1).cpu()]
        rgb = ((from_oklab(lab) + 1) / 2).clamp(0, 1).numpy()
        rgb[(p == UNUSED).cpu().numpy()] = 0.5
        return (rgb.reshape(8, 8, 3).repeat(8, 0).repeat(8, 1) * 255).astype(np.uint8)

    def evaluate(step, t):
        e, m = ema.module.eval(), {}
        pal, cells, geo, c, _ = EB
        on, off = torch.ones(len(ev), dtype=torch.bool, device=dev), torch.zeros(len(ev), dtype=torch.bool, device=dev)
        arms = {"real": (c, on)} if c is None else {"real": (c, on), "shuf": (c.roll(1, 0), on), "null": (c, off)}
        tot = []
        for r in (0.1, 0.5, 0.9, 1.0):
            for name, (cc, kk) in arms.items():
                lp, lc = [], []
                for i in range(0, len(ev), 128):
                    g = torch.Generator(device=dev).manual_seed(5)  # the same hidden cells in every arm
                    with ac():
                        a, b = loss(e, pal[i:i + 128], cells[i:i + 128], geo[i:i + 128], None if cc is None else cc[i:i + 128], kk[i:i + 128], g=g, rate=r)
                    lp.append(float(a)); lc.append(float(b))
                if r in (0.5, 1.0):
                    m[f"pal_r{r:g}_{name}"], m[f"cell_r{r:g}_{name}"] = float(np.mean(lp)), float(np.mean(lc))
                if name == "real":
                    tot.append(np.mean(lp) + np.mean(lc))
        m["held_nll"] = float(np.mean(tot))
        if c is not None:
            for r in ("0.5", "1"):  # what the condition is worth: shuffled minus real, per token
                m[f"gain_pal_r{r}"] = m[f"pal_r{r}_shuf"] - m[f"pal_r{r}_real"]
                m[f"gain_cell_r{r}"] = m[f"cell_r{r}_shuf"] - m[f"cell_r{r}_real"]
        rc = torch.from_numpy(S.realcap[ev]).to(dev)
        if c is not None and rc.sum() >= 32:  # the follow gain on real captions only (tags off the own vector leak it)
            sub = rc.nonzero()[:, 0]
            for name, cc in (("real", c[sub]), ("shuf", c[sub].roll(1, 0))):
                g = torch.Generator(device=dev).manual_seed(5)
                with ac():
                    a, b = loss(e, pal[sub], cells[sub], geo[sub], cc, on[sub], g=g, rate=1.0)
                m[f"rc_pal_{name}"], m[f"rc_cell_{name}"] = float(a), float(b)
            m["rc_gain_pal_r1"], m["rc_gain_cell_r1"] = m["rc_pal_shuf"] - m["rc_pal_real"], m["rc_cell_shuf"] - m["rc_cell_real"]
            m["rc_n"] = float(len(sub))
        n = 256
        with ac():
            dp, dc = draw(e, cells[:n], geo[:n], None if c is None else c[:n], on[:n], seed=1)
        _, m["real_distinct"], m["real_nbr_eq"] = plan_stats(cells[:n])
        _, m["drawn_distinct"], m["drawn_nbr_eq"] = plan_stats(dc)
        m["real_count"], m["drawn_count"] = float((pal[:n] != UNUSED).sum(1).float().mean()), float((dp != UNUSED).sum(1).float().mean())
        print("eval step", step, f"({t / 60:.0f} train-min):", "  ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
        k = harness.SHEET_ROWS
        sheet = {"real plan": [plan_img(cells[i]) for i in range(k)], "real palette": [pal_img(pal[i]) for i in range(k)],
                 "drawn plan": [plan_img(dc[i]) for i in range(k)], "drawn palette": [pal_img(dp[i]) for i in range(k)]}
        net.train()
        return harness.Eval(m, "held_nll", sheet)

    recipe = {k: os.environ.get(k) for k in ("D", "L", "BATCH", "NK", "COND", "DROP_C", "SETS", "WARM", "COOL", "COOL_FROM")}
    # COOL steps of a linear LR decay to 0 from step COOL_FROM (a cooldown fork of a constant-LR run, learning 50)
    COOL, COOL_FROM = int(os.environ.get("COOL") or 0), int(os.environ.get("COOL_FROM") or 0)

    def step(i):
        if COOL:
            for pg in opt.param_groups:
                pg["lr"] = 3e-4 * max(0.0, 1 - (i - COOL_FROM) / COOL)
        ix = rng.choice(tr, BATCH)
        pal, cells, geo, c, _ = S.batch(ix, KC, dev, rng)
        keep = torch.rand(BATCH, device=dev) >= DROP_C
        with ac():
            lp, lc = loss(net, pal, cells, geo, c, keep)
        l = lp + lc
        opt.zero_grad(set_to_none=True); l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); ema.update_parameters(net)
        return l

    harness.run(OUT, TRAIN_S, recipe, net, ema, opt, step=step, evaluate=evaluate)


if __name__ == "__main__":
    train()
