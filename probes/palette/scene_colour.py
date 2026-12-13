# Exact colours for the scene prior's palette (owner 2026-11-21, docs .../8-any-vs-raster/20-train-deploy-audit.md). The
# prior draws each slot as one of 1024 Oklab k-means codes and the chain painted the centroids: every drawn colour sat on
# the codebook (AUC 0.996) and two slots of one code became one colour (39% of real palettes have such a pair). This net
# runs after the prior: the codes, plan and caption known, each used slot's exact 8-bit RGB is drawn R -> G -> B, one slot
# at a time in random order, every slot seeing the colours already drawn (so two slots of one code can stay apart).
# Training hides each used slot's colour at a per-window rate r ~ U, which is the masked form of that order. The trunk
# is warm from the prior's EMA (WARM); its draw of the codes stays the prior's own. Full captions, never dropped: the
# deploy input. CUDA: DEV=cuda PRIOR_OUT=... TRAIN_S=3600 python probes/palette/scene_colour.py
import os, sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as Fn

sys.path[:0] = [".", "probes/palette"]
import scene_prior as SP  # noqa: E402


def rgb8(lab):
    """Oklab (..., 3) -> 8-bit RGB ids (..., 3)"""
    from pad.gen.colour import from_oklab
    return ((from_oklab(lab.float()) + 1) * 127.5).round().clamp(0, 255).long()


def lab_of(rgb):
    from pad.gen.colour import oklab
    return oklab(rgb.float() / 127.5 - 1)


class ColourNet(SP.SceneNet):
    def __init__(s):
        super().__init__()
        D = SP.D
        s.ech, s.emask = nn.Embedding(3 * 256, D), nn.Parameter(torch.zeros(D))  # a known colour: its channels' sum
        s.ar = nn.Embedding(2 * 256, D)  # the head's R, then G
        s.heads = nn.ModuleList(nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 256)) for _ in range(3))

    def forward(s, pal, cells, geo, c, keep, rgb, hid):
        """codes (b, 64), cells (b, 256), geo, c, keep as SceneNet; rgb (b, 64, 3) ids, hid (b, 64) -> slot states (b, 64, D)"""
        c0 = torch.where(keep[:, None], s.cond(c), s.null)
        e = s.ech(rgb + torch.arange(3, device=rgb.device) * 256).sum(2)
        ep = s.pal(pal) + torch.where(hid[..., None], s.emask, e)
        x = torch.cat([(c0 + s.geo(geo))[:, None], ep, s.cell(cells)], 1) + s.pos
        return s.norm(s.enc(x))[:, 1:1 + SP.NS]

    def head(s, i, h, prev):
        """channel i's logits from slot states h (n, D) and the channels before it (list of (n,) ids)"""
        return s.heads[i](h + sum((s.ar(p + 256 * j) for j, p in enumerate(prev)), torch.zeros_like(h)))


def loss(net, pal, cells, geo, c, keep, rgb, used, g=None, rate=None):
    """-> nats per hidden colour (R + G + B CE): each window hides its used slots' colours with probability r"""
    b, dev = len(pal), pal.device
    r = torch.rand(b, 1, generator=g, device=dev) if rate is None else torch.full((b, 1), float(rate), device=dev)
    hid = used & (torch.rand(used.shape, generator=g, device=dev) < r)
    first = (torch.rand(used.shape, generator=g, device=dev) + used.float() * 2).argmax(1)  # one hidden slot at least
    hid[torch.arange(b, device=dev), first] |= used.any(1)
    h = net(pal, cells, geo, c, keep, rgb, hid)[hid]
    t = rgb[hid]
    return sum(Fn.cross_entropy(net.head(i, h, [t[:, j] for j in range(i)]).float(), t[:, i]) for i in range(3))


@torch.no_grad()
def draw(net, pal, cells, geo, c, keep, used, seed=0, temp=1.0):
    """-> rgb ids (b, 64, 3) for the used slots (0 elsewhere), one slot per step in a random order"""
    dev, b = pal.device, len(pal)
    g = torch.Generator(dev).manual_seed(seed)
    rgb = torch.zeros(b, SP.NS, 3, dtype=torch.long, device=dev)
    hid = used.clone()
    rank = torch.rand(used.shape, generator=g, device=dev).masked_fill(~used, 2).argsort(1).argsort(1)
    for k in range(int(used.sum(1).max())):
        sel = used & (rank == k)
        h = net(pal, cells, geo, c, keep, rgb, hid)[sel]
        x = []
        for i in range(3):
            x.append(torch.multinomial((net.head(i, h, x).float() / temp).softmax(-1), 1, generator=g)[:, 0])
        rgb[sel] = torch.stack(x, -1)
        hid &= ~sel
    return rgb


def load(path, dev):
    net = ColourNet().to(dev).eval()
    net.load_state_dict({k[7:]: v for k, v in torch.load(path, map_location=dev)["ema"].items() if k.startswith("module.")})
    return net


def deploy(pal, cells, geo, c, keep, used, seed=0):
    """scene_read's hook: the prior's draw in, exact Oklab colours (b, 64, 3) out, 0 on unused slots"""
    net = load(f"{os.environ['COLOUR_NET']}/best.pt", pal.device)
    with torch.autocast(pal.device.type, torch.bfloat16, enabled=pal.device.type == "cuda"):
        rgb = draw(net, pal, cells, geo, c, keep, used, seed=seed)
    n = used.sum(1).clamp(min=1)
    dup = sum(len(r) - len(torch.unique(r, dim=0)) for r in (rgb[j][used[j]] for j in range(len(rgb))))
    print(f"COLOUR head {os.environ['COLOUR_NET']}: {float(n.float().mean()):.1f} colours a window, {dup} repeated", flush=True)
    return lab_of(rgb) * used[..., None]


def code_dist(lab, used, KC):
    """per window: mean Oklab distance of its used colours to the nearest code"""
    d = torch.cdist(lab, KC[None].expand(len(lab), -1, -1)).min(-1)[0]
    return ((d * used).sum(1) / used.sum(1).clamp(min=1)).cpu().numpy()


def train():
    from pad.gen import harness
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict
    dev, OUT = os.environ.get("DEV", "cpu"), os.environ["PRIOR_OUT"]
    TRAIN_S, BATCH, WARM = float(os.environ.get("TRAIN_S", "3600")), int(os.environ.get("BATCH", "128")), os.environ["WARM"]
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    os.makedirs(OUT, exist_ok=True)
    S = SP.Data()
    tr, ev = np.flatnonzero(~S.held), np.flatnonzero(S.held)[:512]
    KC = torch.from_numpy(np.load(f"{os.path.dirname(WARM)}/colour_k{SP.NK}.npy"))
    net = ColourNet().to(dev)
    if not os.path.exists(f"{OUT}/last.pt"):
        w = {k[7:]: v for k, v in torch.load(WARM, map_location=dev)["ema"].items() if k.startswith("module.")}
        miss = net.load_state_dict(w, strict=False).missing_keys
        print(f"warm start from {WARM}; new: {sorted({k.split('.')[0] for k in miss})}", flush=True)
    ac = lambda: torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda")
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    opt = torch.optim.AdamW(net.parameters(), float(os.environ.get("LR", "2e-4")), betas=(0.9, 0.95), weight_decay=0.05)
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params (colour net), batch {BATCH}", flush=True)
    rng, re = np.random.default_rng(0), np.random.default_rng(5)

    def get(ix, r):
        pal, cells, geo, c, lab = S.batch(ix, KC, dev, r, full=True)
        return pal, cells, geo, c, torch.ones(len(ix), dtype=torch.bool, device=dev), rgb8(lab).to(dev), pal != SP.UNUSED

    EB = get(ev, re)
    rdup = sum(int(u.sum()) - len(torch.unique(x[u], dim=0)) for x, u in zip(EB[5], EB[6]))
    print(f"held: {int(EB[6].sum())} real colours, {rdup} repeated within a window", flush=True)

    def swatch(rgb, used):
        x = np.where(used.cpu().numpy()[..., None], rgb.cpu().numpy(), 128).astype(np.uint8)
        return x.reshape(8, 8, 3).repeat(8, 0).repeat(8, 1)

    def evaluate(step, t):
        e, m = ema.module.eval(), {}
        pal, cells, geo, c, keep, rgb, used = EB
        for r in (0.5, 1.0):
            g = torch.Generator(device=dev).manual_seed(5)
            with ac():
                m[f"ce_r{r:g}"] = float(np.mean([float(loss(e, *(x[i:i + 128] for x in EB), g=g, rate=r)) for i in range(0, len(ev), 128)]))
        with ac():
            dr = draw(e, pal, cells, geo, c, keep, used, seed=1)
        lr_, ld = lab_of(rgb).cpu(), lab_of(dr).cpu()
        cr, cd = code_dist(lr_, used.cpu(), KC), code_dist(ld, used.cpu(), KC)
        m["code_dist_real"], m["code_dist_drawn"] = float(cr.mean()), float(cd.mean())
        m["code_dist_auc"] = roc_auc_score(np.r_[np.ones(len(cr)), np.zeros(len(cd))], np.r_[cr, cd])
        m["repeats"] = float(sum(int(u.sum()) - len(torch.unique(x[u], dim=0)) for x, u in zip(dr, used)))
        u = used.cpu()
        f = lambda lab: torch.cat([lab[u], KC[pal.cpu()[u].clamp(max=SP.NK - 1)]], 1).numpy()  # a colour and its code
        X, y = np.r_[f(lr_), f(ld)], np.r_[np.ones(int(u.sum())), np.zeros(int(u.sum()))]
        p = cross_val_predict(HistGradientBoostingClassifier(max_iter=200), X, y, cv=3, method="predict_proba")[:, 1]
        m["colour_critic_auc"] = roc_auc_score(y, p)  # 0.5: a drawn colour reads as real given its code
        print("eval step", step, f"({t / 60:.0f} train-min):", "  ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
        k = harness.SHEET_ROWS
        cen = rgb8(KC[pal[:k].cpu().clamp(max=SP.NK - 1)])
        sheet = {"codes": [swatch(cen[i], used[i]) for i in range(k)], "real": [swatch(rgb[i], used[i]) for i in range(k)],
                 "drawn": [swatch(dr[i], used[i]) for i in range(k)]}
        net.train()
        return harness.Eval(m, "ce_r1", sheet)

    recipe = {k: os.environ.get(k) for k in ("D", "L", "BATCH", "NK", "WARM", "LR")}

    def step(i):
        with ac():
            l = loss(net, *get(rng.choice(tr, BATCH), rng))
        opt.zero_grad(set_to_none=True); l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); ema.update_parameters(net)
        return l

    harness.run(OUT, TRAIN_S, recipe, net, ema, opt, step=step, evaluate=evaluate)


if __name__ == "__main__":
    train()
