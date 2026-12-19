# A B for plans (owner 2026-11-23, part 24): the stage-2 ceiling of a two-stage scene prior. Given the real plan's links
# (does a cell's code differ from its right and its lower neighbour, as A's links over pixels), the caption and geo, a
# masked-diffusion model fills the plan's codes. prior_regions.py filled real regions with the cell-trained prior and its
# codes read worse (c2st codes 0.70 against the plain T 1 draw's 0.58), but that prior never saw regions; this one
# trains on them. If its T 1 codes read near 0.5, stage 2 works and the question is drawing regions (an A for plans);
# if they stay near 0.6-0.7, the code choice is hard even with the layout known, and two stages buy nothing.
# Warm from the cap prior (scene_prior.SceneNet plus a link embedding on each cell); the palette is hidden throughout.
#   PRIOR_OUT=... [DEV=cpu TRAIN_S=7200 BATCH=64] .venv/bin/python probes/palette/plan_b.py
import os
import sys

import numpy as np

sys.path[:0] = [".", "probes/palette"]
INIT = "scratchpad/scene_prior/cap"


def links(cells, PK):
    """(b, 256) codes -> (b, 256) in 0..3: bit 0 the right neighbour differs, bit 1 the lower one (none at the edge)"""
    import torch
    g = cells.view(-1, 16, 16)
    r = torch.zeros_like(g, dtype=torch.long)
    r[:, :, :-1] += (g[:, :, :-1] != g[:, :, 1:]).long()
    r[:, :-1] += 2 * (g[:, :-1] != g[:, 1:]).long()
    return r.flatten(1)


def planb():
    import torch
    from torch import nn
    import scene_prior as SP

    class PlanB(SP.SceneNet):
        def __init__(s):
            super().__init__()
            s.link = nn.Embedding(4, SP.D)
            nn.init.zeros_(s.link.weight)  # warm start: the cap prior's function until the links are learned

        def forward(s, pal, cells, geo, c, keep, lk):
            b = len(pal)
            c0 = torch.where(keep[:, None], s.cond(c), s.null)
            x = torch.cat([(c0 + s.geo(geo))[:, None], s.pal(pal), s.cell(cells) + s.link(lk)], 1) + s.pos
            h = s.norm(s.enc(x))
            return s.ocell(h[:, 1 + SP.NS:])

    return PlanB()


def loss(net, cells, geo, c, keep, SP, g=None, rate=None):
    import torch
    from torch.nn import functional as Fn
    b, dev = len(cells), cells.device
    r = torch.rand(b, 1, generator=g, device=dev) if rate is None else torch.full((b, 1), float(rate), device=dev)
    hc = (torch.rand(cells.shape, generator=g, device=dev) < r) & (cells != SP.PK)
    pal = torch.full((b, SP.NS), SP.PMASK, device=dev)
    lc = net(pal, cells.masked_fill(hc, SP.CMASK), geo, c, keep, links(cells, SP.PK))
    return Fn.cross_entropy(lc[hc].float(), cells[hc])


def draw(net, cells_real, geo, c, keep, SP, seed=1, steps=32, temp=None):
    """the inside cells from all hidden in one random order on the pow:2 schedule, links and outside given"""
    import torch
    from draw_order_probe import schedule
    temp = temp or float(os.environ.get("PB_TEMP", "1"))  # e2e_read's planb arm passes no temp
    dev, b = cells_real.device, len(cells_real)
    g = torch.Generator(dev).manual_seed(seed)
    lk = links(cells_real, SP.PK)
    pal = torch.full((b, SP.NS), SP.PMASK, device=dev)
    cells = torch.where(cells_real == SP.PK, SP.PK, SP.CMASK)
    free = cells == SP.CMASK
    rank = torch.rand(free.shape, generator=g, device=dev).masked_fill(~free, 2).argsort(1).argsort(1)
    cum = torch.tensor([[0, *schedule(int(k), steps, "pow:2")] for k in free.sum(1).tolist()], device=dev)
    with torch.no_grad():
        for k in range(steps):
            lc = net(pal, cells, geo, c, keep, lk)
            sel = free & (rank >= cum[:, k, None]) & (rank < cum[:, k + 1, None])
            x = torch.multinomial((lc.float() / temp).softmax(-1).flatten(0, 1), 1, generator=g).view(b, -1)
            cells = torch.where(sel, x, cells)
    return cells


def main():
    import torch
    from torch import nn
    from sklearn.metrics import roc_auc_score
    import scene_prior as SP
    from pad.gen import harness
    from pad.gen.judges import c2st
    from plan_prior import plan_stats
    from prior_c2st import plan_feats
    dev, OUT = os.environ.get("DEV", "cpu"), os.environ["PRIOR_OUT"]
    TRAIN_S, BATCH = float(os.environ.get("TRAIN_S", "7200")), int(os.environ.get("BATCH", "64"))
    torch.set_num_threads(int(os.environ.get("THREADS", "12")))
    KC = torch.from_numpy(np.load(f"{INIT}/colour_k{SP.NK}.npy"))
    S = SP.Data()
    tr, ev = np.flatnonzero(~S.held), np.flatnonzero(S.held)[:512]
    net = planb().to(dev)
    w = {k[7:]: v for k, v in torch.load(f"{INIT}/best.pt", map_location=dev)["ema"].items() if k.startswith("module.")}
    print("warm from cap; new:", net.load_state_dict(w, strict=False).missing_keys, flush=True)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    opt = torch.optim.AdamW(net.parameters(), 3e-4, betas=(0.9, 0.95), weight_decay=0.05)
    ac = lambda: torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda")
    rng = np.random.default_rng(0)
    _, cells_e, geo_e, c_e, _ = S.batch(ev, KC, dev, np.random.default_rng(5), full=True)
    on = torch.ones(len(ev), dtype=torch.bool, device=dev)
    PKC = np.load("scratchpad/plan_k1024_s64.npy").astype(np.float32)
    PKC /= np.linalg.norm(PKC, axis=1, keepdims=True)
    d = PKC.shape[1]
    qr = plan_feats(cells_e.cpu().numpy(), PKC, SP.PK)
    sl = [slice(i, i + 128) for i in range(0, len(ev), 128)]
    lut = PKC - PKC.mean(0)
    lut = lut @ np.linalg.svd(lut, full_matrices=False)[2][:3].T
    lut = (lut - lut.min(0)) / (lut.max(0) - lut.min(0))

    def plan_img(c):
        c = c.view(16, 16).cpu().numpy()
        return (np.where((c != SP.PK)[..., None], lut[np.minimum(c, SP.PK - 1)], 0.5).repeat(4, 0).repeat(4, 1) * 255).astype(np.uint8)

    def step(i):
        ix = rng.choice(tr, BATCH)
        _, cells, geo, c, _ = S.batch(ix, KC, dev, rng)
        keep = torch.rand(BATCH, device=dev) >= SP.DROP_C
        with ac():
            l = loss(net, cells, geo, c, keep, SP)
        opt.zero_grad(set_to_none=True)
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        ema.update_parameters(net)
        return l

    def evaluate(step, t):
        e, m = ema.module.eval(), {}
        with torch.no_grad(), ac():
            for r in (0.5, 1.0):
                g = torch.Generator(device=dev).manual_seed(5)
                m[f"cell_r{r:g}"] = float(np.mean([float(loss(e, cells_e[s], geo_e[s], c_e[s], on[s], SP, g=g, rate=r)) for s in sl]))
            dc = torch.cat([draw(e, cells_e[s], geo_e[s], c_e[s], on[s], SP) for s in sl])
        X = np.r_[qr, plan_feats(dc.cpu().numpy(), PKC, SP.PK)]
        lab, grp = np.r_[np.zeros(len(ev)), np.ones(len(ev))], np.tile(np.arange(len(ev)), 2)
        for name, ix in (("all", slice(None)), ("counts", slice(2 * d, None)), ("codes", slice(0, 2 * d))):
            m[f"c2st_{name}"] = float(roc_auc_score(lab, c2st(X[:, ix], lab, grp)))
        _, m["real_distinct"], m["real_nbr_eq"] = plan_stats(cells_e)
        _, m["drawn_distinct"], m["drawn_nbr_eq"] = plan_stats(dc)
        m["link_agree"] = float((links(dc, SP.PK) == links(cells_e, SP.PK))[cells_e != SP.PK].float().mean())
        print("eval step", step, f"({t / 60:.0f} train-min):", "  ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
        net.train()
        k = harness.SHEET_ROWS
        sheet = {"real plan": [plan_img(cells_e[i]) for i in range(k)], "filled plan": [plan_img(dc[i]) for i in range(k)]}
        return harness.Eval(m, "cell_r1", sheet, watch=("c2st_codes", "c2st_all"))

    recipe = {"init": INIT, "BATCH": BATCH}
    harness.run(OUT, TRAIN_S, recipe, net, ema, opt, step=step, evaluate=evaluate)


if __name__ == "__main__":
    main()
