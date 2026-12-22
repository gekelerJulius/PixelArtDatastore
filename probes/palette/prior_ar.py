# An autoregressive scene prior (owner 2026-11-23, part 24). The masked-diffusion prior fits (train-held gap 0.13 nats a
# cell) but draws off-model: its own draws score 1.67 nats a cell against 1.385 for held windows, and 8x the steps,
# commit order, temperature and Gibbs revision close at most a fifth of that (prior_diag, prior_order). An any-order model
# learns each cell's conditional averaged over random masks, and chained one at a time those do not form one joint. An
# AR model trains exactly the conditionals its sampler chains, so its draws are its distribution.
# Sequence: the condition slot (caption or null, plus geo), then the 256 plan cells in raster order, then the 64 palette
# slots (tok.py's lightness-band layout), so the palette sees the whole plan. Outside cells are known at deploy (the
# window's shape): each input carries a flag for whether the token it predicts is outside, outside cells are forced, and
# the loss skips them. Same data, condition, caption drop and colour codes as scene_prior.py (cap's k-means).
# Evals on 512 held windows: exact held NLL a token (cells, palette); the T 1 draw against the real plans: the linear plan
# c2st (prior_c2st features, as prior_adv.py), all / counts / codes; distinct codes, equal neighbours, colours.
# ORDER=pal puts the 64 palette slots before the plan cells (part 25): drawn after a cooled plan the palette shrank
# (deploy log_colours), drawn first at T 1 the cooling cannot reach it. The checkpoint's recipe carries the order.
#   PRIOR_OUT=... [TRAIN_S=7200 BATCH=64 DEV=cuda ORDER=plan|pal] .venv/bin/python probes/palette/prior_ar.py
# For e2e_read.py: AR=1 SCENE=PRIOR_OUT.
import os
import shutil
import sys

import numpy as np

sys.path[:0] = [".", "probes/palette"]
INIT_KC = "scratchpad/scene_prior/cap"


def arnet(order="plan"):
    import torch
    from torch import nn
    import scene_prior as SP

    class ARNet(nn.Module):
        def __init__(s, D=SP.D, nl=SP.NL_):
            super().__init__()
            s.order = order
            s.pal, s.cell = nn.Embedding(SP.NK + 1, D), nn.Embedding(SP.PK + 1, D)
            s.cond, s.geo, s.null = nn.Linear(1152, D), nn.Linear(4, D), nn.Parameter(torch.zeros(D))
            s.outf = nn.Embedding(2, D)
            s.pos = nn.Parameter(torch.randn(1 + SP.NCELL + SP.NS, D) * 0.02)
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, SP.HEADS, 4 * D, 0.0, "gelu", batch_first=True,
                                                                     norm_first=True), nl, enable_nested_tensor=False)
            s.norm, s.ocell, s.opal = nn.LayerNorm(D), nn.Linear(D, SP.PK), nn.Linear(D, SP.NK + 1)

        def forward(s, cells, pal, geo, c, keep, outside):
            """cells (b, 256), pal (b, 64) ids (anything past the prefix is ignored), outside (b, 256) bools ->
            cell logits (b, 256, PK) predicting cell j at slot j, palette logits (b, 64, NK + 1)"""
            b, L = len(cells), 1 + SP.NCELL + SP.NS
            c0 = s.null.expand(b, -1) if c is None else torch.where(keep[:, None], s.cond(c), s.null)
            # slot j predicts token j + 1 of [cond, *first, *second]; the outside flag rides on the slots predicting cells
            pf = s.order == "pal"
            seq = [s.pal(pal), s.cell(cells)] if pf else [s.cell(cells), s.pal(pal)]
            x = torch.cat([(c0 + s.geo(geo))[:, None], *seq], 1)[:, :L - 1] + s.pos[:L - 1]
            fl, z = s.outf(outside.long()), torch.zeros(b, SP.NS, x.shape[-1], device=x.device)
            x = x + torch.cat([z, fl] if pf else [fl, z], 1)
            m = nn.Transformer.generate_square_subsequent_mask(L - 1, device=x.device)
            h = s.norm(s.enc(x, mask=m, is_causal=True))
            if pf:
                return s.ocell(h[:, SP.NS:]), s.opal(h[:, :SP.NS])
            return s.ocell(h[:, :SP.NCELL]), s.opal(h[:, SP.NCELL:])

    return ARNet()


def nll(net, cells, pal, geo, c, keep, SP):
    """per window: (cell nats summed over inside cells, number of inside cells, palette nats summed over 64 slots)"""
    from torch.nn import functional as Fn
    out = cells == SP.PK
    lc, lp = net(cells, pal, geo, c, keep, out)
    ec = (Fn.cross_entropy(lc.float().transpose(1, 2), cells.clamp(max=SP.PK - 1), reduction="none") * ~out).sum(1)
    ep = Fn.cross_entropy(lp.float().transpose(1, 2), pal, reduction="none").sum(1)
    return ec, (~out).sum(1), ep


def draw(net, cells_real, geo, c, keep, seed=0, temp=1.0, cold=None, cfg=None, pcfg=None, minp=0.0, **_):
    """the plan cells in raster order and the palette, in the net's order, outside cells forced -> pal, cells.
    TEMP and COLD (T0, FRAC: T0 for a window's first FRAC of inside cells) cool the cells only: the palette stays at
    T 1, since a cooled palette loses colours (part 18). CFG w: caption guidance, null + w (caption - null) on cells
    and palette (the net trains with the caption dropped, SP.DROP_C); PCFG sets the palette's weight apart (default CFG).
    MINP drops every token under minp x the likeliest, after guidance: guidance lifts rare tokens (todo/208 arm 1)"""
    import torch
    import scene_prior as SP
    dev, b = cells_real.device, len(cells_real)
    g = torch.Generator(dev).manual_seed(seed)
    out = cells_real == SP.PK
    first = (~out).cumsum(1) <= (~out).sum(1, keepdim=True) * (cold[1] if cold else 0)
    cells = torch.where(out, SP.PK, 0)
    pal = torch.zeros(b, SP.NS, dtype=torch.long, device=dev)
    with torch.no_grad():
        js = range(SP.NCELL + SP.NS)
        if net.order == "pal":
            js = [*js[SP.NCELL:], *js[:SP.NCELL]]
        for j in js:  # ponytail: no KV cache, 320 full passes; add one if draw time matters
            if j < SP.NCELL and out[:, j].all():
                continue
            lc, lp = net(cells, pal, geo, c, keep, out)
            if cfg or pcfg:
                uc, up = net(cells, pal, geo, c, torch.zeros_like(keep), out)
                wc = cfg or 1.0
                wp = wc if pcfg is None else pcfg
                lc, lp = uc + wc * (lc - uc), up + wp * (lp - up)
            if j < SP.NCELL:
                lg, t = lc[:, j], torch.where(first[:, j], cold[0] if cold else temp, temp)[:, None]
            else:
                lg, t = lp[:, j - SP.NCELL], 1.0
            pr = (lg.float() / t).softmax(-1)
            if minp:
                pr = torch.where(pr >= minp * pr.amax(-1, keepdim=True), pr, 0)
            x = torch.multinomial(pr, 1, generator=g)[:, 0]
            if j < SP.NCELL:
                cells[:, j] = torch.where(out[:, j], SP.PK, x)
            else:
                pal[:, j - SP.NCELL] = x
    return pal, cells


def load(out, dev):
    import torch
    ck = torch.load(f"{out}/best.pt", map_location=dev)
    net = arnet(ck.get("recipe", {}).get("ORDER", "plan")).to(dev).eval()
    net.load_state_dict({k[7:]: v for k, v in ck["ema"].items() if k.startswith("module.")})
    return net


def main():
    import torch
    from torch import nn
    from sklearn.metrics import roc_auc_score
    import scene_prior as SP
    from pad.gen import harness
    from pad.gen.colour import from_oklab
    from pad.gen.judges import c2st
    from plan_prior import plan_stats
    from prior_c2st import plan_feats
    dev, OUT = os.environ.get("DEV", "cuda"), os.environ["PRIOR_OUT"]
    TRAIN_S, BATCH, NEV = float(os.environ.get("TRAIN_S", "7200")), int(os.environ.get("BATCH", "64")), int(os.environ.get("NEV", "512"))
    os.makedirs(OUT, exist_ok=True)
    shutil.copy(f"{INIT_KC}/colour_k{SP.NK}.npy", OUT)
    KC = torch.from_numpy(np.load(f"{OUT}/colour_k{SP.NK}.npy"))
    S = SP.Data()
    tr, ev = np.flatnonzero(~S.held), np.flatnonzero(S.held)[:NEV]
    ORDER = os.environ.get("ORDER", "plan")
    net = arnet(ORDER).to(dev)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    opt = torch.optim.AdamW(net.parameters(), 3e-4, betas=(0.9, 0.95), weight_decay=0.05)
    ac = lambda: torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda")
    rng = np.random.default_rng(0)
    EB = S.batch(ev, KC, dev, np.random.default_rng(5), full=True)
    PKC = np.load("scratchpad/plan_k1024_s64.npy").astype(np.float32)
    PKC /= np.linalg.norm(PKC, axis=1, keepdims=True)
    d = PKC.shape[1]
    qr = plan_feats(EB[1].cpu().numpy(), PKC, SP.PK)
    lut = PKC - PKC.mean(0)
    lut = lut @ np.linalg.svd(lut, full_matrices=False)[2][:3].T
    lut = (lut - lut.min(0)) / (lut.max(0) - lut.min(0))
    print(f"AR scene prior: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params, batch {BATCH}, {len(tr)} train windows",
          flush=True)

    def step(i):
        ix = rng.choice(tr, BATCH)
        pal, cells, geo, c, _ = S.batch(ix, KC, dev, rng)
        keep = torch.rand(BATCH, device=dev) >= SP.DROP_C
        with ac():
            ec, n, ep = nll(net, cells, pal, geo, c, keep, SP)
        l = (ec.sum() + ep.sum()) / (n.sum() + BATCH * SP.NS)  # a token's mean, as scene_prior's loss
        opt.zero_grad(set_to_none=True)
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        ema.update_parameters(net)
        return l

    def plan_img(c):
        c = c.view(16, 16).cpu().numpy()
        return (np.where((c != SP.PK)[..., None], lut[np.minimum(c, SP.PK - 1)], 0.5).repeat(4, 0).repeat(4, 1) * 255).astype(np.uint8)

    def pal_img(p):
        rgb = ((from_oklab(KC[p.clamp(max=SP.NK - 1).cpu()]) + 1) / 2).clamp(0, 1).numpy()
        rgb[(p == SP.UNUSED).cpu().numpy()] = 0.5
        return (rgb.reshape(8, 8, 3).repeat(8, 0).repeat(8, 1) * 255).astype(np.uint8)

    def evaluate(step, t):
        e, m = ema.module.eval(), {}
        pal, cells, geo, c, _ = EB
        on = torch.ones(len(ev), dtype=torch.bool, device=dev)
        sl = [slice(i, i + 128) for i in range(0, len(ev), 128)]
        with torch.no_grad(), ac():
            r = [nll(e, cells[s], pal[s], geo[s], c[s], on[s], SP) for s in sl]
            dp, dc = (torch.cat(x) for x in zip(*[draw(e, cells[s], geo[s], c[s], on[s], seed=1) for s in sl]))
        m["cell_nll"] = float(sum(float(x[0].sum()) for x in r) / sum(float(x[1].sum()) for x in r))
        m["pal_nll"] = float(sum(float(x[2].sum()) for x in r) / (len(ev) * SP.NS))
        X = np.r_[qr, plan_feats(dc.cpu().numpy(), PKC, SP.PK)]
        lab, grp = np.r_[np.zeros(len(ev)), np.ones(len(ev))], np.tile(np.arange(len(ev)), 2)
        for name, ix in (("all", slice(None)), ("counts", slice(2 * d, None)), ("codes", slice(0, 2 * d))):
            m[f"c2st_{name}"] = float(roc_auc_score(lab, c2st(X[:, ix], lab, grp)))
        _, m["real_distinct"], m["real_nbr_eq"] = plan_stats(cells)
        _, m["drawn_distinct"], m["drawn_nbr_eq"] = plan_stats(dc)
        m["real_colours"] = float((pal != SP.UNUSED).sum(1).float().mean())
        m["drawn_colours"] = float((dp != SP.UNUSED).sum(1).float().mean())
        m["held_nll"] = m["cell_nll"] + m["pal_nll"]
        print("eval step", step, f"({t / 60:.0f} train-min):", "  ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
        k = harness.SHEET_ROWS
        sheet = {"real plan": [plan_img(cells[i]) for i in range(k)], "drawn plan": [plan_img(dc[i]) for i in range(k)],
                 "real palette": [pal_img(pal[i]) for i in range(k)], "drawn palette": [pal_img(dp[i]) for i in range(k)]}
        net.train()
        return harness.Eval(m, "held_nll", sheet, watch=("c2st_all", "c2st_counts"))

    recipe = {"kind": "ar", "D": SP.D, "L": SP.NL_, "BATCH": BATCH, "COND": SP.COND, "DROP_C": SP.DROP_C,
              **({"ORDER": ORDER} if ORDER != "plan" else {})}  # absent on the plan-first runs (arp1, arp2)
    harness.run(OUT, TRAIN_S, recipe, net, ema, opt, step=step, evaluate=evaluate)


if __name__ == "__main__":
    main()
