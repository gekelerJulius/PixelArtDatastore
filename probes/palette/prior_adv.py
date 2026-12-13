# Stage 3 of the chain fine-tune (owner 2026-11-23, part 24): the scene prior trained against a critic of its draws.
# Why: the prior fits (train-held gap 0.13 nats a cell) but its draws are off-model, and no sampler fixes it
# (prior_order.py: order, temperature, Gibbs revision all read 0.63-0.67 plan c2st); prior_tell.py: the tell is layout
# (counts 0.75), not which cell shapes it picks (0.52-0.54). The prior's own likelihood cannot see that, so a critic does.
#   critic  a small transformer over a window's palette, plan cells, caption and place -> real / drawn logit, BCE on the
#           batch's real windows against the prior's draws of the same windows (so the caption tells it nothing)
#   prior   G draws a window with the deploy sampler (pad.gen.prior.redraw, cold 0.8:0.3); each draw's reward is the
#           critic's logit, its advantage the reward standardised within the window's G (GRPO). The policy loss is the
#           advantage times the draw's masked-diffusion bound (one random rate a draw, the diffu-GRPO one-step estimate
#           of -log p), beside the plain MDM loss on the real windows as the anchor that keeps it on the data.
# Evals: the deploy draw of 512 held windows (seed 1, as prior_order.py) against their real plans: a fresh linear plan
# c2st (prior_c2st features, not the trained critic), all features and the counts alone; distinct codes, equal
# neighbours, colours; held_nll as scene_prior's (the anchor's guard). Step 0 repeats prior_order's cold row.
# OUT/prior/ is the EMA prior as scene_prior writes it, for e2e_read.py (SCENE=OUT/prior).
#   PRIOR_OUT=... [TRAIN_S=7200 G=8 BATCH=32 BETA=0.5 LR=3e-5] .venv/bin/python probes/palette/prior_adv.py
import os
import shutil
import sys

import numpy as np

sys.path[:0] = [".", "probes/palette"]
INIT = os.environ.get("INIT", "scratchpad/scene_prior/cap")


def critic():
    import torch
    from torch import nn
    from pad.gen import prior as P

    class Critic(nn.Module):
        def __init__(s, d=256, nl=4):
            super().__init__()
            s.pal, s.cell = nn.Embedding(P.NK + 2, d), nn.Embedding(P.PK + 2, d)
            s.cond, s.geo = nn.Linear(1152, d), nn.Linear(4, d)
            s.pos = nn.Parameter(torch.randn(1 + P.NS + P.NCELL, d) * 0.02)
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 4 * d, 0.1, "gelu", batch_first=True, norm_first=True),
                                          nl, enable_nested_tensor=False)
            s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

        def forward(s, pal, cells, geo, c):
            x = torch.cat([(s.cond(c) + s.geo(geo))[:, None], s.pal(pal), s.cell(cells)], 1) + s.pos
            return s.out(s.enc(x)[:, 0])[:, 0]

    return Critic()


def bound(net, pal, cells, geo, c, keep, SP):
    """per window: the hidden tokens' CE / r at one random rate r a window, over its palette and inside cells"""
    import torch
    from torch.nn import functional as Fn
    b, dev = len(pal), pal.device
    r = torch.rand(b, 1, device=dev).clamp(min=0.05)
    hp, hc = torch.rand(pal.shape, device=dev) < r, (torch.rand(cells.shape, device=dev) < r) & (cells != SP.PK)
    lp, lc = net(pal.masked_fill(hp, SP.PMASK), cells.masked_fill(hc, SP.CMASK), geo, c, keep)
    e = (Fn.cross_entropy(lp.float().transpose(1, 2), pal, reduction="none") * hp).sum(1) + \
        (Fn.cross_entropy(lc.float().transpose(1, 2), cells.clamp(max=SP.PK - 1), reduction="none") * hc).sum(1)
    return e / r[:, 0] / (SP.NS + (cells != SP.PK).sum(1))


def main():
    import torch
    from torch import nn
    from torch.nn import functional as Fn
    from sklearn.metrics import roc_auc_score
    import scene_prior as SP
    from pad.gen import harness, prior as P
    from pad.gen.colour import from_oklab
    from pad.gen.judges import c2st
    from plan_prior import plan_stats
    from prior_c2st import plan_feats
    dev, OUT = os.environ.get("DEV", "cuda"), os.environ["PRIOR_OUT"]
    TRAIN_S, G, BATCH = float(os.environ.get("TRAIN_S", "7200")), int(os.environ.get("G", "8")), int(os.environ.get("BATCH", "32"))
    BETA, LR, CLR = float(os.environ.get("BETA", "0.5")), float(os.environ.get("LR", "3e-5")), float(os.environ.get("CLR", "1e-4"))
    os.makedirs(f"{OUT}/prior", exist_ok=True)
    shutil.copy(f"{INIT}/colour_k{P.NK}.npy", f"{OUT}/prior/")
    S = SP.Data()
    tr, ev = np.flatnonzero(~S.held), np.flatnonzero(S.held)[:512]
    gen, KC = P.load(INIT, dev)
    gen.train().requires_grad_(True)
    net = nn.ModuleDict({"gen": gen, "crit": critic().to(dev)})
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    opt = torch.optim.AdamW([{"params": gen.parameters(), "lr": LR}, {"params": net["crit"].parameters(), "lr": CLR}],
                            betas=(0.9, 0.95), weight_decay=0.05)
    ac = lambda: torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda")
    rng = np.random.default_rng(0)
    EB = S.batch(ev, KC.cpu(), dev, np.random.default_rng(5), full=True)
    PKC = np.load("scratchpad/plan_k1024_s64.npy").astype(np.float32)
    PKC /= np.linalg.norm(PKC, axis=1, keepdims=True)
    qr = plan_feats(EB[1].cpu().numpy(), PKC, SP.PK)
    d = PKC.shape[1]
    lut = PKC - PKC.mean(0)
    lut = lut @ np.linalg.svd(lut, full_matrices=False)[2][:3].T
    lut = (lut - lut.min(0)) / (lut.max(0) - lut.min(0))
    print(f"scene prior vs critic: {sum(p.numel() for p in gen.parameters()) / 1e6:.1f}M + "
          f"{sum(p.numel() for p in net['crit'].parameters()) / 1e6:.1f}M params, {G} draws x {BATCH} windows a step, "
          f"beta {BETA}, lr {LR}, critic lr {CLR}", flush=True)

    def deploy_draw(g, pal, cells, geo, c, seed):
        hide = torch.ones(len(cells), P.NS + P.NCELL, dtype=torch.bool, device=dev)
        with ac():
            return P.redraw(g, torch.full_like(pal, P.PMASK), cells, hide, geo, c, torch.ones(len(c), dtype=torch.bool, device=dev),
                            seed=seed)

    def step(i):
        ix = rng.choice(tr, BATCH)
        pal, cells, geo, c, _ = S.batch(ix, KC.cpu(), dev, rng, full=True)
        rep = lambda t: t.repeat_interleave(G, 0)
        gen.eval()
        dp, dc = deploy_draw(gen, rep(pal), rep(cells), rep(geo), rep(c), seed=i)
        gen.train()
        with ac():
            fr, ff = net["crit"](pal, cells, geo, c), net["crit"](dp, dc, rep(geo), rep(c))
            lcrit = Fn.binary_cross_entropy_with_logits(fr.float(), torch.ones_like(fr.float())) + \
                Fn.binary_cross_entropy_with_logits(ff.float(), torch.zeros_like(ff.float()))
            a = ff.detach().float().view(BATCH, G)
            a = ((a - a.mean(1, keepdim=True)) / (a.std(1, keepdim=True) + 1e-3)).flatten()
            lpol = (a * bound(gen, dp, dc, rep(geo), rep(c), torch.ones(len(dc), dtype=torch.bool, device=dev), P)).mean()
            keep = torch.rand(BATCH, device=dev) >= SP.DROP_C
            lp, lcl = SP.loss(gen, pal, cells, geo, c, keep)
        loss = lp + lcl + BETA * lpol + lcrit
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        nn.utils.clip_grad_norm_(net["crit"].parameters(), 1.0)
        opt.step()
        ema.update_parameters(net)
        return loss

    def plan_img(c):
        c = c.view(16, 16).cpu().numpy()
        return (np.where((c != P.PK)[..., None], lut[np.minimum(c, P.PK - 1)], 0.5).repeat(4, 0).repeat(4, 1) * 255).astype(np.uint8)

    def pal_img(p):
        rgb = ((from_oklab(KC[p.clamp(max=P.NK - 1)].cpu()) + 1) / 2).clamp(0, 1).numpy()
        rgb[(p == P.UNUSED).cpu().numpy()] = 0.5
        return (rgb.reshape(8, 8, 3).repeat(8, 0).repeat(8, 1) * 255).astype(np.uint8)

    def evaluate(step, t):
        e, m = ema.module["gen"].eval(), {}
        pal, cells, geo, c, _ = EB
        on = torch.ones(len(ev), dtype=torch.bool, device=dev)
        dp, dc = (torch.cat(x) for x in zip(*[deploy_draw(e, pal[i:i + 128], cells[i:i + 128], geo[i:i + 128], c[i:i + 128], 1)
                                               for i in range(0, len(ev), 128)]))
        X = np.r_[qr, plan_feats(dc.cpu().numpy(), PKC, SP.PK)]
        lab, grp = np.r_[np.zeros(len(ev)), np.ones(len(ev))], np.tile(np.arange(len(ev)), 2)
        for name, ix in (("all", slice(None)), ("counts", slice(2 * d, None)), ("codes", slice(0, 2 * d))):
            m[f"c2st_{name}"] = float(roc_auc_score(lab, c2st(X[:, ix], lab, grp)))
        _, m["real_distinct"], m["real_nbr_eq"] = plan_stats(cells)
        _, m["drawn_distinct"], m["drawn_nbr_eq"] = plan_stats(dc)
        m["real_colours"], m["drawn_colours"] = float((pal != P.UNUSED).sum(1).float().mean()), float((dp != P.UNUSED).sum(1).float().mean())
        tot = []
        for r in (0.1, 0.5, 0.9, 1.0):  # scene_prior's held_nll: the same rates and masks
            g = torch.Generator(device=dev).manual_seed(5)
            with ac():
                tot.append(np.mean([sum(float(x) for x in SP.loss(e, pal[i:i + 128], cells[i:i + 128], geo[i:i + 128], c[i:i + 128],
                                                                  on[i:i + 128], g=g, rate=r)) for i in range(0, len(ev), 128)]))
        m["held_nll"] = float(np.mean(tot))
        with ac():
            cr = torch.cat([ema.module["crit"](pal[i:i + 128], cells[i:i + 128], geo[i:i + 128], c[i:i + 128]) for i in range(0, len(ev), 128)])
            cf = torch.cat([ema.module["crit"](dp[i:i + 128], dc[i:i + 128], geo[i:i + 128], c[i:i + 128]) for i in range(0, len(ev), 128)])
        m["critic_auc"] = float(roc_auc_score(lab, -torch.cat([cr, cf]).float().cpu().numpy()))  # its own read (in-sample)
        print("eval step", step, f"({t / 60:.0f} train-min):", "  ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
        k = harness.SHEET_ROWS
        sheet = {"real plan": [plan_img(cells[i]) for i in range(k)], "drawn plan": [plan_img(dc[i]) for i in range(k)],
                 "real palette": [pal_img(pal[i]) for i in range(k)], "drawn palette": [pal_img(dp[i]) for i in range(k)]}
        net.train()
        return harness.Eval(m, "c2st_all", sheet, watch=("c2st_counts", "c2st_codes"))

    recipe = {"init": INIT, "G": G, "BATCH": BATCH, "BETA": BETA, "LR": LR, "CLR": CLR}
    harness.run(OUT, TRAIN_S, recipe, net, ema, opt, step=step, evaluate=evaluate)
    best = torch.load(f"{OUT}/best.pt", map_location="cpu")["ema"]  # the prior alone, as scene_prior saves it
    torch.save({"ema": {f"module.{k[len('module.gen.'):]}": v for k, v in best.items() if k.startswith("module.gen.")}},
               f"{OUT}/prior/best.pt")


if __name__ == "__main__":
    main()
