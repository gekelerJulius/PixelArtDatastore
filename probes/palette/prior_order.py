# Does the scene prior's commit order cause its off-model draws? (2026-11-23, part 24.) prior_diag.py: the prior's own draws
# score 0.29 nats a cell worse than real held windows under its own bound (1.67 against 1.39), and 256 steps barely help
# (1.62), so it is not parallel commits: early cells drawn in random order from vague guesses that later cells cannot fit.
# Arms, all at 32 steps on the pow:2 schedule: the random order at T 1 (scene_prior.draw), the deploy cold sampler, and
# confidence order (MaskGIT: commit the hidden tokens whose sampled code is likeliest, plus Gumbel noise at scale g
# annealed to 0, as their choice temperature). Read: the bound (prior_diag's), distinct codes and equal neighbours against
# real, and a plan-shape c2st (prior_c2st's features). A good arm sits near real on all, not below (a mode-seeking order
# scores likelier than real and narrows plans).
# Result (part 24): random T1 is too busy (bound 1.67, c2st 0.65), cold too smooth (1.23, 0.67), confidence collapses
# (5 colours: "unused" is the likeliest token). ARMS=gibbs: a draw, then rounds that hide a random share of its cells
# and redraw them at T 1 given the rest (pad.gen.prior.redraw), read after each round: does revision walk the draw back
# onto the model's distribution?
#   taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python probes/palette/prior_order.py [SCENE=...]
import os
import sys

import numpy as np

sys.path[:0] = [".", "probes/palette"]


def draw_conf(SP, net, cells_real, geo, c, keep, seed=0, steps=32, gumbel=1.0):
    """scene_prior.draw with the commit order by confidence: each step samples every hidden token, then commits the
    schedule's count of them with the highest log p(sample) + gumbel * (1 - k / steps) * Gumbel noise"""
    import torch
    from draw_order_probe import schedule
    b = len(cells_real)
    g = torch.Generator().manual_seed(seed)
    pal = torch.full((b, SP.NS), SP.PMASK)
    cells = torch.where(cells_real == SP.PK, SP.PK, SP.CMASK)
    free = torch.cat([torch.ones_like(pal, dtype=torch.bool), cells == SP.CMASK], 1)
    cum = torch.tensor([[0, *schedule(int(k), steps, "pow:2")] for k in free.sum(1).tolist()])
    for k in range(steps):
        lp, lc = net(pal, cells, geo, c, keep)
        lg = torch.cat([Fn_pad(lp.float(), SP.PK + 1), Fn_pad(lc.float(), SP.PK + 1)], 1).log_softmax(-1)
        x = torch.multinomial(lg.exp().flatten(0, 1), 1, generator=g).view(b, -1)
        conf = lg.gather(-1, x[..., None])[..., 0]
        u = torch.rand(conf.shape, generator=g).clamp(1e-9, 1 - 1e-9)
        conf = (conf - gumbel * (1 - k / steps) * (-u.log()).log()).masked_fill(~free, -1e9)
        r = conf.argsort(1, descending=True).argsort(1)
        sel = free & (r < (cum[:, k + 1] - cum[:, k])[:, None])
        tok = torch.cat([pal, cells], 1)
        tok = torch.where(sel, x, tok)
        pal, cells, free = tok[:, :SP.NS], tok[:, SP.NS:], free & ~sel
    return pal, cells


def Fn_pad(x, n):
    """logits padded with -inf to n classes, so palette and cell heads share one tensor"""
    import torch
    return torch.cat([x, x.new_full((*x.shape[:-1], n - x.shape[-1]), -float("inf"))], -1)


def main():
    import torch
    from sklearn.metrics import roc_auc_score
    import scene_prior as SP
    from pad.gen import prior as P  # its redraw with everything hidden is the deploy cold sampler
    from plan_prior import plan_stats
    from prior_diag import bound
    from prior_c2st import plan_feats
    from pad.gen.judges import c2st
    SCENE = os.environ.get("SCENE", "scratchpad/scene_prior/cap")
    torch.set_num_threads(12)
    torch.set_grad_enabled(False)  # the bound on real windows runs outside the arms' no_grad
    S = SP.Data()
    KC = torch.from_numpy(np.load(f"{SCENE}/colour_k{SP.NK}.npy")).float()
    net = SP.SceneNet().eval()
    net.load_state_dict({k[7:]: v for k, v in torch.load(f"{SCENE}/best.pt", map_location="cpu")["ema"].items()
                         if k.startswith("module.")})
    held = np.flatnonzero(S.held)[:512]
    pal, cells, geo, c, _ = S.batch(held, KC, "cpu", np.random.default_rng(5), full=True)
    on = torch.ones(len(held), dtype=torch.bool)
    PKC = np.load("scratchpad/plan_k1024_s64.npy").astype(np.float32)
    PKC /= np.linalg.norm(PKC, axis=1, keepdims=True)
    qr = plan_feats(cells.numpy(), PKC, SP.PK)
    chunks = lambda f: [torch.cat(t) for t in zip(*[f(sl) for sl in (slice(i, i + 128) for i in range(0, len(held), 128))])]
    arms = {"random T1": lambda s: SP.draw(net, cells[s], geo[s], c[s], on[s], seed=1),
            "cold (deploy)": lambda s: P.redraw(net, torch.full_like(pal[s], SP.PMASK), cells[s], torch.ones(len(cells[s]), SP.NS + SP.NCELL,
                                                dtype=torch.bool), geo[s], c[s], on[s], seed=1)}
    if os.environ.get("ARMS") == "gibbs":
        def gibbs(start, rounds, share=0.3):
            def f(s):
                dp, dc = base[start](s)
                for r in range(rounds):
                    g = torch.Generator().manual_seed(100 + r)
                    hide = torch.cat([torch.zeros_like(dp, dtype=torch.bool), torch.rand(dc.shape, generator=g) < share], 1)
                    dp, dc = P.redraw(net, dp, dc, hide, geo[s], c[s], on[s], seed=200 + r, steps=8, cold=(1.0, 0.0))
                return dp, dc
            return f
        base = dict(arms)
        arms = {f"{a} + gibbs {k}": gibbs(a, k) for a in base for k in (2, 6)}
    else:
        for gs in (0.0, 1.0, 3.0):
            arms[f"confidence g{gs:g}"] = lambda s, gs=gs: draw_conf(SP, net, cells[s], geo[s], c[s], on[s], seed=1, gumbel=gs)
    print(f"{len(held)} held windows; real: distinct {plan_stats(cells)[1]:.1f}, equal neighbours {plan_stats(cells)[2]:.3f}, "
          f"bound cells {np.concatenate([bound(SP, net, *[t[i:i + 128] for t in (pal, cells, geo, c)])[1] for i in range(0, len(held), 128)]).mean():.3f}", flush=True)
    with torch.no_grad():
        for name, f in arms.items():
            dp, dc = chunks(f)
            bc = np.concatenate([bound(SP, net, dp[i:i + 128], dc[i:i + 128], geo[i:i + 128], c[i:i + 128])[1]
                                 for i in range(0, len(held), 128)])
            qd = plan_feats(dc.numpy(), PKC, SP.PK)
            lab, grp = np.r_[np.zeros(len(held)), np.ones(len(held))], np.tile(np.arange(len(held)), 2)
            auc = roc_auc_score(lab, c2st(np.r_[qr, qd], lab, grp))
            _, dist, eq = plan_stats(dc)
            print(f"  {name:16s} distinct {dist:.1f}  equal neighbours {eq:.3f}  bound cells {bc.mean():.3f}  "
                  f"plan c2st AUC {auc:.3f}  colours {float((dp != SP.UNUSED).sum(1).float().mean()):.1f} "
                  f"(real {float((pal != SP.UNUSED).sum(1).float().mean()):.1f})", flush=True)


if __name__ == "__main__":
    main()
