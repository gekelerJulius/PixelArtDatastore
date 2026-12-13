"""Edge-then-colour's one trainer, for stage A (links) and region B (colours), on pad.gen.harness's clock, stall rule
and checkpoints. It replaces probes/palette/links_mdm6.train and mdm.train's env knobs: what a run is lives in a
recipe (pad/gen/recipes/edgecol_*.toml), and its eval is pad.gen.edgecol.eval at the deploy draw.

    python -m pad.gen.edgecol.train RECIPE --out DIR [--hours 24] [--b B.pt] [--set train.rp=2 ...]

An A run is judged with B's checkpoint (--b) colouring its links; a B run on the bench's real links."""
import argparse
import dataclasses
import os

import numpy as np

from pad.gen import config
from pad.gen.edgecol import nets as N


@dataclasses.dataclass(frozen=True)
class Train:
    model: str        # "a" draws links, "b" colours regions, "ar" draws links autoregressively (arlink, option 6)
    arch: N.Arch
    data: str         # the scene maps' dir (pad.gen.edgecol.data.Maps)
    plan_k: str       # the plan's DINOv3 patch centres, arch.pk of them
    init: str         # "" starts fresh; a checkpoint whose net and EMA start a fork (new optimiser, clock at 0)
    batch: int
    lr: float
    betas: tuple
    wd: float
    clip: float       # grad-norm clip
    ema: float
    plan_drop: float  # share of windows trained with the plan dropped (pk + 1), so a draw can go without one
    cdrop: float      # A: share trained with the colour count hidden; 0 for B
    rp: float         # the hidden share is U^(1/rp): above 1 leans to mostly-hidden windows, where drawing starts
    rmin: float       # A: the hidden share is rmin + (1 - rmin) U^(1/rp): only mostly-hidden windows; 0 off
    flip: float       # A: the revision loss's top share of known links shown flipped (nets.a_loss); 0 for B
    cool: int         # the LR cooldown: steps of a linear decay to 0 from step 0 of this run (a fork); 0 keeps it constant
    plateau: float    # the LR's step down after `patience` stalled evals (harness.run); 0 keeps it constant
    patience: int     # stalled evals before a plateau step
    flat: float       # A: > 0 the held BCE (10+50+90% hidden) steps the LR instead, under this fall an hour (harness.run)
    self_flip: float  # A: > 0 re-draws the flip share from A's own guess (nets.a_loss), its BCE at this weight; 0 for B
    map_noise: float  # A: > 0 feeds the first guess sampled at this temperature (nets.a_loss, draw map=noise:t); 0 off
    prior: str        # A: the scene prior's dir (pad.gen.prior) that redraws plans; "" off
    redraw: float     # A: share of windows whose plan the prior partly redraws, U(0.1, 0.9) of the cells, given the rest
    pfeat: str        # A: the AR scene prior (pad.gen.prior.ar_load) whose per-cell states A reads (arch.pf); "" off
    pf_drop: float    # A: share of windows trained without the prior's states (zeros, as a plan-dropped window gets)
    ddo: str          # DDO (2503.01103, part 27): a pool of the chain's draws (pad.gen.edgecol.pool); "" trains on CE
    ddo_alpha: float  # the fake term's weight
    ddo_tau: float    # d = (ref's per-window loss - this net's) / tau, ref = init's EMA frozen; loss
                      # softplus(-d) on reals + alpha softplus(d) on the pool's fakes, both nets on one shared mask
    ddo_rate: float   # A: DDO plus this weight on each window's per-kind mean join probability's squared drift from
                      # ref's, on both batches: closes the rate shift both DDO runs on A took (part 30); 0 off
    malis: float      # A: the constrained-MALIS BCE's weight beside the plain BCE (nets.a_loss, part 29); 0 off
    malis_pow: float  # MALIS pair counts to this power: below 1 tames the few huge merges that drive the gradient
    malis_rate: bool  # each window's MALIS scaled by its hidden share over the batch mean (part 29, malis6)
    anchor: bool      # A: the plain BCE's target is init's frozen probability, the truth only via MALIS (malis7)
    lsd: float        # A: the LSD head's MSE weight (arch.lsd, nets.lsds, part 29); 0 off
    bself: float      # B: up to this share of known regions in B's own one-shot colours (nets.b_loss own); 0 off
    bnoise: float     # B: its shares scaled by exp(N(0, U(0, bnoise))) a colour (nets.jitter); 0 off
    bdrawn: str       # B: a pool.py --links pool of A's drawn links, majority real colours as targets; "" off
    bdrawn_share: float  # the share of each batch's rows on the pool's drawn links
    corner: float     # A: the hidden links around real border turns, their BCE again at this weight (nets.turns)
    corner_bal: bool  # A: the corner term weighted to the window's cut rate (nets.a_loss corner_bal)
    refit: str        # A: a best-of-k pool (pad.gen.edgecol.pool --k) whose drafts fill refit_share of a batch; "" off
    refit_share: float  # the share of each batch's rows the refit pool fills
    cut: float        # B: the share of windows with region-shaped extra cuts, touch rule off (option 3); 0 off
    zfree: float      # A with arch.zdim: the seed's free bits, nats a dimension its KL is not charged below
    zkl: float        # the seed's KL weight, against the BCE per hidden link (1: the ELBO's own scale)
    deep_k: int       # A: > 0 a deep_share of steps carry the map over this many gradient-free passes (nets.a_loss)
    deep_grad: int    # the passes with gradient after them, the last one scored
    deep_share: float # the share of steps on the deep map; the rest are plain steps
    fcol_smin: int    # A with arch.fcol: the smallest known-joins fragment shown its colour (nets.frag_real)
    fcol_swap: float  # the top share of the shown fragments swapped to a wrong colour, as B's guesses go wrong
    fcol_show: float  # the share of windows shown any colour


def fork(net, ema, path):
    """a fork's weights: equal shapes copy, a stem with new input channels gets them at zero (the fork starts identical)"""
    import torch
    dev = next(net.parameters()).device
    ck = torch.load(path, map_location=dev, weights_only=False)
    for mod, sd, pre in ((net, ck["net"], ""), (ema, ck["ema"], "module.")):
        if sd[pre + "plan.weight"].shape[1] != net.arch.d:  # the width fork: twice the width, the same function
            assert sd[pre + "plan.weight"].shape[1] * 2 == net.arch.d, "a width fork doubles d"
            sub = N.widen({k[len(pre):]: v.cpu() for k, v in sd.items() if k.startswith(pre)})
            sd = {**{k: v for k, v in sd.items() if not k.startswith(pre)}, **{pre + k: v.to(dev) for k, v in sub.items()}}
        own = mod.state_dict()
        sd = {**{k: v for k, v in own.items() if k.startswith(tuple(pre + x for x in ("det.", "pf.", "lsd.", "pal.", "palo.", "gd.", "fc.", "enc.", "zin.", "cqe.", "cqin.", "cqm")))},
              **sd}  # new inputs start at zero
        for k in (pre + "stem.weight", pre + "cand2.0.weight"):  # B's new candidate inputs too: the EMA skips its override
            want = own.get(k)
            if want is not None and sd[k].shape != want.shape:
                sd[k] = torch.cat([sd[k], want.new_zeros(want.shape[0], want.shape[1] - sd[k].shape[1], *want.shape[2:])], 1)
        mod.load_state_dict(sd)
    print(f"fork from {path} (step {ck['step']}, {ck['t'] / 60:.0f} train-min)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("recipe")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--b", help="A runs: the region B that colours the eval's links")
    ap.add_argument("--bench", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--spec", action="append", default=[], help="the eval's draw, as eval.py --set: a.revise=0.1")
    ap.add_argument("--eval-plan", help="the bench's plans from the scene prior (probes/palette/prior_bench.py), for "
                    "the evals: A read on the plans it gets at deploy")
    ap.add_argument("--eval-seeds", default="0", help="the in-run evals' draw seeds, their metrics averaged: best.pt "
                    "follows the mean (one seed's DINO is noisy, todo/212)")
    ap.add_argument("--guard", action="store_true", help="a fork's evals: best.pt follows the seeds' mean DINO only "
                    "while pixel/stroke/struct AUC, link share and regions hold against the step-0 read (eval.guarded)")
    ap.add_argument("--grad-ckpt", action="store_true", help="recompute the transformer blocks in backward: memory, not maths")
    args = ap.parse_args()
    r = config.load(args.recipe, Train, args.set)
    assert r.model in ("a", "b", "ar") and (r.model != "b" or r.cdrop == r.flip == r.self_flip == 0), r
    assert r.model != "ar" or not (r.flip or r.self_flip or r.map_noise or r.prior or r.pfeat or r.ddo or r.malis
                                   or r.anchor or r.lsd or r.corner or r.refit or r.init), "ar: plain CE, from scratch"
    assert not r.self_flip or r.flip, "self_flip re-draws the flip share: set flip"
    assert (r.model != "b") == (args.b is not None), "--b is for A runs, and they need it"
    assert (r.redraw > 0) == bool(r.prior) and (r.model == "a" or not r.redraw), "redraw needs a prior, and is for A"
    assert (r.arch.pf > 0) == bool(r.pfeat) and (r.model == "a" or not r.pfeat), "arch.pf needs pfeat, and is for A"
    assert not r.malis or (r.model == "a" and not (r.flip or r.ddo)), "MALIS: A, without flip or DDO"
    assert not r.corner or (r.model == "a" and not (r.flip or r.ddo or r.anchor)), "corner: A's plain loss"
    assert not r.corner_bal or r.corner, "corner_bal weights the corner term"
    assert not r.bself or (r.model == "b" and not r.ddo), "bself: B's plain loss"
    assert not r.bnoise or (r.model == "b" and not r.ddo and r.arch.share), "bnoise: a share B's plain loss"
    assert not r.bdrawn or (r.model == "b" and not (r.ddo or r.refit)), "bdrawn: B's plain loss"
    assert not r.refit or (r.model == "a" and not (r.ddo or r.redraw or r.pfeat)), "refit: A, real rows only"
    assert r.model == "b" or not r.cut, "train.cut is for B"
    assert not r.anchor or (r.model == "a" and r.init and not (r.ddo or r.flip or r.lsd)), "anchor: A, init"
    assert r.arch.lsd == (r.lsd > 0) and (r.model == "a" or not r.lsd), "train.lsd needs arch.lsd, and is for A"
    assert not r.ddo or (r.init and r.ddo_tau > 0 and not (r.pfeat or r.redraw or r.self_flip)), "DDO: init, tau"
    assert not r.ddo_rate or (r.ddo and r.model == "a"), "ddo_rate: A under DDO"
    assert not r.deep_k or (r.model == "a" and r.arch.self_cond and not (r.ddo or r.flip or r.malis or r.lsd or r.corner
                                                                        or r.anchor or r.map_noise)), "deep: A's plain loss"
    assert not (r.arch.zdim or r.arch.cq) or (r.model == "a" and not (r.ddo or r.anchor or r.malis)), "zdim, cq: A's plain loss"
    import torch
    from torch import nn
    from pad.gen import harness
    from pad.gen.judges import Judges
    from pad.gen.edgecol import eval as E
    from pad.gen.edgecol.data import Data
    torch.set_float32_matmul_precision("high")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = Data(r.data, r.plan_k, dev)
    assert D.plan.KC.shape[0] == r.arch.pk, f"{r.plan_k} has {D.plan.KC.shape[0]} codes, the arch {r.arch.pk}"
    from pad.gen.edgecol import arlink as R
    net = {"a": N.LinkNet, "b": N.RegionB, "ar": R.ARLink}[r.model](r.arch).to(dev)
    net.grad_ckpt = args.grad_ckpt
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(r.ema))
    if r.init and not os.path.exists(f"{args.out}/last.pt"):
        fork(net, ema, r.init)
        if r.ddo:  # the pool was drawn by init's EMA, so DDO's model and its reference both start there
            net.load_state_dict(ema.module.state_dict())
    if r.ddo or r.anchor:
        from pad.gen.edgecol.eval import load_net
        ref = load_net(r.init, dev)[0].requires_grad_(False)
    if r.ddo or r.refit or r.bdrawn:
        pool = {k: torch.as_tensor(v, device=dev) for k, v in np.load(r.ddo or r.refit or r.bdrawn).items()}
        ddo_log = []
    opt = torch.optim.AdamW(net.parameters(), r.lr, betas=r.betas, weight_decay=r.wd)
    bench = E.load_bench(dev, *([args.bench] if args.bench else []))
    if args.eval_plan:
        bench["bpl"] = torch.load(args.eval_plan, map_location=dev).to(bench["bpl"].dtype)
    if r.redraw:
        from pad.gen import prior as P
        assert N.OUTT == P.NS and r.arch.pk == P.PK
        SP, KC = P.load(r.prior, dev)
    if r.pfeat:  # the AR prior's cell states (todo/209 arm 1): the bench's from its saved captions and places
        from pad.gen import prior as P
        assert r.arch.pf == P.D and r.arch.pk == P.PK
        PA, KCA = P.ar_load(r.pfeat, dev)
        bc = torch.load("scratchpad/edgecol/bench_cond.pt", map_location=dev)  # probes/palette/bench_cond.py
        with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            bench["bpf"] = P.ar_feats(PA, P.palette(bench["bpv"], N.used(bench["btk"]), KCA), bench["bpl"].flatten(1),
                                      bc["geo"], bc["c"], torch.ones(len(bc["c"]), dtype=torch.bool, device=dev))
    if r.redraw or r.pfeat:
        caps = P.Captions()

    def redraw(m, pv, pl, geo, rows, rng, seed):
        """a share of the windows' plans partly redrawn by the scene prior: the hidden cells drawn given the window's
        real palette, its other cells, its caption and place (owner 2026-11-23: A trains on the plans it is given)"""
        sel = torch.from_numpy(rng.random(len(m)) < r.redraw).to(dev)
        if not sel.any():
            return pl
        k = sel.nonzero()[:, 0]
        c, has = caps.compose(rows[k.cpu().numpy()], rng)
        share = torch.from_numpy(rng.uniform(0.1, 0.9, (len(k), 1))).to(dev)
        hide = torch.cat([torch.zeros(len(k), P.NS, dtype=torch.bool, device=dev),
                          torch.rand(len(k), P.NCELL, device=dev) < share], 1)
        with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            _, cells = P.redraw(SP, P.palette(pv[k], N.used(m[k]), KC), pl[k].flatten(1), hide, geo[k],
                                torch.from_numpy(c).to(dev), torch.from_numpy(has).to(dev), seed=seed)
        return pl.index_put((k,), cells.view(-1, *pl.shape[1:]))
    J = Judges(bench["reals"], dev, real_f=bench["real_f"])
    B = E.load_net(args.b, dev)[0] if args.b else None
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params ({r.model}), {len(D.pool)} train rows, batch {r.batch}",
          flush=True)

    zlog = []

    def step(i):
        rng = np.random.default_rng(1000003 * i + 7)  # per step, so a resume replays what it would have drawn
        rows = rng.choice(D.pool, r.batch)
        if r.redraw or r.pfeat:
            m, pv, pl, geo = D.batch(rows, rng, geo=True)
            if r.redraw:
                pl = redraw(m, pv, pl, geo, rows, rng, i)
        else:
            m, pv, pl = D.batch(rows, rng)
        if r.refit:  # the first rows become pool drafts, each with the palette and plan it was drawn under
            n = round(r.refit_share * len(m))
            fk = torch.from_numpy(rng.choice(len(pool["fm"]), n)).to(dev)
            m, pv, pl = (torch.cat([pool[k][fk].to(x.dtype), x[n:]]) for k, x in (("fm", m), ("pv", pv), ("pl", pl)))
        blk = None
        if r.bdrawn:  # the first rows: real windows on A's drawn links, each with its palette and plan
            n = round(r.bdrawn_share * len(m))
            fk = torch.from_numpy(rng.choice(len(pool["m"]), n)).to(dev)
            m, pv, pl = (torch.cat([pool[k][fk].to(x.dtype), x[n:]]) for k, x in (("m", m), ("pv", pv), ("pl", pl)))
            blk = torch.cat([pool["lk"][fk].float(), N.links4(m[n:])])
        pf = None
        if r.pfeat:  # teacher-forced on the window's plan: at deploy the same states come from the prior's own draw
            c, has = caps.compose(rows, rng)
            with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
                pf = P.ar_feats(PA, P.palette(pv, N.used(m), KCA), pl.flatten(1), geo, torch.from_numpy(c).to(dev),
                                torch.from_numpy(has).to(dev))
        drop = torch.rand(len(pl), device=dev) < r.plan_drop
        pl = torch.where(drop[:, None, None], r.arch.pk + 1, pl)
        if pf is not None:  # a dropped plan's states would leak it
            pf = pf * ~(drop | (torch.rand(len(pl), device=dev) < r.pf_drop))[:, None, None, None]
        if r.cool:
            for pg in opt.param_groups:
                pg["lr"] = r.lr * max(0.0, 1 - i / r.cool)
        if r.ddo:
            fk = torch.from_numpy(rng.choice(len(pool["fm"]), r.batch)).to(dev)
            loss = ddo(i, (m, pv, pl), (pool["fm"][fk], pool["pv"][fk], pool["pl"][fk]))
        elif r.model == "ar":
            with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
                loss = R.loss(net, m, pl, cdrop=r.cdrop)
        else:
            z = kl = None
            if r.arch.zdim:  # the seed: a posterior sample, its KL charged above the free bits at the ELBO's scale
                with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
                    mu, lv = net.encode(m)
                z = mu + torch.randn_like(mu) * (lv / 2).exp()
                kl = (0.5 * (mu ** 2 + lv.exp() - 1 - lv)).mean(0)  # (zdim,) nats a window
                nh = N.valid(m, r.arch.nl).sum((1, 2, 3)).float().mean() * r.rp / (r.rp + 1)  # E[U^(1/rp)] hidden
                zlog.append(kl.detach())
                if len(zlog) == 200:
                    k = torch.stack(zlog).mean(0)
                    print(f"seed step {i}: KL {k.sum():.2f} nats, {int((k > 0.1).sum())} of {len(k)} dims over 0.1",
                          flush=True)
                    zlog.clear()
            if r.arch.cq:  # the coarse code: its first k channels a window, k uniform over 0..cq (nested, keep 0 none)
                keep = torch.randint(r.arch.cq + 1, (len(m),), device=dev)
                with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
                    z = net.code(m, keep)
            loss = N.a_loss(net, m, pl, cdrop=r.cdrop, rp=r.rp, flip=r.flip, self_flip=r.self_flip,
                            map_noise=r.map_noise, pf=pf, malis=r.malis, lsd=r.lsd, malis_pow=r.malis_pow,
                            malis_rate=r.malis_rate, pv=pv, ref=ref if r.anchor else None, corner=r.corner,
                            corner_bal=r.corner_bal, z=z,
                            deep_k=r.deep_k if r.deep_k and rng.random() < r.deep_share else 0, deep_grad=r.deep_grad,
                            fcol=(r.fcol_smin, r.fcol_swap, r.fcol_show)) if r.model == "a" else N.b_loss(net, m, pv, pl, rp=r.rp, cut=r.cut, own=r.bself,
                            noise=r.bnoise, lk=blk)
        if r.model == "a" and r.arch.zdim:
            loss = loss + r.zkl * kl.clamp(min=r.zfree).sum() / nh
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), r.clip)
        opt.step()
        ema.update_parameters(net)
        return loss

    def ddo(i, real, fake):
        """DDO's loss on a real and a fake batch: each window's log-likelihood ratio against ref, both nets on one mask"""
        def nll(f, b, seed):  # the global RNG too: nets' region features draw their random ids from it
            g = torch.Generator(dev).manual_seed(seed)
            with torch.random.fork_rng(devices=[dev] if dev == "cuda" else []):
                torch.manual_seed(seed)
                return N.a_loss(f, b[0], b[2], g, cdrop=r.cdrop, rp=r.rp, map_noise=r.map_noise, per=True, pv=b[1],
                                per_rate=bool(r.ddo_rate)) if r.model == "a" else N.b_loss(f, *b, g, rp=r.rp, per=True)
        d, hold, drift = [], 0.0, torch.zeros((), device=dev)
        for j, b in enumerate((real, fake)):
            with torch.no_grad():
                lr_ = nll(ref, b, 2 * i + j)
            ln = nll(net, b, 2 * i + j)
            if r.ddo_rate:  # same mask and links for both nets, so the drift is the rate move alone
                (lr_, pr), (ln, pn) = lr_, ln
                hold = hold + r.ddo_rate * ((pn - pr) ** 2).mean()
                drift = drift + (pn - pr).mean().detach() / 2  # the signed rate move, both batches
            d.append((lr_ - ln) / r.ddo_tau)
        ddo_log.append(torch.stack([d[0].mean(), d[1].mean(), drift]).detach())
        if len(ddo_log) == 100:
            dr, df, dp = torch.stack(ddo_log).mean(0).tolist()
            print(f"ddo step {i}: d_real {dr:+.3f} d_fake {df:+.3f}" + (f" rate drift {dp:+.4f}" if r.ddo_rate else ""),
                  flush=True)
            ddo_log.clear()
        return nn.functional.softplus(-d[0]).mean() + r.ddo_alpha * nn.functional.softplus(d[1]).mean() + hold

    def evaluate(i, t):
        e = ema.module.eval()
        spec = E.Spec() if r.model != "b" else E.Spec(oracle=True)
        for kv in args.spec:
            spec = E._set(spec, kv)
        if r.model != "b":
            seeds = [int(x) for x in args.eval_seeds.split(",")]
            out = E.guarded(e, B, bench, J, spec, f"{args.out}/evals/{i}", seeds, E.ref_metrics(args.out))
            if not args.guard:  # the plain mean: best.pt follows dino_fd32
                out = dataclasses.replace(out, key="dino_fd32")
        else:
            out = E.evaluate(None, e, bench, J, spec, f"{args.out}/evals/{i}")
        print(f"eval step {i} ({t / 60:.0f} train-min): " + E.line(out.metrics), flush=True)
        return out

    harness.run(args.out, args.hours * 3600, config.as_dict(r), net, ema, opt, step=step, evaluate=evaluate,
                plateau=r.plateau, patience=r.patience, flat=r.flat,
                probe=(lambda: sum(E.held_bce(ema.module.eval(), bench)[k] for k in ("bce10", "bce50", "bce90")))
                if r.model == "a" else None)


if __name__ == "__main__":
    main()
