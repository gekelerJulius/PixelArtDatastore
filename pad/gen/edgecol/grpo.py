"""I14 (idea-survey 04): GRPO on hold1 on its own trajectories. Learning 39 puts 70% of hold1's gap in the first 30% of
its draw, where early commits compound, and learning 67 says the error is how A draws, not what it knows. A loss on
real windows at random masks never visits those states, so here the gradient lives on the states the draw visits.

One update: `groups` training windows, `size` draws of each by the live net (the deploy draw: 512 steps, sq,
revise 0.3), coloured by a frozen B. Each draw's reward is minus a ConvNeXt critic's logit (reals against draws, as
probes/palette/critic_pick.py; pick7's critic read AUC 0.93), less penalties on its link share and region count
against its own real window's; the advantage is the group's z-score. log pi of a draw is the sum of log p over its
commits, estimated on `k` stratified steps of the 512 that draw_a records (state, commits and the RNG state that
regfeat's region ids come from, so the re-run is the draw's own forward); revision's flips are thresholds, not samples,
so they are the environment. Brakes (learning 57): exact Bernoulli KL to frozen init on the sampled commits, a small
LR, a critic refit on the latest draws each update, and a stop when the link share moves (the share hold DDO lacked,
learning 59). The eval is edgecol.eval's deploy read with the same B, so `best.pt` reads as every A has.

    HF_HUB_OFFLINE=1 python -m pad.gen.edgecol.grpo pad/gen/recipes/edgecol_grpo.toml --out DIR [--hours 5] [--set grpo.lr=1e-5]

A resume restores the net, EMA, optimiser (harness) and the critic (OUT/critic.pt, every 10 updates); the critic's
fake buffer restarts from the pool."""
import argparse
import dataclasses
import json
import os
import time

import numpy as np

from pad.gen import config
from pad.gen.edgecol import nets as N


@dataclasses.dataclass(frozen=True)
class Grpo:
    init: str         # A to tune (its EMA weights) and the KL's frozen reference
    b: str            # the frozen B that colours every draw, the reward's and the eval's
    data: str
    plan_k: str
    pool: str         # a critic_pick OUT whose draws.npz (reals tm, draws fm, palettes tpv) starts the critic
    groups: int       # training windows an update
    size: int         # draws a window; groups * size is one draw batch, re-run whole (regfeat's ids are batch-shaped)
    k: int            # sampled steps a draw, one per k-th of the steps
    lr: float
    betas: tuple
    wd: float
    clip: float
    ema: float
    kl: float         # weight of the mean KL(net || init) a sampled commit
    w_share: float    # reward - w_share * |draw's 4-link share - its real's|
    w_reg: float      # reward - w_reg * |log((draw's regions + 1) / (real's + 1))|
    crit_init: int    # critic steps on the pool before the first update (kept at its best held AUC)
    crit_steps: int   # critic steps an update, half its fakes from this update's draws
    crit_buf: int     # fakes kept for the critic (FIFO, seeded with the pool's)
    crit_lr: float
    band: float       # stop when the eval's link share moves band from the step-0 eval's, or the training draws'
                      # mean share drift (last 30 updates) moves band from its first 30 updates'


def advantages(r, size):
    """(groups * size,) rewards, each group's draws adjacent -> its z-scores (0 where a group's rewards are equal)"""
    g = r.view(-1, size)
    return ((g - g.mean(1, keepdim=True)) / (g.std(1, keepdim=True) + 1e-6)).flatten()


def commit_terms(net, ref, e, m, pl, cnt, temp=1.0, bias=0.0):
    """one recorded step e (draw_a's rec) re-run -> (per-window sum of log p of its commits (b,), with grad through net;
    the summed KL(net || ref) over them; their count). The RNG state is the draw's, so regfeat draws the same ids."""
    import torch
    at = e["sel"].any(-1).nonzero()
    if not len(at):
        z = torch.zeros(len(m), device=m.device)
        return z, z.sum(), 0
    w, y, x = at.unbind(1)
    sel, val = e["sel"][w, y, x], e["val"][w, y, x].float()
    args = (e["lk"].float(), e["kn"].float(), m != N.OUTT, pl, at, e["soft"], cnt)
    lo = []
    for f in (net, ref):
        cuda = m.device.type == "cuda"
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []), \
                torch.autocast(m.device.type, torch.bfloat16, enabled=cuda), torch.set_grad_enabled(f is net):
            (torch.cuda.set_rng_state if cuda else torch.set_rng_state)(e["rng"])
            lo.append(((f(*args).float() + bias) / temp))
    lp = -torch.nn.functional.binary_cross_entropy_with_logits(lo[0], val, reduction="none") * sel
    p, q = lo[0].sigmoid(), lo[1].sigmoid()
    kl = (p * (p.clamp(min=1e-6).log() - q.clamp(min=1e-6).log())
          + (1 - p) * ((1 - p).clamp(min=1e-6).log() - (1 - q).clamp(min=1e-6).log())) * sel
    return torch.zeros(len(m), device=m.device).index_add(0, w, lp.sum(-1)), kl.sum(), int(sel.sum())


def window_share(lk, v):
    """(b,) each window's share of its valid right and down links that are on (nets.stats per window)"""
    lk, v = lk[..., :2].float(), v[..., :2].float()
    return (lk * v).flatten(1).sum(1) / v.flatten(1).sum(1).clamp(min=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("recipe")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=5.0)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--eval-seeds", default="0,100,200,300", help="the in-run evals' draw seeds (eval.guarded)")
    ap.add_argument("--snap-every", type=int, default=0, help="every N updates, the EMA weights to OUT/snaps/uN.pt: "
                    "the run's curve, read afterwards on the same seeds (todo/214)")
    args = ap.parse_args()
    r = config.load(args.recipe, Grpo, args.set)
    import timm
    import torch
    from sklearn.metrics import roc_auc_score
    from pad.gen import harness
    from pad.gen.colour import from_oklab
    from pad.gen.edgecol import draw as D, eval as E
    from pad.gen.edgecol.data import Data
    from pad.gen.judges import Judges
    F_ = torch.nn.functional
    torch.set_float32_matmul_precision("high")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = args.out
    os.makedirs(out, exist_ok=True)
    net = E.load_net(r.init, dev)[0].train().requires_grad_(True)
    net.grad_ckpt = True
    ref = E.load_net(r.init, dev)[0].requires_grad_(False)
    B = E.load_net(r.b, dev)[0].requires_grad_(False)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(r.ema))
    opt = torch.optim.AdamW(net.parameters(), r.lr, betas=r.betas, weight_decay=r.wd)
    da, db = D.ADraw(revise=0.3), D.BDraw()
    assert not da.cal and da.temp == 1 and da.bias == 0 and not da.map, "log p reads the plain sigmoid of A's logit"
    data = Data(r.data, r.plan_k, dev)
    bench = E.load_bench(dev)
    J = Judges(bench["reals"], dev, real_f=bench["real_f"])

    def render(tk, pv):  # critic_pick.render: tokens -> (b, 3, G, G) uint8 by each window's own Oklab palette, 0 outside
        tk = torch.as_tensor(tk, device=dev).long()
        lab = pv[torch.arange(len(tk), device=dev)[:, None, None], tk.clamp(max=N.OUTT - 1)]
        rgb = ((from_oklab(lab) + 1) / 2).clamp(0, 1) * 255
        return torch.where((tk != N.OUTT)[..., None], rgb, 0).round().byte().permute(0, 3, 1, 2).cpu()

    # the critic: critic_pick's model and augmentations; logit > 0 says draw
    torch.manual_seed(0)
    cnet = timm.create_model("convnext_tiny", pretrained=True, num_classes=1).to(dev)
    c = cnet.pretrained_cfg
    mean, std = (torch.tensor(v, device=dev)[:, None, None] for v in (c["mean"], c["std"]))
    fwd = lambda x, f=cnet: f((x.float().to(dev).repeat_interleave(2, 2).repeat_interleave(2, 3) / 255 - mean) / std)[:, 0]  # noqa: E731
    copt = torch.optim.AdamW(cnet.parameters(), r.crit_lr, weight_decay=0.05)
    P = np.load(f"{r.pool}/draws.npz")
    ntr = len(P["tm"]) - 256
    ppv = torch.as_tensor(P["tpv"], device=dev)
    Xr, Xf = render(P["tm"], ppv), render(P["fm"], ppv)
    reals, held = Xr[:ntr], Xr[ntr:]
    buf = Xf[:ntr][-r.crit_buf:].clone()
    cg = torch.Generator().manual_seed(0)

    def score(x, f=cnet):
        f.eval()
        with torch.no_grad(), torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            return torch.cat([fwd(x[j:j + 128], f).float() for j in range(0, len(x), 128)])

    def crit_step(xf):
        cnet.train()
        xr = reals[torch.randint(len(reals), (len(xf),), generator=cg)]
        x, y = torch.cat([xf, xr]), torch.cat([torch.ones(len(xf)), torch.zeros(len(xr))]).to(dev)
        x = torch.rot90(x, int(torch.randint(4, (1,), generator=cg)), (2, 3))
        x = x.flip(3) if torch.rand(1, generator=cg) < 0.5 else x
        with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            loss = F_.binary_cross_entropy_with_logits(fwd(x).float(), y)
        copt.zero_grad(), loss.backward(), copt.step()

    def held_auc(sf):
        return float(roc_auc_score(np.r_[np.ones(len(sf)), np.zeros(len(held))],
                                   np.r_[sf.cpu().numpy(), score(held).cpu().numpy()]))

    cpath = f"{out}/critic.pt"
    if os.path.exists(cpath):
        ck = torch.load(cpath, map_location=dev)
        cnet.load_state_dict(ck["net"]), copt.load_state_dict(ck["opt"])
        print(f"critic resumed from {cpath} (update {ck['step']})", flush=True)
    else:
        best, bsd = -1.0, None
        for s in range(1, r.crit_init + 1):
            crit_step(Xf[:ntr][torch.randint(ntr, (16,), generator=cg)])
            if s % 250 == 0 or s == r.crit_init:
                auc = held_auc(score(Xf[ntr:]))
                print(f"critic step {s}: held AUC {auc:.3f}", flush=True)
                if auc > best:
                    best, bsd = auc, {k: v.clone() for k, v in cnet.state_dict().items()}
        cnet.load_state_dict(bsd)
        torch.save({"net": cnet.state_dict(), "opt": copt.state_dict(), "step": 0}, cpath)
        print(f"critic: best held AUC {best:.3f} on the pool's {len(held)} held windows", flush=True)
    # the step-0 critic, frozen: its logit on each update's draws is a fixed yardstick beside the refitted one, so a
    # reward the live critic gives that the frozen one does not shows up (todo/214, why long runs lose)
    c0path = f"{out}/critic0.pt"
    if not os.path.exists(c0path):
        torch.save({"net": cnet.state_dict()}, c0path)
    import copy
    crit0 = copy.deepcopy(cnet).requires_grad_(False)
    crit0.load_state_dict(torch.load(c0path, map_location=dev)["net"])

    dpath = f"{out}/drift.json"
    drift = json.load(open(dpath)) if os.path.exists(dpath) else []
    T = da.steps

    def step(i):
        nonlocal buf
        t0 = time.time()
        rng = np.random.default_rng(1000003 * i + 7)
        m, pv, pl = data.batch(rng.choice(data.pool, r.groups), rng)
        m, pv, pl = (x.repeat_interleave(r.size, 0) for x in (m, pv, pl))
        ins, v = m != N.OUTT, N.valid(m, 4)
        rec = {"steps": {int(rng.integers(j * T // r.k, (j + 1) * T // r.k)) for j in range(r.k)}, "out": []}
        seed = 1_000_003 * i + 11
        lk = D.draw_a(net, m, pl, da, seed=seed, rec=rec)
        tk = D.draw_b(B, pv, ins, N.colstats(m), pl, lk, db, seed=seed)
        xf = render(tk, pv)
        with torch.no_grad():
            logit, logit0 = score(xf), score(xf, crit0)
            real = N.alinks(m, 4)
            g = torch.Generator(dev).manual_seed(seed)
            nd, nr = (N.regions(x.float(), ins, g)["isreg"].view(len(m), N.GG).sum(1).float() for x in (lk, real))
            sd, sr = window_share(lk, v), window_share(real, v)
            rew = -logit - r.w_share * (sd - sr).abs() - r.w_reg * ((nd + 1) / (nr + 1)).log().abs()
            adv = advantages(rew, r.size)
        auc = held_auc(logit)
        nv = v.flatten(1).sum(1).float()
        n = sum(int(e["sel"].sum()) for e in rec["out"])
        cnt = N.ncol(m) if net.arch.cnt else None
        opt.zero_grad(set_to_none=True)
        pg = kl = 0.0
        for e in rec["out"]:
            lp, kls, _ = commit_terms(net, ref, e, m, pl, cnt)
            a = -(adv * lp * (T / r.k) / nv).mean()
            b = r.kl * kls / max(n, 1)
            (a + b).backward()
            pg, kl = pg + float(a), kl + float(kls) / max(n, 1)
        torch.nn.utils.clip_grad_norm_(net.parameters(), r.clip)
        opt.step()
        ema.update_parameters(net)
        # the critic keeps learning: half of each batch from this update's draws, the FIFO takes them
        for _ in range(r.crit_steps):
            h = xf[torch.randint(len(xf), (8,), generator=cg)]
            crit_step(torch.cat([h, buf[torch.randint(len(buf), (8,), generator=cg)]]))
        buf = torch.cat([buf, xf])[-r.crit_buf:]
        if i % 10 == 0:
            torch.save({"net": cnet.state_dict(), "opt": copt.state_dict(), "step": i}, cpath + ".tmp")
            os.replace(cpath + ".tmp", cpath)
        drift.append(float((sd - sr).mean()))
        json.dump(drift, open(dpath, "w"))
        # 30 against 30: one update's drift has sd ~0.015 (64 draws), so 10 against 10 tripped on noise (grpo1, 0.0115)
        moved = len(drift) >= 60 and abs(np.mean(drift[-30:]) - np.mean(drift[:30])) > r.band
        mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else 0
        if args.snap_every and i % args.snap_every == 0:
            os.makedirs(f"{out}/snaps", exist_ok=True)
            torch.save({"ema": ema.state_dict(), "step": i}, f"{out}/snaps/u{i}.pt")
        print(f"grpo {i}: reward {float(rew.mean()):+.3f} critic {float(logit.mean()):+.3f} "
              f"critic0 {float(logit0.mean()):+.3f} fresh AUC {auc:.3f} "
              f"share drift {drift[-1]:+.4f} regions {float(nd.mean()):.0f}/{float(nr.mean()):.0f} pg {pg:+.4f} "
              f"kl {kl:.2e} ({time.time() - t0:.0f} s, {mem:.1f} GiB)", flush=True)
        if moved:
            print(f"share drift moved {np.mean(drift[-30:]) - np.mean(drift[:30]):+.4f} past {r.band}: stopping", flush=True)
            open(f"{out}/stop", "w").close()
        return torch.tensor(pg + r.kl * kl)

    def evaluate(i, t):
        # the deploy draw the updates train on (revise 0.3; grpo1-3 read revise 0 here), on several seeds, guarded
        # against the run's step-0 read (eval.guarded): best.pt follows the mean DINO while the other critics hold
        ref = E.ref_metrics(out)
        e = E.guarded(ema.module.eval(), B, bench, J, E.Spec(a=da), f"{out}/evals/{i}",
                      [int(x) for x in args.eval_seeds.split(",")], ref)
        print(f"eval step {i} ({t / 60:.0f} train-min): " + E.line(e.metrics), flush=True)
        s0 = (ref or e.metrics)["link_share"]  # the run's own step-0 read is the centre
        if abs(e.metrics["link_share"] - s0) > r.band:
            print(f"link share {e.metrics['link_share']:.4f} left step 0's {s0:.4f} +- {r.band}: stopping", flush=True)
            open(f"{out}/stop", "w").close()
        return e

    harness.run(out, args.hours * 3600, config.as_dict(r), net, ema, opt, step=step, evaluate=evaluate)


if __name__ == "__main__":
    main()
