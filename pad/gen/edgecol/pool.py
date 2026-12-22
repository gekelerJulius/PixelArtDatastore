"""DDO's pool (train.py's `ddo`, part 27): the deploy chain's draws on random training windows, each with the window's
real palette and plan, so a fake is scored under the condition it was drawn from. One pool serves an A run and a B
run: A is read on the links of the finished draw, B on its colours.

With --k K it is the refit's pool (train.refit, owner 2026-11-26): A redraws each window K times with --keep of its real
links given, and the draft nearest the real layout by Rand error is kept (fm), the farthest too (wm, for a pairwise
loss). bok1: best-of-8 at keep 0.5 moved DINO 5.00 to 4.29 at 512 steps, and 64-step drafts read as 512's.
With --critic (probes/palette/critic_rank.py's RGB critic) B colours every draft and the pick is by the sum of the Rand
and critic ranks: crank1 read it better than Rand alone on every judge at 512 steps (DINO 4.16 against 4.30).

With --links it is B's drawn-links pool (train.bdrawn): A's links only, no B, on real windows stored beside them,
each batch of 64 at keep 0, 0.25, 0.5 or 0.75 in turn, so B sees whole draws and partial redraws.

    python -m pad.gen.edgecol.pool OUT.npz [--n 2048] [--a A.pt] [--b B.pt] [--steps 512] [--seed 1] [--k 8 --keep 0.5]"""
import argparse

import numpy as np


def rand_err(ld, lr, ins):
    """(b, G, G) component labels of a draft and of the real window, ins (b, G, G) -> (b,) the share of inside pixel
    pairs the two disagree on (1 - Rand index, as sklearn's rand_score)"""
    import torch
    b, n = len(ld), ld[0].numel()
    w = torch.arange(b, device=ld.device)[:, None, None].expand_as(ld)[ins]

    def pairs(key):  # same-component pairs per window
        u, c = torch.unique(key, return_counts=True)
        return torch.zeros(b, device=ld.device, dtype=torch.float64).index_add_(0, u // (n * n), (c * (c - 1) / 2).double())
    a, r = ld[ins].long(), lr[ins].long()
    tot = ins.flatten(1).sum(1).double()
    return ((pairs(w * n * n + a) + pairs(w * n * n + r) - 2 * pairs(w * n * n + a * n + r)) / (tot * (tot - 1) / 2).clamp(min=1)).float()


def critic(path, dev):
    """an RGB critic (critic_rank.py's ConvNeXt-T) -> f(tokens (b, G, G), pv (b, 64, 3)) -> (b,), high = drafty"""
    import timm
    import torch
    from pad.gen.colour import from_oklab
    from pad.gen.edgecol import nets as N
    net = timm.create_model("convnext_tiny", pretrained=False, num_classes=1).to(dev).eval()
    net.load_state_dict(torch.load(path, map_location=dev))
    c = net.pretrained_cfg
    mean, std = (torch.tensor(v, device=dev)[:, None, None] for v in (c["mean"], c["std"]))

    def f(tk, pv):  # as critic_rank.render: the window's own Oklab palette, 0 outside, 2x NEAREST
        lab = pv[torch.arange(len(tk), device=dev)[:, None, None], tk.clamp(max=N.OUTT - 1)]
        rgb = (((from_oklab(lab) + 1) / 2).clamp(0, 1) * 255).round()
        x = torch.where((tk != N.OUTT)[..., None], rgb, 0).permute(0, 3, 1, 2)
        with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            return net((x.repeat_interleave(2, 2).repeat_interleave(2, 3) / 255 - mean) / std)[:, 0].float()
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--a", default="scratchpad/hold1/best.pt")
    ap.add_argument("--b", default="scratchpad/ddo_b2/best.pt")  # the deploy B since 2026-11-25
    ap.add_argument("--steps", type=int, default=512, help="A's draw steps; the deploy's 512, fewer only to smoke-test")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--k", type=int, default=1, help="drafts a window: > 1 keeps the one nearest the real by Rand error")
    ap.add_argument("--keep", type=float, default=0.0, help="the share of the real links given (ADraw.keep, keep_pass)")
    ap.add_argument("--critic", default="", help="an RGB critic's state dict: rank drafts by Rand + critic (needs --k)")
    ap.add_argument("--links", action="store_true", help="B's drawn-links pool: real windows + A's links")
    args = ap.parse_args()
    import torch
    from pad.gen import config
    from pad.gen.edgecol import draw as D, nets as N, train as TR
    from pad.gen.edgecol.data import Data
    from pad.gen.edgecol.eval import load_net
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    r = config.load("pad/gen/recipes/edgecol_a.toml", TR.Train)
    A, B = load_net(args.a, dev)[0], load_net(args.b, dev)[0]
    da, db = D.ADraw(revise=0.3, steps=args.steps, keep=args.keep, keep_pass=args.keep > 0), D.BDraw()  # as eval.Spec's
    data = Data(r.data, r.plan_k, dev)
    crit = critic(args.critic, dev) if args.critic else None
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(data.pool, args.n, replace=False)
    if args.links:
        links_pool(args, A, data, idx, rng)
        return
    out = {"fm": [], "pv": [], "pl": []} | ({"wm": [], "err": [], "err_mean": []} if args.k > 1 else {})
    with torch.no_grad():
        for i in range(0, args.n, 64):
            m, pv, pl = data.batch(idx[i:i + 64], rng)
            ins, sd = m != N.OUTT, args.seed * 1_000_003 + i
            lr = N.labels(N.alinks(m, 4) > 0, ins)
            dr = [D.draw_a(A, m, pl, da, seed=sd + 7919 * j) for j in range(args.k)]
            at = torch.arange(len(m), device=m.device)
            colour = lambda lk: D.draw_b(B, pv, ins, N.colstats(m), pl, lk, db, seed=sd)  # noqa: E731
            if args.k > 1:
                e = torch.stack([rand_err(N.labels(lk > 0.5, ins), lr, ins) for lk in dr])
                if crit:
                    fms = torch.stack([colour(lk) for lk in dr])
                    rk = lambda x: x.argsort(0).argsort(0)  # noqa: E731
                    both = rk(e) + rk(torch.stack([crit(f, pv) for f in fms]))
                    fm, wm = fms[both.argmin(0), at], fms[both.argmax(0), at]
                    ek = e[both.argmin(0), at]
                else:
                    fm, wm = (colour(torch.stack(dr)[j, at]) for j in (e.argmin(0), e.argmax(0)))
                    ek = e.min(0).values
            else:
                fm = colour(dr[0])
            got = {"fm": fm, "pv": pv, "pl": pl}
            if args.k > 1:
                got |= {"wm": wm, "err": ek, "err_mean": e.mean(0)}
            for k in out:
                out[k].append(got[k].cpu().numpy())
            print(f"pool: {i + len(m)} of {args.n}", flush=True)
    np.savez(args.out, **{k: np.concatenate(v) for k, v in out.items()}, rows=idx)



def links_pool(args, A, data, idx, rng):
    import torch
    from pad.gen.edgecol import draw as D
    out = {"m": [], "lk": [], "pv": [], "pl": [], "keep": []}
    with torch.no_grad():
        for i in range(0, args.n, 64):
            m, pv, pl = data.batch(idx[i:i + 64], rng)
            keep = (0.0, 0.25, 0.5, 0.75)[(i // 64) % 4]
            da = D.ADraw(revise=0.3, steps=args.steps, keep=keep, keep_pass=keep > 0)
            lk = D.draw_a(A, m, pl, da, seed=args.seed * 1_000_003 + i)[..., :4] > 0.5
            got = {"m": m, "lk": lk.to(torch.uint8), "pv": pv, "pl": pl, "keep": torch.full((len(m),), keep)}
            for k in out:
                out[k].append(got[k].cpu().numpy())
            print(f"pool: {i + len(m)} of {args.n}", flush=True)
    np.savez(args.out, **{k: np.concatenate(v) for k, v in out.items()}, rows=idx)


if __name__ == "__main__":
    main()
