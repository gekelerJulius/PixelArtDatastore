"""How much do the pixels one step commits together depend on each other? (owner 2026-12-17)

A pixel step samples every pixel it commits from its own marginal. The error that adds is the committed set's total
correlation given the context, which the entropy budget (one3.Draw.eb) bounds by the set's summed entropy. This
probe measures how much of that bound is real dependence, and where it sits, to say whether a learned dependence
head (commit the pixels that depend least on each other) could add anything over the budget.

On the bench's first rows with the real plan and palette given (the ladder's L5), at a grid of committed shares c,
the context is the real image's first c of a random order (teacher-forced: the context a head would be trained on).
Per commit rule the step's set S is chosen, its values sampled from the model's marginals, and S split at random into
halves A and B. A is revealed and the model run again; each pixel i of B gains KL(p(i | ctx, A) || p(i | ctx)),
one sample's estimate of I(x_i; x_A | ctx). Summed over B, that is the cross-half dependence a parallel step
ignores, in nats, beside B's summed entropy (the budget's bound on it).

The rules: eb<g> (the budget's set at g nats, random order, as Draw.eb), the fixed schedules s<steps>p<ps> (their
step at share c), and eb<g>sp, the budget's count with no two pixels of S adjacent (8-neighbourhood): the plainest
dependence-aware pick, no training. Each read is split by how close i is to A (an A pixel adjacent, within 2, or
further), since a head can only beat a spread rule on dependence that is not local.

eb<g>w<share> is the budget with Draw.ebw's warm-up: half at c 0, full by that share.

Per rule: the realised dependence per committed pixel along c, the draw's total (nats an image, integrated over c),
its pixel passes, and the realised share of the bound.

    python probes/palette/one3_eb_dep.py CKPT [--first 32] [--batch 8] [--set k=v] [--out F.json]
CPU: about 15 s a forward of 8 rows; the default grid is about 4 forwards a rule and share.
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from pad.gen import config  # noqa: E402
from pad.gen import one3 as O  # noqa: E402

GRID = (0.0, 0.002, 0.01, 0.03, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95)


def probs(net, x, pal, sig, taste, geo, plan, cfg):
    """-> (b, C, C, K + 1) the pixel step's distribution at T 1, as one3.draw forms it (carry 0)"""
    lg, _, _ = net(x, pal, sig, taste, geo, plan, None)
    if cfg != 1:
        lu, _, _ = net(x, pal, sig * 0, taste, geo, plan, None)
        lg = lu + cfg * (lg - lu)
    ok = torch.cat([~(pal == O.NONE).any(-1).cummax(1).values, O.allowed(pal)[:, O.K:]], 1)
    return lg.float().masked_fill(~ok[:, None, None], -1e4).softmax(-1)


def pick(rule, h, rank, mc, nx, ins):
    """-> (b, C, C) bool, the step's set at MC committed: H the pixels' entropies (b, C, C), RANK the random order"""
    b = len(h)
    if rule.startswith("eb"):  # eb<g>[w<share>][sp]: w the warm-up, the budget half at c 0 and full by that share
        g_, w_, sp = re.fullmatch(r"eb([\d.]+)(?:w([\d.]+))?(sp)?", rule).groups()
        g = float(g_) * (0.5 + 0.5 * (mc.float() / nx / float(w_)).clamp(max=1))[:, None] if w_ else float(g_)
        hs = torch.zeros(b, rank[0].numel()).scatter_(1, rank.flatten(1), h.flatten(1))  # entropy in rank order
        r = torch.arange(hs.shape[1])[None]
        hs = hs.masked_fill(r < mc[:, None], 0)
        n = ((hs.cumsum(1) <= g) & (r >= mc[:, None]) & (r < nx[:, None])).sum(1).clamp(min=1)
        if not sp:
            return (rank >= mc[:, None, None]) & (rank < (mc + n)[:, None, None])
        out = torch.zeros_like(ins)  # the same count, walking the order, skipping a pixel next to one taken
        for j in range(b):
            todo = n[j].item()
            for p in torch.argsort(rank[j].flatten())[mc[j]:nx[j]].tolist():
                y, x_ = divmod(p, O.C)
                if not out[j, max(y - 1, 0):y + 2, max(x_ - 1, 0):x_ + 2].any():
                    out[j, y, x_] = True
                    todo -= 1
                    if not todo:
                        break
        return out
    steps, ps = re.fullmatch(r"s(\d+)p([\d.]+)", rule).groups()  # s<steps>p<ps>: the fixed schedule
    steps, ps = int(steps), float(ps)
    k = torch.floor((mc / nx) ** (1 / ps) * steps)  # the step whose start is at share c
    end = torch.minimum(nx, torch.ceil(nx * ((k + 1) / steps) ** ps).long()).clamp(min=mc + 1)
    return (rank >= mc[:, None, None]) & (rank < end[:, None, None])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_pyr13.toml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--first", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--rules", default="eb8,eb2,eb8sp,s32p2,s128p4")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    r = config.load(a.recipe, O.Train, a.set)
    D = O.Data(r.data, "cpu", r.rej, plan=True, pyr=r.arch.pyr, pk=r.arch.pk, text=r.text, pw=tuple(r.pw))
    ema = torch.optim.swa_utils.AveragedModel(O.Net(r.arch))
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ema.load_state_dict(ck["ema"])
    net = ema.module.eval()
    print(f"{a.ckpt}: step {ck['step']}, {ck['t'] / 60:.1f} train-min; cfg {a.cfg}, T 1", flush=True)
    del ck
    rows = O.bench(D, 256)[:a.first]
    rules = a.rules.split(",")
    # |S|, |B|, dep, bound, dep at d1, d2, far, rows; then summed over rows, each in nats or passes an image: the
    # passes a step's size gives (N / |S|), the step's dependence (N x dep per pixel of B), the hidden entropy (N x
    # its mean). Per row, because a budget's step size varies by row: pooling sizes first undercounted its passes
    acc = {u: {c: np.zeros(11) for c in GRID} for u in rules}
    g = torch.Generator().manual_seed(0)
    for i in range(0, len(rows), a.batch):
        sl = rows[i:i + a.batch]
        m, pal, _, taste, geo, plan = D.batch(sl, np.random.default_rng(0), flip=False)
        sig = D.caption(sl, np.random.default_rng(0))
        size = torch.from_numpy(D.ix[sl][:, 2:4])
        b = len(sl)
        yy, xx = torch.meshgrid(torch.arange(O.C), torch.arange(O.C), indexing="ij")
        ins = (yy[None] < size[:, :1, None]) & (xx[None] < size[:, 1:, None])
        rank = torch.rand(ins.shape, generator=g).masked_fill(~ins, 2).flatten(1).argsort(1).argsort(1).view(ins.shape)
        nx = ins.flatten(1).sum(1)
        with torch.no_grad():
            for c in GRID:
                mc = (nx * c).long()
                x = torch.where(ins, torch.where(rank < mc[:, None, None], m, O.MASK), O.PAD)
                p = probs(net, x, pal, sig, taste, geo, plan, a.cfg)
                h = -(p * p.clamp_min(1e-12).log()).sum(-1)
                for u in rules:
                    s = pick(u, h, rank, mc, nx, ins) & ins & (x == O.MASK)
                    xs = torch.multinomial(p.flatten(0, 2), 1, generator=g).view(ins.shape)
                    half = torch.rand(ins.shape, generator=g) < 0.5
                    A, B = s & half, s & ~half
                    p2 = probs(net, torch.where(A, xs, x), pal, sig, taste, geo, plan, a.cfg)
                    kl = (p2 * (p2.clamp_min(1e-12).log() - p.clamp_min(1e-12).log())).sum(-1) * B
                    d1 = F.max_pool2d(A[:, None].float(), 3, 1, 1)[:, 0] > 0
                    d2 = F.max_pool2d(A[:, None].float(), 5, 1, 2)[:, 0] > 0
                    hid = ins & (x == O.MASK)
                    nb_ = B.flatten(1).sum(1).clamp(min=1)
                    acc[u][c] += [s.sum().item(), B.sum().item(), kl.sum().item(), (h * B).sum().item(),
                                  (kl * d1).sum().item(), (kl * (d2 & ~d1)).sum().item(), (kl * ~d2).sum().item(), b,
                                  (nx / s.flatten(1).sum(1).clamp(min=1)).sum().item(),
                                  (nx * kl.flatten(1).sum(1) / nb_).sum().item(),
                                  (nx * (h * hid).flatten(1).sum(1) / hid.flatten(1).sum(1).clamp(min=1)).sum().item()]
                q = {u: acc[u][c] for u in rules}
                print(f"rows {i + b}: c {c}: " + "  ".join(
                    f"{u} {v[2] / max(v[1], 1):.4f}/{v[3] / max(v[1], 1):.3f}" for u, v in q.items()), flush=True)
    nxm = float(np.mean([int(v) for v in (D.ix[rows][:, 2] * D.ix[rows][:, 3])]))
    out = {"ckpt": a.ckpt, "rows": len(rows), "cfg": a.cfg, "grid": GRID, "pixels": nxm, "rules": {}}
    print(f"\n{len(rows)} rows, {nxm:.0f} pixels an image. Per committed pixel of B: dependence / its entropy bound, "
          "nats; then over the draw", flush=True)
    for u in rules:
        A_ = np.array([acc[u][c] for c in GRID])
        nb = np.maximum(A_[:, 1], 1)
        dep, bound = A_[:, 2] / nb, A_[:, 3] / nb
        size = A_[:, 0] / np.maximum(A_[:, 7], 1)  # pixels a step
        cs = np.array(GRID)
        nr = np.maximum(A_[:, 7], 1)
        total = np.trapezoid(A_[:, 9] / nr, cs)  # nats an image: a committed pixel's dependence on half its step
        passes = np.trapezoid(A_[:, 8] / nr, cs)
        hsum = np.trapezoid(A_[:, 10] / nr, cs)  # the image's summed entropy along a teacher-forced draw
        far = A_[:, 4:7].sum(0) / max(A_[:, 2].sum(), 1e-9)
        out["rules"][u] = {"dep": dep.tolist(), "bound": bound.tolist(), "step": size.tolist(), "total": total,
                           "passes": passes, "hsum": hsum, "share_d1_d2_far": far.tolist(),
                           "realised": float(A_[:, 2].sum() / max(A_[:, 3].sum(), 1e-9))}
        print(f"{u:8s} total {total:7.1f} nats  passes ~{passes:5.0f}  summed entropy {hsum:5.0f}  realised {out['rules'][u]['realised']:.3f} of "
              f"the bound  adjacent / within 2 / further {far[0]:.2f} / {far[1]:.2f} / {far[2]:.2f}")
        print("         dep  " + " ".join(f"{v:.4f}" for v in dep))
        print("         step " + " ".join(f"{v:.0f}" for v in size))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
