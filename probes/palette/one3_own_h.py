"""Is the model less sure of its own partial images than of real ones? (owner 2026-12-17)

Exposure bias: training only ever shows the pixel model real pixels as context, while the sampler shows it its own.
If its own partial images lie off what it learned, it is less sure of each next pixel there than on a real image at
the same share, and the draw's summed entropy is higher. Part 43 first read this gap off the entropy budget's pass
count, which a biased average made seven times too large on one side; this probe measures it directly.

On the bench's first rows with the real plan and palette given (the ladder's L5), one random order and one fixed
schedule (steps, ps, as one3.Draw) per row, three pixel paths:

- real: teacher-forced. Each step commits the real image's next pixels. Gains the committed pixels' entropy at T 1
  and their CE (the real value's -log p): CE against entropy is the model's calibration on real contexts.
- own: the model's draw, sampled at the eval's temperature (sliding to tend), its entropy read at T 1.
- rescore: the own draw's finished image teacher-forced in a fresh order, as real is: how likely the model finds what
  it drew (a flat, over-smooth image scores a low CE). CE over H above real's marks pixels the finished image rejects.

--remask R draws own with one3.Draw's remask (part 43): does the rescore's CE over H return to real's?

Each path reports nats an image, split by tenth of the order, so the split says where a gap opens. own minus real
is paired by row, with a 95% bootstrap interval over rows. A null is bounded by that interval.

    python probes/palette/one3_own_h.py CKPT [--first 16] [--steps 32] [--ps 2] [--tend 0.6] [--out F.json]
    python probes/palette/one3_own_h.py --report F.json   # the report again from a saved run
    python probes/palette/one3_own_h.py --vs BASE.json F.json   # F minus BASE, per row, on the same rows
CPU: about 15 s a forward of 8 rows (cfg 2), three paths of steps forwards a batch.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
from one3_eb_dep import probs  # noqa: E402

from pad.gen import config  # noqa: E402
from pad.gen import one3 as O  # noqa: E402


def path(net, ctx, ins, rank, nx, a, g, real):
    """one pixel draw on the fixed schedule -> (x, H, CE): H and CE (b, 10) nats by tenth of the order; REAL the
    image whose pixels each step commits (teacher-forced), None for the model's own samples"""
    pal = ctx[0]
    x = torch.where(ins, O.MASK, O.PAD)
    tenth = (rank.float() / nx[:, None, None] * 10).long().clamp(max=9)
    H, CE = torch.zeros(len(x), 10), torch.zeros(len(x), 10)
    for k in range(a.steps):
        rm = torch.zeros_like(ins)
        if real is None and a.remask:  # one3.Draw's remask: hidden again at random, redrawn below in this step
            rm = (torch.rand(ins.shape, generator=g) < a.remask / a.steps) & ins & (x != O.MASK)
            x = x.masked_fill(rm, O.MASK)
        p = probs(net, x, pal, *ctx[1:], a.cfg)
        h = -(p * p.clamp_min(1e-12).log()).sum(-1)
        new = ins & (x == O.MASK) & (rank < torch.ceil(nx * ((k + 1) / a.steps) ** a.ps).long()[:, None, None])
        if real is None:  # the eval's sampler: the temperature slides from 1 to tend over the steps, as Draw's tend
            temp = 1 + (a.tend - 1) * k / max(a.steps - 1, 1) if a.tend else 1.0
            pt = p.clamp_min(1e-12) ** (1 / temp)
            xs = torch.multinomial((pt / pt.sum(-1, keepdim=True)).flatten(0, 2), 1, generator=g).view(ins.shape)
            v = torch.where(xs == O.K, O.CLEAR, xs)
        else:
            v = real
        ce = -p.gather(-1, v.clamp(max=O.K)[..., None])[..., 0].clamp_min(1e-12).log()
        for j in range(10):  # a pixel's first commit: a redraw would count its entropy twice
            w = (new & ~rm & (tenth == j)).float()
            H[:, j] += (h * w).sum((1, 2))
            CE[:, j] += (ce * w).sum((1, 2))
        x = torch.where(new, v, x)
    return x, H, CE


def boot(d, n=2000, seed=0):
    """(lo, hi) 95% bootstrap interval on the mean of d over rows"""
    r = np.random.default_rng(seed)
    m = d[r.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_pyr13.toml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--first", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--ps", type=float, default=2.0)
    ap.add_argument("--tend", type=float, default=0.6)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--remask", type=float, default=0.0, help="the own draw remasks as one3.Draw's remask")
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
    print(f"{a.ckpt}: step {ck['step']}, {ck['t'] / 60:.1f} train-min; cfg {a.cfg}, {a.steps} steps ps {a.ps}, "
          f"own sampled to T {a.tend or 1}, remask {a.remask}", flush=True)
    del ck
    rows = O.bench(D, 256)[:a.first]
    g = torch.Generator().manual_seed(0)
    out = {k: [] for k in ("real_h", "real_ce", "own_h", "re_h", "re_ce", "pixels")}
    for i in range(0, len(rows), a.batch):
        sl = rows[i:i + a.batch]
        m, pal, _, taste, geo, plan = D.batch(sl, np.random.default_rng(0), flip=False)
        sig = D.caption(sl, np.random.default_rng(0))
        size = torch.from_numpy(D.ix[sl][:, 2:4])
        yy, xx = torch.meshgrid(torch.arange(O.C), torch.arange(O.C), indexing="ij")
        ins = (yy[None] < size[:, :1, None]) & (xx[None] < size[:, 1:, None])
        nx = ins.flatten(1).sum(1)

        def order():
            return torch.rand(ins.shape, generator=g).masked_fill(~ins, 2).flatten(1).argsort(1).argsort(1).view(
                ins.shape)

        rank, ctx = order(), (pal, sig, taste, geo, plan)
        with torch.no_grad():
            _, hr, cr = path(net, ctx, ins, rank, nx, a, g, m)
            xo, ho, _ = path(net, ctx, ins, rank, nx, a, g, None)
            _, he, ce = path(net, ctx, ins, order(), nx, a, g, xo)
        for k, v in zip(out, (hr, cr, ho, he, ce)):
            out[k] += v.tolist()
        out["pixels"] += nx.tolist()
        print(f"rows {i + len(sl)}: nats an image real H {hr.sum(1).mean():.0f} CE {cr.sum(1).mean():.0f}  "
              f"own H {ho.sum(1).mean():.0f}  rescored H {he.sum(1).mean():.0f} CE {ce.sum(1).mean():.0f}",
              flush=True)
    report(out)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"ckpt": a.ckpt, "args": vars(a), **{k: v for k, v in out.items()}}, f)


def report(out):
    """print the paths' totals and tenths, the own-real gap, its growth over the order and each path's calibration"""
    A = {k: np.array(v) for k, v in out.items() if k in ("real_h", "real_ce", "own_h", "re_h", "re_ce", "pixels")}
    print(f"\n{len(A['pixels'])} rows, {A['pixels'].mean():.0f} pixels an image. Nats an image, mean [95% CI over "
          f"rows]:")
    for k in ("real_h", "real_ce", "own_h", "re_h", "re_ce"):
        t = A[k].sum(1)
        print(f"  {k:8s} {t.mean():7.0f} [{boot(t)[0]:.0f}, {boot(t)[1]:.0f}]   by tenth of the order: " +
              " ".join(f"{v:.0f}" for v in A[k].mean(0)))
    d = A["own_h"].sum(1) - A["real_h"].sum(1)
    q = A["own_h"].sum(1) / A["real_h"].sum(1)
    print(f"  own minus real H {d.mean():+.0f} [{boot(d)[0]:+.0f}, {boot(d)[1]:+.0f}]; own over real, per row: median "
          f"{np.median(q):.2f}, mean {q.mean():.2f} [{boot(q)[0]:.2f}, {boot(q)[1]:.2f}]")
    # pooled tenths are set by the busy rows, whose entropy is large and ratio small: growth is read per row
    lr = np.log(A["own_h"] / A["real_h"])
    print("  own over real by tenth, geometric mean over rows: " + " ".join(f"{v:.2f}" for v in np.exp(lr.mean(0))))
    for name, d in (("last fifth over first", lr[:, 8:].mean(1) - lr[:, :2].mean(1)),
                    ("last fifth over tenths 3-5", lr[:, 8:].mean(1) - lr[:, 2:5].mean(1))):
        print(f"  log ratio, {name}: {d.mean():+.2f} [{boot(d)[0]:+.2f}, {boot(d)[1]:+.2f}]")
    for name, c, h in (("real", "real_ce", "real_h"), ("rescore", "re_ce", "re_h")):  # 1 when calibrated at T 1
        r = A[c].sum(1) / A[h].sum(1)
        print(f"  {name} CE over H {r.mean():.2f} [{boot(r)[0]:.2f}, {boot(r)[1]:.2f}]")
    r = A["re_h"].sum(1) / A["own_h"].sum(1)
    print(f"  rescore H over own H {r.mean():.2f} [{boot(r)[0]:.2f}, {boot(r)[1]:.2f}]")


def vs(base, out):
    """F minus BASE, paired by row: each run draws its own orders, so only per-row ratios compare, not tenths"""
    A, B = ({k: np.array(v).sum(1) for k, v in o.items() if k in ("real_h", "own_h", "re_h", "re_ce")}
            for o in (base, out))
    print(f"{len(A['re_h'])} rows, {out['args'].get('remask', 0)} remask minus {base['args'].get('remask', 0)}, "
          "per-row log ratio, mean [95% CI]:")
    for name, c, h in (("rescore CE over H", "re_ce", "re_h"), ("rescore CE over real H", "re_ce", "real_h"),
                       ("rescore H over real H", "re_h", "real_h"), ("rescore H over own H", "re_h", "own_h"),
                       ("own H over real H", "own_h", "real_h")):
        d = np.log(B[c] / B[h]) - np.log(A[c] / A[h])
        print(f"  {name:24s} {np.exp(np.log(A[c] / A[h]).mean()):.3f} -> {np.exp(np.log(B[c] / B[h]).mean()):.3f}"
              f"  {d.mean():+.3f} [{boot(d)[0]:+.3f}, {boot(d)[1]:+.3f}]")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--report"]:
        with open(sys.argv[2]) as f:
            report(json.load(f))
    elif sys.argv[1:2] == ["--vs"]:
        with open(sys.argv[2]) as f, open(sys.argv[3]) as g:
            vs(json.load(f), json.load(g))
    else:
        main()
