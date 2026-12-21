"""Is a one3 run's plateau step noise or the model? Held CE has sat flat for ~3,000 train-min (one3_pyr13's tail, then
the words runs 2-5), and run4's 90-min decay to 0 moved none of it (todo 222). A decay helps a run whose steps are
noise-limited, so that null points at the model, the objective or the data; this probe reads the noise directly.

The gradient noise scale (McCandlish et al. 2018, arXiv 1812.06162): B_simple = tr(Sigma) / |G|^2, the per-row
gradient variance over the squared true gradient. A batch well below B_simple wastes steps on noise, and a larger
batch or a lower LR still buys loss; a batch well above it is in the deterministic regime, where more steps of the
same model buy little. The trainer's micro-batches are drawn as training draws them (one3.main's micro(): the pool's
mix, the taste tilt, the captioned share, the caption drop, hide()'s masks, self-conditioning), J of B rows each, and
each group's training term (pixel, palette with PAL_AREA, the plan's weighted levels) is backpropagated on its own:

    tr(Sigma) ~= B * mean_j |g_j - g_bar|^2 * J / (J - 1)      |G|^2 ~= |g_bar|^2 - tr(Sigma) / (J B)

per group and per parameter set (trunk blocks, plan heads, the rest). For the summed term, a jackknife over
micro-batches gives |G|^2 an interval, and so B_simple a lower bound where |G|^2 is not resolved. Also the step's
gradient norm at the run's batch against train.clip.

    env -u PYTHONPATH .venv/bin/python probes/palette/one3_noise_scale.py CKPT [--recipe R] [--micro 16] [--n 16] \
        [--weights net] [--set ...] --out OUT.json
"""
import argparse
import json
import sys
import time

import numpy as np
import torch

sys.path[:0] = ["."]
from pad.gen import config
from pad.gen import one3 as O

PARTS = ("pix", "pal", "plan")


def micro_batch(D, r, rng, n, rows=None):
    """one micro-batch's inputs as one3.main's micro() draws them (no contrastive negatives: run4's recipe). ROWS:
    given rows in place of the pool's draw (a sparse local copy of data v3 holds only one3.train_bench's rows)"""
    if rows is None:
        rows = D.draw(rng, n)
        if r.taste_tilt:
            rows = np.where(rng.random(n) < r.taste_tilt, D.tilted(rng, n), rows)
    m, pal, sig, taste, geo, plan = D.batch(rows, rng)
    sig = D.caption_words(rows, rng)
    keep = torch.from_numpy(rng.random(n) >= r.sig_drop)
    sig = sig * keep.view(-1, *[1] * (sig.dim() - 1))
    taste = torch.where(torch.from_numpy(rng.random(n) < r.taste_drop), float("nan"), taste)
    a = r.arch
    x, palx, planx, use = O.hide(m, pal, rng, r.rp, r.pe, plan, r.pp, a.pk, a.pyr, a.pyr_w, a.pal_w, r.phase_a,
                                 r.pal_joint, r.front, r.sparse, r.sparse_t, r.texp, r.tmix)
    drop = torch.from_numpy(rng.random(n) < r.plan_drop)[:, None, None]
    planx = [torch.where(drop & (q != k + 1), k + 2, qx) for q, qx, k in zip(plan, planx, [*a.pyr, a.pk])]
    sc = None
    if a.soft and rng.random() < r.self_cond:
        sc = "yes"
    return m, pal, sig, taste, geo, plan, x, palx, planx, use, sc


def terms(net, r, m, pal, sig, taste, geo, plan, x, palx, planx, use, sc):
    """-> the three training terms whose sum is one3.loss()'s total (no NEG)"""
    if sc is not None:
        with torch.no_grad():
            sc = O.soft(*net(x, palx, sig, taste, geo, planx), x, palx, planx, O.allowed(pal))
    out = net(x, palx, sig, taste, geo, planx, *(() if sc is None else (sc,)))
    gs, lvs, pa = O._ce(out, m, pal, x, palx, plan, planx, use, net.levels())
    pix = gs[0][0].mean()
    pl = gs[1][0].mean() + r.pal_area * (pa.mean() - gs[1][0].mean())
    ws = tuple(r.lvw) + (1.0,) * (len(lvs) - len(r.lvw))
    plan_t = sum(w * v.mean() for w, v in zip(ws, [v for v, _ in lvs])) / len(lvs)
    return pix, pl, plan_t


def scale(K, b):
    """K (J, J) the Gram matrix of J micro-batch gradients of B rows each -> (tr Sigma, |G|^2, B_simple)"""
    J = len(K)
    gb2 = float(K.sum()) / J ** 2
    tr = b * (float(np.trace(K)) / J - gb2) * J / (J - 1)
    g2 = gb2 - tr / (J * b)
    return tr, g2, tr / g2 if g2 > 0 else float("inf")


def gram(G, ix=None, chunk=1 << 22):
    """-> (J, J) float64 Gram matrix of G's rows (fp16, (J, P)) over the columns IX, in chunks"""
    cols = torch.arange(G.shape[1]) if ix is None else ix
    K = np.zeros((len(G), len(G)))
    for i in range(0, len(cols), chunk):
        g = G[:, cols[i:i + chunk]].double()
        K += (g @ g.T).numpy()
    return K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_words.toml")
    ap.add_argument("--weights", default="net", choices=("ema", "net"))
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--local", action="store_true", help="draw without replacement from the 256 training rows a sparse "
                    "local data v3 holds (_rows.npz's train: a uniform sample of the pool, so ~30%% captioned "
                    "against the run's 50%%) instead of the pool")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    r = config.load(a.recipe, O.Train, a.set)
    D = O.Data(r.data, "cpu", r.rej, plan=True, pyr=r.arch.pyr, pk=r.arch.pk, text=r.text, pw=tuple(r.pw),
               words=r.words)
    D.crops()
    D.words_pool()
    from pad.gen.words import Encoder
    D.enc = Encoder("cpu")
    if r.taste_tilt:
        D.hi = D.tilt(r.taste_cut)
    D.lean(r.cap_share)
    net = O.Net(r.arch)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net.load_state_dict({k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in ck[a.weights].items()
                         if k != "n_averaged"})
    step = ck.get("step")
    del ck
    net.train()
    names = [n for n, p in net.named_parameters() if p.requires_grad]
    ps = [p for n, p in net.named_parameters() if p.requires_grad]
    sizes = [p.numel() for p in ps]
    P = sum(sizes)
    sets = {"trunk": lambda n: n.startswith("blocks."), "plan_heads": lambda n: n.startswith(("phead", "pyrhead")),
            "rest": lambda n: not n.startswith(("blocks.", "phead", "pyrhead"))}
    idx = {}
    off = np.cumsum([0] + sizes)
    for k, f in sets.items():
        idx[k] = torch.from_numpy(np.concatenate([np.arange(off[i], off[i + 1]) for i, n in enumerate(names) if f(n)]))
    perm = np.random.default_rng(a.seed).permutation(np.load(f"{r.data}/_rows.npz")["train"]) if a.local else None
    assert perm is None or a.n * a.micro <= len(perm), "--local: at most 256 rows"
    # memory: the summed term's micro-batch gradients are kept (fp16) for the jackknife; each term alone keeps only
    # its running sum and its sum of squared norms per parameter set (the point estimate, no interval)
    G = torch.zeros(a.n, P, dtype=torch.float16)
    S = torch.zeros(len(PARTS), P)
    Q = np.zeros((len(PARTS), 1 + len(idx)))
    vals = []
    t0 = time.time()
    for j in range(a.n):
        rng = np.random.default_rng(1000003 * a.seed + 13 + 7919 * j)
        inp = micro_batch(D, r, rng, a.micro, None if perm is None else perm[j * a.micro:(j + 1) * a.micro])
        ts = terms(net, r, *inp)
        vals.append([float(t.detach()) for t in ts])
        tot = torch.zeros(P)
        for i, t in enumerate(ts):
            gr = torch.autograd.grad(t, ps, retain_graph=i < len(ts) - 1, allow_unused=True)
            g = torch.cat([(v if v is not None else torch.zeros_like(p)).flatten() for v, p in zip(gr, ps)])
            S[i] += g
            Q[i, 0] += float((g ** 2).sum())
            for c, ix in enumerate(idx.values()):
                Q[i, 1 + c] += float((g[ix] ** 2).sum())
            tot += g
            del gr, g
        G[j] = tot.half()
        print(f"micro {j + 1}/{a.n}: terms {np.round(vals[-1], 4).tolist()}  {time.time() - t0:.0f}s", flush=True)
    out = {"local": a.local, "ckpt": a.ckpt, "step": step, "weights": a.weights, "micro": a.micro, "n": a.n,
           "params": P, "terms_mean": dict(zip(PARTS, np.mean(vals, 0).tolist())), "scale": {}}
    beff = r.batch * max(1, r.accum)  # the run's step: |G|^2 + tr / B is the step gradient's expected squared norm

    def put(key, tr, g2, g2_se=None):
        """G2_SE (the jackknife's): |G|^2 can read <= 0 where the true gradient is below what J micro-batches resolve,
        and B_simple is then bounded below by tr / (|G|^2's upper 95% bound) only"""
        bs = tr / g2 if g2 > 0 else float("inf")
        up = None if g2_se is None else g2 + 1.96 * g2_se
        lo = None if up is None or up <= 0 else tr / up
        out["scale"][key] = {"tr_sigma": tr, "G2": g2, "G2_se": g2_se, "B_simple": bs, "B_simple_lo95": lo,
                             "step_grad_norm": float(np.sqrt(max(g2, 0) + tr / beff))}
        print(f"{key:20s} B_simple {bs:10.1f} (>= {lo})  |G|^2 {g2:.4f} (se {g2_se})  tr {tr:.1f}  "
              f"step |g| {out['scale'][key]['step_grad_norm']:.4f}", flush=True)

    for i, name in enumerate(PARTS):  # tr = b * (mean |g_j|^2 - |g_bar|^2) * J / (J - 1)
        for c, (sname, ix) in enumerate([("all", None), *idx.items()]):
            sb = S[i] / a.n if ix is None else S[i][ix] / a.n
            gb2 = float((sb ** 2).sum())
            tr = a.micro * (Q[i, c] / a.n - gb2) * a.n / (a.n - 1)
            put(f"{name}/{sname}", tr, gb2 - tr / (a.n * a.micro))
    for sname, ix in [("all", None), *idx.items()]:
        K = gram(G, ix)
        tr, g2, _ = scale(K, a.micro)
        keep = lambda k: np.delete(np.delete(K, k, 0), k, 1)
        jk = np.array([scale(keep(k), a.micro)[1] for k in range(a.n)])
        put(f"total/{sname}", tr, g2, float(np.sqrt((a.n - 1) / a.n * ((jk - jk.mean()) ** 2).sum())))
    out["clip"] = r.clip
    out["batch_eff"] = beff
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
