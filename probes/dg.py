"""Discriminator guidance on the student's draw (Kim et al., 2211.17091; todo 174, 2026-10-27).

DDO's critic is the generator, so it cannot be held back: softening it let the net raise its own error without
bound (time-budget.md). DG's critic is a separate linear head on the frozen generator's features, fitted once
against that generator's own deploy draws. Nothing trains adversarially, so "too strong" means only a sharper
density ratio. dg_gate.py found a layout signal there: block-12 features separate w3's draws from the reals at AUC
0.81 at t 0.6 and 0.77 at t 0.9, against 0.63 for DDO's likelihood ratio.

    DATA=corpus .venv/bin/python -m probes.dg pool NET_CKPT    # w3's deploy draws of the DDO pool's captions
    DATA=corpus .venv/bin/python -m probes.dg fit NET_CKPT     # per-t linear heads, cross-fitted AUC printed

The pool's 2,048 corpus rows (max side >= 128, ddo_pool_w3's pick) give pairs that share caption and size, so the
head cannot read size. scene128, the bench, is never fitted on. student_swap.py's DG=W draws with the head, and
student.generate adds W * grad log D/(1-D) to the score, which in x0 is W t^2 / (1 - t) * grad (E[x0|z] =
(z + t^2 score) / (1 - t) for z = (1 - t) x0 + t eps).
"""
import os
import sys

import numpy as np

OUT = os.environ.get("DG_OUT", "scratchpad/student/dg")
IDS = "scratchpad/student/ddo_pool_w3/pool.npz"
TS = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)  # the head is linear in t between these
K = 2


def pairs():
    """-> (ids, reals, captions) for the pool's rows, in the pool's order."""
    from probes import student as s
    want = list(np.load(IDS, allow_pickle=True)["ids"])
    at = {r[0]: r for r in s.rows()}
    rs = [at[i] for i in want if i in at]
    return [r[0] for r in rs], [r[1] for r in rs], [r[2] for r in rs]


def jobs_for(caps, sizes, dev):
    import torch

    from probes import student as s
    tv, toff = s.text_cache(caps, f"{OUT}/text")
    out = []
    for k, (h, w) in enumerate(sizes):
        y = torch.from_numpy(np.asarray(tv[toff[k]:toff[k + 1]], np.float32))[None].to(dev).to(torch.bfloat16)
        out.append(((s.side(h), s.side(w)), (h, w), y, torch.ones(y.shape[:2], dtype=torch.bool, device=dev)))
    return out


def pool(net_ck):
    import time

    import torch

    from pad import util
    from probes import student as s
    from probes.student_swap import load
    torch.set_float32_matmul_precision("high")
    dev = util.device(fallback=False)
    ids, reals, caps = pairs()
    jobs = jobs_for(caps, [a.shape[:2] for a in reals], dev)
    net, _ = load(f"{net_ck}:raw", dev)
    ims, t0 = [], time.time()
    for i in range(0, len(jobs), 64):  # deploy's path: 50 steps, CFG 3
        ims += s.generate(net, jobs[i:i + 64], dev, seed=10 ** 7 + i)
        print(f"dg pool {len(ims)}/{len(jobs)} {(time.time() - t0) / len(ims):.2f} s each", flush=True)
    np.savez(f"{OUT}/pool.npz", ids=np.array(ids), ims=np.array(ims + [None], object)[:-1])


def feats(net, a, job, t, g):
    """-> block-DEPTH image tokens of one picture at t, mean-pooled over the picture, averaged over K noise draws."""
    import torch

    from probes import student as s
    (H, W), (h, w), y, ym = job
    dev = y.device.type
    x0 = torch.zeros((K, 3, H, W), device=dev)
    x0[:, :, :h, :w] = torch.from_numpy(a[..., :3]).to(dev).permute(2, 0, 1).float() / 127.5 - 1
    m = torch.zeros((K, 1, H, W), device=dev)
    m[..., :h, :w] = 1
    zt = (1 - t) * x0 + t * torch.randn(x0.shape, generator=g, device=dev)
    got = {}
    hk = net.blocks[-1].register_forward_hook(lambda mod, i, o: got.__setitem__(0, o))
    with torch.no_grad(), torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
        net(zt, m, torch.full((K,), t, device=dev), y.expand(K, -1, -1), ym.expand(K, -1))
    hk.remove()
    return pooled(got[0], m).mean(0).cpu().numpy()


def pooled(x, m):
    """Block output (B, T, D) -> (B, D): the image tokens (the last ones) averaged over the picture's patches."""
    import torch.nn.functional as F

    from probes import student as s
    pm = F.avg_pool2d(m, s.PATCH).flatten(1)[..., None]
    return (x[:, -pm.shape[1]:].float() * pm).sum(1) / pm.sum(1)


def fit(net_ck):
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from pad import util
    from probes.dg_gate import auc_cv
    from probes.student_swap import load
    torch.set_float32_matmul_precision("high")
    dev = util.device(fallback=False)
    ids, reals, caps = pairs()
    z = np.load(f"{OUT}/pool.npz", allow_pickle=True)
    assert list(z["ids"]) == ids, "the pool was drawn over other rows"
    fake = list(z["ims"])
    jobs = jobs_for(caps, [a.shape[:2] for a in reals], dev)
    net, _ = load(f"{net_ck}:raw", dev)
    g = torch.Generator(device=dev).manual_seed(0)
    n = len(ids)
    lab, grp = np.r_[np.ones(n), np.zeros(n)], np.r_[np.arange(n), np.arange(n)]
    W, B = [], []
    for t in TS:
        x = np.stack([feats(net, a, jobs[k], t, g) for side in (reals, fake) for k, a in enumerate(side)])
        sc = StandardScaler().fit(x)
        lr = LogisticRegression(C=0.05, max_iter=5000).fit(sc.transform(x), lab)
        # the scaler folded in, so the draw needs one dot product: logit = x @ w + b
        w = lr.coef_[0] / sc.scale_
        W.append(w), B.append(lr.intercept_[0] - sc.mean_ @ w)
        print(f"t {t:.2f}  cross-fitted AUC {auc_cv(x, lab, grp):.3f}  ({n} pairs)", flush=True)
    np.savez(f"{OUT}/head.npz", ts=np.array(TS), w=np.stack(W).astype(np.float32), b=np.array(B, np.float32))


class Head:
    """The fitted heads, interpolated linearly in t. logit(feature, t) is real-vs-fake: up is more like the reals."""

    def __init__(self, path, dev):
        import torch
        z = np.load(path)
        self.ts, self.w, self.b = z["ts"], torch.from_numpy(z["w"]).to(dev), torch.from_numpy(z["b"]).to(dev)

    def __call__(self, f, t):
        j = int(np.clip(np.searchsorted(self.ts, t) - 1, 0, len(self.ts) - 2))
        a = float(np.clip((t - self.ts[j]) / (self.ts[j + 1] - self.ts[j]), 0, 1))
        w, b = (1 - a) * self.w[j] + a * self.w[j + 1], (1 - a) * self.b[j] + a * self.b[j + 1]
        return f @ w + b


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"pool": pool, "fit": fit}[sys.argv[1]](*sys.argv[2:])
