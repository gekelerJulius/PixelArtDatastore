# How much of a window's detail (nets.detail: its lone-pixel share) do A's other inputs already carry? (2026-11-23,
# part 23, det1.) A sees the plan and the colour count. If a ridge on those reads the detail well, a deploy source for the
# detail token is easy (the scene prior's plan and count give it), and A's speck tracking (speck_track r 0.62) is A
# under-using its inputs, not missing information. Train on random windows of the train pool, read on the held scenes.
#   taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python probes/palette/detail_predict.py [N_TRAIN=8000]
import sys

import numpy as np

sys.path.insert(0, ".")


def feats(D, ids, rng, KC):
    """-> (X, log lone share, detail bin) for one random window of each id"""
    import torch
    from pad.gen.edgecol import nets as N
    X, y, b = [], [], []
    for i in range(0, len(ids), 64):
        m, pv, pl = D.batch(ids[i:i + 64], rng)
        lo, ins = N.lone(N.alinks(m, 2), N.valid(m, 2))
        share = (lo.flatten(1).sum(1) / ins.flatten(1).sum(1).clamp(min=1)).numpy()
        for j in range(len(m)):
            c = pl[j].flatten().numpy()
            c = c[c < len(KC)]
            v = KC[c] if len(c) else np.zeros((1, KC.shape[1]), np.float32)
            g = pl[j].numpy()
            eqn = np.r_[(g[:, 1:] == g[:, :-1]).ravel(), (g[1:] == g[:-1]).ravel()].mean()  # the plan's own busyness
            X.append(np.r_[v.mean(0), v.std(0), np.log(N.ncol(m[j:j + 1]).item() + 1), eqn,
                           np.log(ins[j].sum().item() + 1)])
        y.append(np.log(share + 1e-3))
        b.append(N.detail(m).numpy())
        print(f"{i + len(m)}/{len(ids)}", end="\r", flush=True)
    return np.array(X, np.float32), np.concatenate(y), np.concatenate(b)


def main(n_train=8000):
    import torch
    from scipy.stats import spearmanr
    from sklearn.linear_model import RidgeCV
    from pad.gen.edgecol import nets as N
    from pad.gen.edgecol.data import Data
    torch.set_num_threads(12)
    D = Data("scratchpad/s64b", "scratchpad/plan_k1024_s64.npy", "cpu")
    KC = torch.nn.functional.normalize(D.plan.KC, dim=-1).numpy()
    rng = np.random.default_rng(0)
    with torch.no_grad():
        Xh, yh, bh = feats(D, D.held, rng, KC)
        Xt, yt, bt = feats(D, rng.choice(D.pool, n_train, replace=False), rng, KC)
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
    print(f"\n{len(yt)} train windows, {len(yh)} held; log lone share sd {yh.std():.3f}")
    for name, cols in (("count", [-3]), ("count + size", [-3, -1]), ("plan busyness + count + size", [-3, -2, -1]),
                       ("plan + count + size (all)", slice(None))):
        r = RidgeCV(np.logspace(-1, 4, 11)).fit((Xt[:, cols] - mu[cols]) / sd[cols], yt)
        p = r.predict((Xh[:, cols] - mu[cols]) / sd[cols])
        pb = np.searchsorted(N.DET_EDGES, np.exp(p) - 1e-3) + 1  # as torch.bucketize(right=False)
        print(f"{name:30s} R2 {1 - ((yh - p) ** 2).mean() / yh.var():.3f}  r {np.corrcoef(yh, p)[0, 1]:.3f}  "
              f"spearman {spearmanr(yh, p)[0]:.3f}  bin exact {np.mean(pb == bh):.2f} within 1 {np.mean(abs(pb - bh) <= 1):.2f}")


if __name__ == "__main__":
    main(*(int(v) for v in sys.argv[1:2]))
