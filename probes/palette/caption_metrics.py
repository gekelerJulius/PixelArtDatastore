# Caption metrics for a bench draw dump (docs/generation/learnings.md rule 42: FD cannot see condition-following).
# The stall criteria are `follow` (each draw's SigLIP2 image-text gap to its own caption over its neighbour's, divided
# by the same gap on the reals: 1.0 follows as the reals do) and `fjd` (Frechet Joint Distance, DeVries et al. 2019:
# FD on [image, caption] in the reals' 32 PCs, so a draw that ignores its caption reads like the reals with rolled
# captions, `fjd_mismatch`). The rest are for variety: retrieval of the own caption among the bench's (R@1, R@5),
# and paired image gaps to the window's own real (SigLIP2, DINOv2). The judge's text is the title alone
# (reward.text), not the pooled caption the scene prior is given.
# Run: taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= BENCH=scratchpad/scene64 CROP=64 \
#      .venv/bin/python probes/palette/caption_metrics.py scratchpad/planread/draws_*.pkl
import pickle
import sys

import numpy as np
import torch
from scipy import linalg
from sklearn.decomposition import PCA

sys.path[:0] = [".", "probes"]
from gen_metrics import bench_reals  # noqa: E402
from pad.gen import reward  # noqa: E402


def feats(f, ims):
    S, D = [], []
    with torch.no_grad():
        for i in range(0, len(ims), 32):
            a, b = f([torch.from_numpy(np.ascontiguousarray(x[..., :3])).permute(2, 0, 1).float() / 127.5 - 1 for x in ims[i:i + 32]])
            S.append(torch.nn.functional.normalize(a.float(), dim=-1))
            D.append(torch.nn.functional.normalize(b.float(), dim=-1))
    return torch.cat(S), torch.cat(D)


def gap(X, Y):
    """per window: cos(x_i, y_i) - cos(x_i, y_{i-1})"""
    return ((X * Y).sum(1) - (X * Y.roll(1, 0)).sum(1)).numpy()


def ci(d):
    bs = np.random.default_rng(0).choice(d, (2000, len(d))).mean(1)
    return float(d.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def recall(S, T, k):
    """share of draws whose own caption is among the k most similar of the bench's"""
    sim = S @ T.T
    return float((sim > sim.diagonal()[:, None]).sum(1).lt(k).float().mean())


def fd(Z, R):
    c1, c2 = np.cov(Z, rowvar=False), np.cov(R, rowvar=False)
    return float(((Z.mean(0) - R.mean(0)) ** 2).sum() + np.trace(c1 + c2 - 2 * linalg.sqrtm(c1 @ c2).real))


def main(dumps):
    torch.set_num_threads(12)
    _, caps = bench_reals()
    f = reward.Feats("cpu")
    T = torch.from_numpy(reward.text(caps)).float()
    reals = pickle.load(open(dumps[0], "rb"))["real"]
    assert len(caps) == len(reals), (len(caps), len(reals))
    RS, RD = feats(f, reals)
    J = torch.cat([RS, T], 1).numpy()
    pca = PCA(32, random_state=0).fit(J)
    JR = pca.transform(J)
    ceil = gap(RS, T).mean()
    print(f"reals: text gap {ceil:+.4f}  R@1 {recall(RS, T, 1):.3f}  R@5 {recall(RS, T, 5):.3f}  "
          f"fjd_mismatch {fd(pca.transform(torch.cat([RS, T.roll(1, 0)], 1).numpy()), JR):.3f}", flush=True)
    for p in dumps:
        d = pickle.load(open(p, "rb"))
        assert all((a == b).all() for a, b in zip(d["real"], reals)), f"{p}: bench order differs"
        S, D = feats(f, d["draw"])
        m, lo, hi = ci(gap(S, T))
        print(f"{p}: follow {m / ceil:.3f} [{lo / ceil:.3f}, {hi / ceil:.3f}]  "
              f"fjd {fd(pca.transform(torch.cat([S, T], 1).numpy()), JR):.3f}  "
              f"R@1 {recall(S, T, 1):.3f}  R@5 {recall(S, T, 5):.3f}  "
              f"sig_pair {gap(S, RS).mean():+.4f}  dino_pair {gap(D, RD).mean():+.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
