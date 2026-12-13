# Does the scene read follow its caption? FD compares draw and real sets, and rolling captions leaves the set of
# captions as it was, so FD cannot see following. This pairs each draw with captions and reals: the SigLIP2 image-text
# cosine and the SigLIP2/DINO image cosines to the window's own real minus the same to the neighbour's (index i-1,
# the caption the shuf arm was given). Cap follows if its own-minus-neighbour gap is above 0; shuf should then flip.
# Run: taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= BENCH=scratchpad/scene64 CROP=64 \
#      .venv/bin/python probes/palette/scene_follow.py
import pickle
import sys

import numpy as np
import torch

sys.path[:0] = [".", "probes"]
from gen_metrics import bench_reals  # noqa: E402
from pad.gen import reward  # noqa: E402

DUMP = "scratchpad/planread/draws_60693_scene_{}_s{}.pkl"


def feats(f, ims):
    S, D = [], []
    with torch.no_grad():
        for i in range(0, len(ims), 32):
            a, b = f([torch.from_numpy(np.ascontiguousarray(x[..., :3])).permute(2, 0, 1).float() / 127.5 - 1 for x in ims[i:i + 32]])
            S.append(torch.nn.functional.normalize(a.float(), dim=-1))
            D.append(torch.nn.functional.normalize(b.float(), dim=-1))
    return torch.cat(S), torch.cat(D)


def gap(X, Y):
    """mean cos(x_i, y_i) - mean cos(x_i, y_{i-1}), with a bootstrap 95% interval over windows"""
    d = ((X * Y).sum(1) - (X * Y.roll(1, 0)).sum(1)).numpy()
    bs = np.random.default_rng(0).choice(d, (2000, len(d))).mean(1)
    return f"{d.mean():+.4f} [{np.quantile(bs, .025):+.4f}, {np.quantile(bs, .975):+.4f}]"


def main():
    torch.set_num_threads(12)
    _, caps = bench_reals()
    f = reward.Feats("cpu")
    T = torch.from_numpy(reward.text(caps)).float()
    reals = pickle.load(open(DUMP.format("cap", 0), "rb"))["real"]
    assert len(caps) == len(reals), (len(caps), len(reals))
    RS, RD = feats(f, reals)
    print(f"real windows: text {gap(RS, T)}  sig {gap(RS, RS)}  (ceiling)", flush=True)
    for arm in ("cap", "shuf"):
        for seed in (0, 100):
            d = pickle.load(open(DUMP.format(arm, seed), "rb"))
            assert all((a == b).all() for a, b in zip(d["real"], reals)), "bench order differs"
            S, D = feats(f, d["draw"])
            print(f"{arm} s{seed}: text {gap(S, T)}  sig-to-real {gap(S, RS)}  dino-to-real {gap(D, RD)}", flush=True)


if __name__ == "__main__":
    main()
