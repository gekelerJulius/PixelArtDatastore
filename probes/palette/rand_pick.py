"""Best-of-k by truth (todo/211 gate, owner 2026-11-26 credit assignment): if filtered self-training is to pay, the
draft whose regions are closest to the real window's must also be the one the judges like better. Per window, over K
read dirs of one A/B pair (one seed each), the Rand error (MALIS's pair count: the share of inside pixel pairs that
the drawn and real links split or join differently); the judges then read the Rand-best draft of each window, the
Rand-worst, and the first dir's (a random draft, the baseline).

taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.palette.rand_pick 'GLOB'"""
import glob
import json
import pickle
import sys

import numpy as np
import torch
from sklearn.metrics import rand_score

from pad.gen.edgecol import nets as N
from pad.gen.edgecol.eval import load_bench


def rand_err(drawn, real, valid):
    """(b, G, G, 4) bool each -> (b,) 1 - Rand index over the inside pixels"""
    ins = valid.any(-1)
    for ch, (dy, dx) in enumerate(N.OFF):  # a link's far end is inside too
        sa, sb = N._sl(dy, dx)
        ins[sb] |= valid[..., ch][sa]
    t = lambda x: torch.from_numpy(x & valid)  # noqa: E731
    ld, lr = N.labels(t(drawn), torch.from_numpy(ins)).numpy(), N.labels(t(real), torch.from_numpy(ins)).numpy()
    return np.array([1 - rand_score(lr[i][ins[i]], ld[i][ins[i]]) for i in range(len(ins))])


def main(pat):
    dirs = sorted(glob.glob(pat))
    err, draws = [], []
    for d in dirs:
        z = np.load(f"{d}/links.npz")
        err.append(rand_err(z["drawn"], z["real"], z["valid"]))
        draws.append(pickle.load(open(f"{d}/draws.pkl", "rb"))["draw"])
    err = np.stack(err)  # (K, b)
    best, worst = err.argmin(0), err.argmax(0)
    print(f"{len(dirs)} drafts x {err.shape[1]} windows: Rand error mean {err.mean():.4f}, best-of-k {err.min(0).mean():.4f}, "
          f"worst {err.max(0).mean():.4f}; drafts' spread per window (std) {err.std(0).mean():.4f}")
    from pad.gen.judges import Judges
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bench = load_bench(dev)
    J = Judges(bench["reals"], dev, real_f=bench["real_f"])
    ims = lambda pick: [np.asarray(draws[k][j])[..., :3].astype(np.uint8) for j, k in enumerate(pick)]  # noqa: E731
    out = {}
    for name, pick in (("first", np.zeros_like(best)), ("rand_best", best), ("rand_worst", worst)):
        m = J(ims(pick))
        out[name] = {k: float(v) for k, v in m.items() if not isinstance(v, str)}
        print(name, " ".join(f"{k} {v:.4f}" for k, v in out[name].items() if k.endswith(("fd32", "auc", "gap"))), flush=True)
    json.dump({"dirs": dirs, "err": err.tolist(), "judges": out}, open(f"{dirs[0]}/../rand_pick.json", "w"))


if __name__ == "__main__":
    main(sys.argv[1])
