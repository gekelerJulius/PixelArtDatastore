"""Can deploy-time inputs pick the draw with the right region count? (part 29: the oracle best of 4 seeds cuts the
region count error from 0.53 to 0.22 |log ratio|, so most of it is draw-to-draw spread.) A linear fit of the real
window's log region count from what A is given (colour count, the plan's distinct codes and code changes between
cells, the inside share), fit on the 256 held windows, predicts the 256 gate windows; each window then keeps the seed
whose drawn count is nearest the prediction. Gate reads of seeds 100-400 (region_sizes.RUNS).

taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.palette.count_pick"""
import glob
import json

import numpy as np

from probes.palette.region_sizes import RUNS, SEEDS, sizes


def feats(m, pl):
    from pad.gen.edgecol import nets as N
    ch = ((pl[:, 1:] != pl[:, :-1]).flatten(1).sum(1) + (pl[:, :, 1:] != pl[:, :, :-1]).flatten(1).sum(1)).float()
    nd = np.array([len(x.unique()) for x in pl], float)
    ins = (m != N.OUTT).flatten(1).float().mean(1)
    return np.stack([np.ones(len(m)), np.log(N.ncol(m).float().numpy()), np.log(nd), np.log1p(ch.numpy()),
                     ins.numpy()], 1)


def main():
    from pad.gen.edgecol import eval as E, nets as N
    b = E.load_bench("cpu")
    xs, ys = [], []
    for m, pl in b["held"]:
        xs.append(feats(m, pl))
        ys.append(np.log(sizes((N.alinks(m, 4).bool() & N.valid(m, 4)).numpy(), m != N.OUTT)[1]))
    x, y = np.concatenate(xs), np.concatenate(ys)
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    xb = feats(b["btk"], b["bpl"])
    ins = b["btk"] != N.OUTT
    for run, pats in RUNS.items():
        got = {}
        for d in sorted(sum((glob.glob(p) for p in pats), [])):
            sp = json.load(open(f"{d}spec.json"))
            s = sp.get("spec", sp).get("seed")
            if s in SEEDS and s not in got:
                z = np.load(f"{d}links.npz")
                got[s] = sizes(z["drawn"] & z["valid"], ins)[1]
                real = sizes(z["real"] & z["valid"], ins)[1]
        if run == "hold1":
            yb, pred = np.log(real), xb @ coef
            print(f"log region count from deploy inputs: held fit R2 {1 - np.var(y - x @ coef) / np.var(y):.3f},"
                  f" gate windows R2 {1 - np.var(yb - pred) / np.var(yb):.3f}, residual sd {np.std(yb - pred):.3f}")
        n = np.log(np.stack([got[s] for s in SEEDS]))
        r, w = n - np.log(real), np.arange(n.shape[1])
        pick = r[np.abs(n - pred).argmin(0), w]
        print(f"{run:8s} |log ratio| one draw {np.abs(r).mean():.3f},"
              f" best of 4 by predicted count {np.abs(pick).mean():.3f} (merged {np.mean(pick < -np.log(2)):.3f}, frag {np.mean(pick > np.log(2)):.3f}),"
              f" oracle {np.abs(r).min(0).mean():.3f}")


if __name__ == "__main__":
    main()
