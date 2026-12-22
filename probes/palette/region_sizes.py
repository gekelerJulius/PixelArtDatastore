"""Where do the MALIS arms differ from hold1: big-region layout or small detail? From the gate reads' saved links
(seeds 100-400, hold1 + ddo_b2 draws, the same 256 bench windows), per run: the share of inside pixels in regions of
each size, drawn minus real; the region count against the real window's (median ratio, fragmented > 2x, merged
< 0.5x); and the spread of the count ratio across seeds on one window (what best-of-k could pick from).

taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.palette.region_sizes"""
import glob
import json

import numpy as np

SEEDS = (100, 200, 300, 400)
RUNS = {"hold1": ["scratchpad/lsd1/read/0_*/", "scratchpad/base2/read/7666_*/"],
        "plainc": ["scratchpad/plainc/read/*/"],
        "malis3": ["scratchpad/malis3/read/14122_*/"], "malis3s": ["scratchpad/malis3s/read/28353_*/"],
        "malis4": ["scratchpad/malis4/read/14203_*/"], "malis3l": ["scratchpad/malis3l/read/14200_*/"]}
EDGES = (1, 2, 4, 16, 64, 256, 1 << 13)  # region size buckets [1], [2,3], [4,15], [16,63], [64,255], [256+]


def sizes(j, ins):
    """-> per window: (pixel share per size bucket, region count)"""
    import torch
    from pad.gen.edgecol import nets as N
    lab = N.labels(torch.from_numpy(j), ins).numpy()
    out = []
    for i in range(len(lab)):
        s = np.bincount(lab[i][ins[i].numpy()])
        s = s[s > 0]
        out.append((np.histogram(s, EDGES, weights=s)[0] / s.sum(), len(s)))
    return np.stack([o[0] for o in out]), np.array([o[1] for o in out])


def main():
    from pad.gen.edgecol import eval as E, nets as N
    ins = E.load_bench("cpu")["btk"] != N.OUTT
    real = None
    for run, pats in RUNS.items():
        got = {}
        for d in sorted(sum((glob.glob(p) for p in pats), [])):
            sp = json.load(open(f"{d}spec.json"))
            s = sp.get("spec", sp).get("seed")
            if s in SEEDS and s not in got:
                z = np.load(f"{d}links.npz")
                got[s] = sizes(z["drawn"] & z["valid"], ins)
                if real is None:
                    real = sizes(z["real"] & z["valid"], ins)
        assert sorted(got) == list(SEEDS), (run, sorted(got))
        share = np.mean([got[s][0].mean(0) for s in SEEDS], 0) - real[0].mean(0)
        r = np.log(np.stack([got[s][1] for s in SEEDS]) / real[1])  # (seeds, windows)
        print(f"{run:8s} share drawn-real by size " + " ".join(f"{x:+.3f}" for x in share)
              + f" | count ratio median {np.exp(np.median(r)):.2f}, frag {np.mean(r > np.log(2)):.3f},"
              f" merged {np.mean(r < -np.log(2)):.3f}, |log ratio| {np.abs(r).mean():.3f},"
              f" seed spread {r.std(0).mean():.3f}")
        # best of the 4 seeds per window: by the real count (the oracle ceiling), and by two picks a deploy has:
        # the fewest lone pixels, and the count nearest the 4 draws' median (consensus)
        lone = np.stack([got[s][0][:, 0] for s in SEEDS])
        n = np.stack([got[s][1] for s in SEEDS])
        cons = np.abs(np.log(n / np.median(n, 0)))
        w = np.arange(r.shape[1])
        print("         best of 4 |log ratio| / merged / frag: " + ", ".join(
            f"{k} {np.abs(x).mean():.3f} / {np.mean(x < -np.log(2)):.3f} / {np.mean(x > np.log(2)):.3f}"
            for k, x in (("oracle", r[np.abs(r).argmin(0), w]), ("fewest lone", r[lone.argmin(0), w]),
                         ("consensus", r[cons.argmin(0), w]))))
    print("real share by size     " + " ".join(f"{x:.3f}" for x in real[0].mean(0)) + "  (buckets 1, 2-3, 4-15, 16-63,"
          " 64-255, 256+)")


if __name__ == "__main__":
    main()
