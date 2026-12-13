"""8-seed eval reads side by side (todo/215 reflection, 2026-12-09): per-seed DINO, each model's mean and paired
difference to the first, and how the draw's own statistics (link share, regions, lone1) track DINO across models.

    python probes/palette/read_table.py NAME=READ.log [NAME=READ.log ...]

A read log is pad.gen.edgecol.eval's: "seed N -> dir" then one metrics line a seed."""
import re
import sys

import numpy as np


def parse(path):
    out, seed = {}, None
    for line in open(path):
        m = re.match(r"seed (\d+) ->", line)
        if m:
            seed = int(m[1])
            continue
        if seed is not None and "dino_fd32" in line:
            v = {k: float(x) for k, x in re.findall(r"(\w+) ([\d.]+)(?=\s|$)", line)}
            lk = re.search(r"links ([\d.]+) / ([\d.]+)", line)  # older reads lack these: nan
            v["link_share"], v["link_lone"] = (float(lk[1]), float(lk[2])) if lk else (np.nan, np.nan)
            rg = re.search(r"regions ([\d.]+)", line)
            v["regions"] = float(rg[1]) if rg else np.nan
            out[seed], seed = v, None
    return out


def main():
    runs = dict(a.split("=", 1) for a in sys.argv[1:])
    R = {k: parse(p) for k, p in runs.items()}
    seeds = sorted(set.intersection(*(set(r) for r in R.values())))
    ref = next(iter(R))
    keys = ("dino_fd32", "clip_fd32", "struct_auc", "lone1", "link_share", "regions")
    print(f"{len(seeds)} shared seeds; paired d = model - {ref}")
    print(f"{'model':>8} " + " ".join(f"{k:>10}" for k in keys) + "   d_dino   se  worse/n")
    for k, r in R.items():
        d = np.array([r[s]["dino_fd32"] - R[ref][s]["dino_fd32"] for s in seeds])
        means = [np.mean([r[s][x] for s in seeds]) for x in keys]
        se = d.std(ddof=1) / np.sqrt(len(d)) if k != ref else 0.0
        print(f"{k:>8} " + " ".join(f"{x:10.4f}" for x in means) + f"  {d.mean():+.3f} {se:.3f}  {(d > 0).sum()}/{len(d)}")
    D = np.array([[R[k][s]["dino_fd32"] for s in seeds] for k in R])
    sd_seed = D.std(1, ddof=1).mean()
    sd_model = D.mean(1).std(ddof=1)
    print(f"seed sd within a model {sd_seed:.3f}; sd of model means {sd_model:.3f}; "
          f"seed effect shared across models r = {np.corrcoef(D - D.mean(1, keepdims=True)).mean():.2f}")
    for x in keys[1:]:  # across every (model, seed) read, with each seed's mean removed (the windows differ by seed)
        X = np.array([[R[k][s][x] for s in seeds] for k in R])
        a, b = (D - D.mean(0)).ravel(), (X - X.mean(0)).ravel()
        print(f"corr(dino, {x}) within seed: {np.corrcoef(a, b)[0, 1]:+.2f}")


if __name__ == "__main__":
    main()
